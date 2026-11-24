# Adapted from EDSR-PyTorch: src/trainer.py
# https://github.com/sanghyun-son/EDSR-PyTorch
#
# Changed:
#   - the original reads its settings from an argparse object and relies on the repo's utility.py.
#   - removed multi-scale training, half precision, gradient clipping and saving the output images
#   - PSNR is computed on [0, 1] images without shaving the border
#   - each epoch's loss and PSNR are kept in self.log 

import torch
import torch.nn as nn


class Trainer:
    def __init__(
        self,
        model,
        loader_train,
        loader_test,
        device,
        epochs,
        learning_rate=1e-4,
        decay_epochs=(),
        save_path="edsr.pth",
    ):
        self.model = model
        self.loader_train = loader_train
        self.loader_test = loader_test
        self.device = device
        self.epochs = epochs
        self.save_path = save_path
        self.best_path = save_path.replace(".pth", "_best.pth")

        self.loss = nn.L1Loss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=decay_epochs, gamma=0.5)

        self.epoch = 0
        self.best_psnr = 0
        self.log = []

    def train(self):
        self.epoch += 1
        self.model.train()

        total_loss = 0

        for lr, hr in self.loader_train:
            lr = lr.to(self.device)
            hr = hr.to(self.device)

            self.optimizer.zero_grad()
            sr = self.model(lr)
            loss = self.loss(sr, hr)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        self.scheduler.step()

        self.train_loss = total_loss / len(self.loader_train)
        print(f"[Epoch {self.epoch}/{self.epochs}] Loss: {self.train_loss:.4f}")

    def test(self):
        self.model.eval()

        total_psnr = 0

        with torch.no_grad():
            for lr, hr in self.loader_test:
                lr = lr.to(self.device)
                hr = hr.to(self.device)

                sr = self.model(lr).clamp(0, 1)
                mse = torch.mean((sr - hr) ** 2)
                total_psnr += (10 * torch.log10(1 / mse)).item()

        psnr = total_psnr / len(self.loader_test)
        print(f"Validation PSNR: {psnr:.3f} dB")

        # Save the latest model, and the best one so far
        torch.save(self.model.state_dict(), self.save_path)

        if psnr > self.best_psnr:
            self.best_psnr = psnr
            torch.save(self.model.state_dict(), self.best_path)

        self.log.append({"epoch": self.epoch, "loss": self.train_loss, "psnr": psnr})

    def terminate(self):
        return self.epoch >= self.epochs
