import os
import json
import time
from types import SimpleNamespace

import pandas as pd
import torch
from torch.utils.data import DataLoader

from methods.EDSR.edsr import EDSR
from methods.EDSR.trainer import Trainer
from utils.dataset import get_image_pairs
from utils.edsr_dataset import EDSRDataset
from utils.evaluation import evaluate


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Official EDSR baseline x4 weights, from the URL table in the repo's edsr.py.
PRETRAINED_URL = "https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x4-6b446fab.pt"
PRETRAINED_PATH = "methods/EDSR/pretrained/edsr_baseline_x4-6b446fab.pt"

CHECKPOINT_DIR = "methods/EDSR/checkpoints"


def build_edsr(scale):
    args = SimpleNamespace(
        n_resblocks=16,
        n_feats=64,
        scale=[scale],
        rgb_range=1,
        n_colors=3,
        res_scale=1,
    )
    return EDSR(args).to(device)


def load_checkpoint(path, scale):
    # Load a saved EDSR checkpoint for testing, without training
    model = build_edsr(scale)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()

    print("Loaded EDSR checkpoint:", path)

    return model


def load_pretrained(model):
    # Start from the x4 model and fine-tune it for x8. Everything except the extra upsampling stage(s) is copied over
    if not os.path.exists(PRETRAINED_PATH):
        os.makedirs(os.path.dirname(PRETRAINED_PATH), exist_ok=True)
        print("Downloading pretrained EDSR weights...")
        torch.hub.download_url_to_file(PRETRAINED_URL, PRETRAINED_PATH, hash_prefix="6b446fab")

    state_dict = torch.load(PRETRAINED_PATH, map_location=device, weights_only=True)

    # Official model was trained on pixel values in [0, 255]
    # I use [0, 1] to match the rest of the codebase
    for name in state_dict:
        if name.endswith("bias"):
            state_dict[name] = state_dict[name] / 255

    # strict=False skips the upsampling layers that the x4 model doesn't have
    model.load_state_dict(state_dict, strict=False)

    print("Loaded pretrained weights:", PRETRAINED_PATH)


def train_edsr(config, downscale=1, seed=42, data_dir="data"):
    # Train EDSR on DIV2K train, or load it if it has already been trained
    scale = 8 * downscale # For setting either x8 or x16

    torch.manual_seed(seed)
    model = build_edsr(scale)

    name = f"edsr_x{scale}_epochs{config['epochs']}"
    if config["pretrained"]:
        name += "_pretrained"
    if config["pretrained"] and downscale > 1:
        name += "_fromx8"
    if config["train_noise"]:
        name += "_noise"

    save_path = os.path.join(CHECKPOINT_DIR, name + ".pth")
    best_path = os.path.join(CHECKPOINT_DIR, name + "_best.pth")
    log_path = os.path.join(CHECKPOINT_DIR, name + "_log.csv")
    config_path = os.path.join(CHECKPOINT_DIR, name + "_config.json")

    # Only reuse a model if training finished and ituses the same settings
    finished = os.path.exists(best_path) and os.path.exists(log_path)

    if finished and os.path.exists(config_path):
        with open(config_path) as f:
            if json.load(f) != config:
                print("Saved EDSR model has different settings, retraining:", best_path)
                finished = False

    if finished:
        print("Loading trained EDSR model:", best_path)
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        model.eval()
        return model, 0.0

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    if config["pretrained"] and downscale > 1:
        # x16: start from the trained x8 model (with the same settings)
        # Trains the x8 model if needed
        model_x8, _ = train_edsr(config, downscale=1, seed=seed, data_dir=data_dir)
        model.load_state_dict(model_x8.state_dict(), strict=False)
        print("Initialised x16 model from the trained x8 model")
    elif config["pretrained"]:
        load_pretrained(model)

    pairs = get_image_pairs(
        os.path.join(data_dir, "DIV2K_train_HR"),
        os.path.join(data_dir, "DIV2K_train_LR_x8")
    )

    train_set = EDSRDataset(
        pairs[:-10], # The last 10 training images are used for validation.
        scale=scale,
        downscale=downscale,
        patch_size=config["lr_patch_size"] * scale,
        train=True,
        repeat=config["repeat"],
        noise_levels=config["train_noise"],
    )
    test_set = EDSRDataset(
        pairs[-10:],
        scale=scale,
        downscale=downscale,
        train=False,
        noise_levels=config["train_noise"],
    )

    # Reduce the batch size for x16 training to avoid memory issues
    loader_train = DataLoader(train_set, batch_size=config["batch_size"] // downscale, shuffle=True)
    loader_test = DataLoader(test_set, batch_size=1)

    trainer = Trainer(
        model,
        loader_train,
        loader_test,
        device,
        epochs=config["epochs"],
        learning_rate=config["lr"],
        decay_epochs=config["decay_epochs"],
        save_path=save_path,
    )

    print("\n-----------------------------------")
    print("Training EDSR")
    print("Scale:", scale)
    print("Config:", config)
    print("-----------------------------------")

    start_time = time.time()

    while not trainer.terminate():
        trainer.train()
        trainer.test()

    training_time = time.time() - start_time
    print(f"EDSR training time: {training_time:.1f}s")

    # Save the training curve, then use the model with the best validation PSNR
    pd.DataFrame(trainer.log).to_csv(log_path, index=False)

    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()

    return model, training_time


def run_edsr(hr, lr, model):
    print("HR shape:", hr.shape)
    print("LR shape:", lr.shape)

    lr_tensor = torch.from_numpy(lr).float().unsqueeze(0).to(device)

    with torch.no_grad():
        sr = model(lr_tensor)

    sr = sr.squeeze(0).clamp(0, 1).cpu().numpy()

    print("SR shape:", sr.shape)

    # Evaluation
    psnr, ssim, lpips_score = evaluate(
        hr.transpose(1, 2, 0),
        sr.transpose(1, 2, 0)
    )

    print("\nEDSR Super-Resolution Results")
    print("PSNR:", psnr)
    print("SSIM:", ssim)
    print("LPIPS:", lpips_score)

    return sr, psnr, ssim, lpips_score
