import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from methods.EDSR.data_common import get_patch, augment, np2Tensor


class EDSRDataset(Dataset):

    def __init__(self, pairs, scale=8, downscale=1, patch_size=256, train=True, repeat=1, noise_levels=()):
        self.scale = scale
        self.patch_size = patch_size
        self.train = train
        self.repeat = repeat if train else 1
        self.noise_levels = noise_levels

        # Noise-trained validation: every image is scored at every noise level,
        # so the validation PSNR doesn't change with random noise draws
        if not train and noise_levels:
            self.repeat = len(noise_levels)

        # Load all images into memory once to improve efficiency
        # Means the PNG images don't have to be read every time
        self.images = []

        print(f"Loading {'training' if train else 'validation'}images into memory...")

        for i, (hr_path, lr_path) in enumerate(pairs):
            hr = Image.open(hr_path).convert("RGB")
            lr = Image.open(lr_path).convert("RGB")

            # For x16, downscale the x8 LR image by a further 2
            # (trimmed to an even size first, so the LR image stays aligned with the HR one)
            if downscale > 1:
                lr = lr.crop((0, 0, lr.width - lr.width % downscale, lr.height - lr.height % downscale))
                lr = lr.resize((lr.width // downscale, lr.height // downscale), Image.BICUBIC)

            hr = np.array(hr)
            lr = np.array(lr)

            # Trim HR so it is exactly scale x LR
            hr = hr[:lr.shape[0] * scale, :lr.shape[1] * scale]

            self.images.append((lr, hr))

            if (i + 1) % 50 == 0 or i + 1 == len(pairs):
                print(f"Loaded {i + 1}/{len(pairs)} {'training' if train else 'validation'} images...")

    def __len__(self):
        # Each image is used 'repeat' times per epoch
        return len(self.images) * self.repeat

    def __getitem__(self, index):
        lr, hr = self.images[index % len(self.images)]

        if self.train:
            # Random matching LR/HR patches with random flips and rotation
            lr, hr = get_patch(lr, hr, patch_size=self.patch_size, scale=self.scale)
            lr, hr = augment(lr, hr)

        # HWC uint8 -> CHW float tensors in [0, 1]
        lr, hr = np2Tensor(lr, hr, rgb_range=1)

        # Noise-trained model: add Gaussian noise to the LR input (the same kind
        # of noise main.py adds at test time)
        if self.noise_levels and self.train:
            # Training: a randomly chosen level each time
            sigma = random.choice(self.noise_levels)
            lr = (lr + torch.randn_like(lr) * sigma).clamp(0, 1)

        elif self.noise_levels:
            # Validation: a fixed level and fixed noise for each index, so every
            # epoch is scored on exactly the same noisy images
            sigma = self.noise_levels[index // len(self.images)]
            generator = torch.Generator().manual_seed(index)
            lr = (lr + torch.randn(lr.shape, generator=generator) * sigma).clamp(0, 1)

        return lr, hr
