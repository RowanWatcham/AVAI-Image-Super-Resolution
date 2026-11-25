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

        # Load all images into memory once to improve efficiency
        # Means the PNG images don't have to be read every time
        self.images = []

        for hr_path, lr_path in pairs:
            hr = Image.open(hr_path).convert("RGB")
            lr = Image.open(lr_path).convert("RGB")

            # For x16, downscale the x8 LR image by a further 2
            if downscale > 1:
                lr = lr.resize((lr.width // downscale, lr.height // downscale), Image.BICUBIC)

            hr = np.array(hr)
            lr = np.array(lr)

            # Trim HR so it is exactly scale x LR
            hr = hr[:lr.shape[0] * scale, :lr.shape[1] * scale]

            self.images.append((lr, hr))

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

        # Noise-trained model: add Gaussian noise of a randomly chosen level to
        # the LR input (the same kind of noise main.py adds at test time)
        if self.noise_levels:
            sigma = random.choice(self.noise_levels)
            lr = (lr + torch.randn_like(lr) * sigma).clamp(0, 1)

        return lr, hr
