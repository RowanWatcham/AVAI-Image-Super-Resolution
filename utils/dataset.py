import os
from PIL import Image
from .common_utils import pil_to_np

def get_image_pairs(hr_dir, lr_dir, scale=8):

    pairs = []

    for filename in sorted(os.listdir(hr_dir)):

        if filename.endswith(".png"):

            image_name = filename[:-4]

            hr_path = os.path.join(hr_dir, filename)
            lr_path = os.path.join(lr_dir, f"{image_name}x{scale}.png")

            if os.path.exists(lr_path):
                pairs.append((hr_path, lr_path))

    return pairs


def load_pair(hr_path, lr_path):

    hr = Image.open(hr_path).convert("RGB")
    lr = Image.open(lr_path).convert("RGB")

    hr = pil_to_np(hr)
    lr = pil_to_np(lr)

    return hr, lr