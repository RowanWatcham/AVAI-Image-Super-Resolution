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


def crop_pair(hr, lr, crop_size, scale):
    _, lr_height, lr_width = lr.shape

    # Trim HR so it is exactly scale x LR
    hr = hr[:, :lr_height * scale, :lr_width * scale]

    if crop_size == 0:
        return hr, lr

    lr_crop_size = crop_size // scale
    crop_size = lr_crop_size * scale

    lr_top = (lr_height - lr_crop_size) // 2
    lr_left = (lr_width - lr_crop_size) // 2

    top = lr_top * scale
    left = lr_left * scale

    hr = hr[:, top:top + crop_size, left:left + crop_size]

    lr = lr[:, lr_top:lr_top + lr_crop_size, lr_left:lr_left + lr_crop_size]

    return hr, lr
