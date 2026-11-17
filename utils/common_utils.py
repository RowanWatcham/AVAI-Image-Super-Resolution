import os
import numpy as np
from PIL import Image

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


def downsample_image(img, factor=2):
    """Downsamples a PIL image by a given factor."""
    width, height = img.size
    new_width = width // factor
    new_height = height // factor
    return img.resize((new_width, new_height), Image.BICUBIC)


# Week 2 Lab common utils
def pil_to_np(img_PIL):
    """
    Converts image in PIL format to np.array.
    From W x H x C [0...255] to C x W x H [0..1]
    """
    ar = np.array(img_PIL)

    if len(ar.shape) == 3:
        ar = ar.transpose(2,0,1)
    else:
        ar = ar[None, ...]

    return ar.astype(np.float32) / 255.


def np_to_pil(img_np): 
    """
    Converts image in np.array format to PIL image.
    From C x W x H [0..1] to  W x H x C [0...255]
    """
    ar = np.clip(img_np*255,0,255).astype(np.uint8)
    
    if img_np.shape[0] == 1:
        ar = ar[0]
    else:
        ar = ar.transpose(1, 2, 0)

    return Image.fromarray(ar)