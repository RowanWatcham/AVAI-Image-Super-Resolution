import numpy as np
from PIL import Image

from utils.common_utils import np_to_pil, pil_to_np, get_image_pairs, load_pair
from utils.evaluation import evaluate


# Dataset paths
hr_dir = "data/DIV2K_valid_HR"
lr_dir = "data/DIV2K_valid_LR_x8"

pairs = get_image_pairs(hr_dir, lr_dir, scale=8)