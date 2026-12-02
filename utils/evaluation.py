"""
For the evaluation quality metrics including PSNR,
SSIM, and LPIPS are required to be employed.
"""

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

import warnings

# lpips loads AlexNet with torchvision's deprecated 'pretrained' argument
warnings.filterwarnings("ignore", message=".*'pretrained' is deprecated.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Arguments other than a weight enum.*", category=UserWarning)

import lpips
import torch

loss_fn = lpips.LPIPS(net='alex')

# Compare super-resolution output to high-resolution ground truth
def evaluate(hr, sr):

    psnr = peak_signal_noise_ratio(
        hr, sr, data_range=1.0
    )

    ssim = structural_similarity(
        hr, sr,
        channel_axis=2,
        data_range=1.0
    )

    # Convert images to NCHW tensors in [-1, 1] instead of HWC
    # https://github.com/richzhang/PerceptualSimilarity
    hr_tensor = torch.from_numpy(
        hr.transpose(2, 0, 1)
    ).float().unsqueeze(0) * 2 - 1

    sr_tensor = torch.from_numpy(
        sr.transpose(2, 0, 1)
    ).float().unsqueeze(0) * 2 - 1

    with torch.no_grad():
        lpips_score = loss_fn(hr_tensor, sr_tensor).item()

    return psnr, ssim, lpips_score