
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from methods.INR.siren import Siren, get_pixel_grid
from utils.evaluation import evaluate


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def run_inr(
    hr,
    lr,
    num_iter=2000,
    learning_rate=1e-4,
    hidden_features=256,
    hidden_layers=3,
    seed=42,
):
    # Set random seed
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    height, width = hr.shape[1:]
    lr_height, lr_width = lr.shape[1:]

    print("HR shape:", hr.shape)
    print("LR shape:", lr.shape)

    # Pixel-centre coordinates, so LR and HR grids are aligned
    lr_coords = get_pixel_grid(lr_height, lr_width)
    hr_coords = get_pixel_grid(height, width)

    # Convert LR pixels to tensor and normalise to [-1, 1]
    lr_pixels = torch.from_numpy(lr.transpose(1, 2, 0).reshape(-1, 3)).float()

    lr_pixels = lr_pixels * 2 - 1

    # LR image as (1, 3, h, w) for the downsample loss
    lr_image = lr_pixels.view(1, lr_height, lr_width, 3).permute(0, 3, 1, 2)

    lr_coords = lr_coords.to(device)
    lr_pixels = lr_pixels.to(device)
    lr_image = lr_image.to(device)
    hr_coords = hr_coords.to(device)

    # Initialise SIREN
    siren = Siren(
        in_features=2,
        out_features=3,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        outermost_linear=True
    ).to(device)

    optimizer = torch.optim.Adam(lr=learning_rate, params=siren.parameters())

    # Training
    for iteration in range(num_iter):
        # Fit LR pixels directly at LR coordinates
        model_output, _ = siren(lr_coords)
        loss = ((model_output - lr_pixels) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if iteration % 100 == 0:
            print("Iteration:", iteration, "Loss:", loss.item())

    # Query HR coordinates
    siren.eval()

    with torch.no_grad():
        sr, _ = siren(hr_coords)

    # Reconstruct HR image
    sr = sr.view(height, width, 3).permute(2, 0, 1)
    sr = ((sr + 1) / 2).clamp(0, 1)
    sr = sr.cpu().numpy()

    print("SR shape:", sr.shape)

    # Evaluation
    psnr, ssim, lpips_score = evaluate(
        hr.transpose(1, 2, 0),
        sr.transpose(1, 2, 0)
    )

    print("\nINR Super-Resolution Results")
    print("PSNR:", psnr)
    print("SSIM:", ssim)
    print("LPIPS:", lpips_score)

    return sr, psnr, ssim, lpips_score
