import torch
import torch.nn as nn
import torch.nn.functional as F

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

    # Pixel-centre coordinates of the HR image
    hr_coords = get_pixel_grid(height, width).to(device)

    # LR image as (1, 3, h, w) for the downsample loss, normalised to [-1, 1]
    lr_tensor = torch.from_numpy(lr).float().unsqueeze(0).to(device)
    lr_tensor = lr_tensor * 2 - 1

    # Initialise SIREN
    siren = Siren(
        in_features=2,
        out_features=3,
        hidden_features=hidden_features,
        hidden_layers=hidden_layers,
        outermost_linear=True
    ).to(device)

    mse = nn.MSELoss()
    optimizer = torch.optim.Adam(lr=learning_rate, params=siren.parameters())

    # Training
    for iteration in range(1, num_iter + 1):

        optimizer.zero_grad(set_to_none=True)

        model_output, _ = siren(hr_coords)
        out = model_output.view(height, width, 3).permute(2, 0, 1).unsqueeze(0)

        # Downsample the HR output to LR size using bicubic interpolation
        out_lr = F.interpolate(
            out,
            size=(lr_height, lr_width),
            mode='bicubic',
            align_corners=False,
            antialias=True
        )

        # Calculate loss
        loss = mse(out_lr, lr_tensor)

        loss.backward()
        optimizer.step()

        # Print training progress
        if iteration % 100 == 0:
            print(f"Iteration: {iteration}, Loss: {loss.item():.6f}")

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
