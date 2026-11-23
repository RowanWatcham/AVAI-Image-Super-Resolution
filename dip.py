
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.DIP.skip import skip

from utils.common_utils import (
    get_noise,
    np_to_torch,
    torch_to_np
)

from utils.evaluation import evaluate


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def run_dip(
    hr,
    lr,
    num_iter=2000,
    learning_rate=0.005,
    reg_noise_std=0.03,
    seed=42,
    checkpoint_iterations=(1000, 2000)
):

    # Set random seed
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Check image dimensions
    if hr.ndim != 3 or lr.ndim != 3:
        raise ValueError("HR and LR images must have shape (C, H, W).")

    if hr.shape[0] != 3 or lr.shape[0] != 3:
        raise ValueError("HR and LR images must have 3 colour channels.")

    # Check image value ranges
    if hr.min() < 0 or hr.max() > 1:
        raise ValueError("HR image must have values in [0, 1].")

    if lr.min() < 0 or lr.max() > 1:
        raise ValueError("LR image must have values in [0, 1].")

    height, width = hr.shape[1:]

    print("HR shape:", hr.shape)
    print("LR shape:", lr.shape)

    # Pad to dimensions divisible by 32
    input_height = ((height + 31) // 32) * 32
    input_width = ((width + 31) // 32) * 32

    input_depth = 32

    # Initialise Skip Network
    net = skip(
        num_input_channels=input_depth,
        num_output_channels=3,
        num_channels_down=[16, 32, 64, 128, 128],
        num_channels_up=[16, 32, 64, 128, 128],
        num_channels_skip=[4, 4, 4, 4, 4],
        upsample_mode='bilinear',
        pad='reflection'
    ).to(device)

    # Generate fixed random input
    net_input_saved = get_noise(
        input_depth,
        'noise',
        (input_height, input_width)
    ).to(device).detach()

    # LR image
    lr_tensor = np_to_torch(lr).to(device)

    if lr_tensor.ndim == 3:
        lr_tensor = lr_tensor.unsqueeze(0)

    # Loss and optimiser
    mse = nn.MSELoss()
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=learning_rate
    )

    # Checkpoints
    checkpoint_iterations = sorted(
        set(checkpoint_iterations) | {num_iter}
    )

    checkpoint_iterations = [
        iteration for iteration in checkpoint_iterations
        if 0 < iteration <= num_iter
    ]

    checkpoint_outputs = {}

    # Training
    net.train()

    for iteration in range(1, num_iter + 1):

        optimizer.zero_grad(set_to_none=True)

        # Input noise regularisation
        if reg_noise_std > 0:
            net_input = net_input_saved + (
                torch.randn_like(net_input_saved) * reg_noise_std
            )
        else:
            net_input = net_input_saved

        # Generate HR reconstruction
        out = net(net_input)

        # Remove padded pixels
        out = out[:, :, :height, :width]

        # Downsample HR reconstruction to LR resolution
        out_lr = F.interpolate(
            out,
            size=lr_tensor.shape[-2:],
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
            print(
                f"Iteration: {iteration}, "
                f"Loss: {loss.item():.6f}"
            )

        # Save checkpoint reconstruction
        if iteration in checkpoint_iterations:

            net.eval()

            with torch.no_grad():
                checkpoint_out = net(net_input_saved)
                checkpoint_out = checkpoint_out[:, :, :height, :width]

            checkpoint_outputs[iteration] = torch_to_np(checkpoint_out)

            net.train()

    # Evaluate all checkpoints
    checkpoint_results = {}

    net.eval()

    for iteration, sr in checkpoint_outputs.items():

        psnr, ssim, lpips_score = evaluate(
            hr.transpose(1, 2, 0),
            sr.transpose(1, 2, 0)
        )

        checkpoint_results[iteration] = {
            "sr": sr,
            "psnr": psnr,
            "ssim": ssim,
            "lpips": lpips_score
        }

        print(f"\nDIP Results - Iteration {iteration}")
        print("PSNR:", psnr)
        print("SSIM:", ssim)
        print("LPIPS:", lpips_score)

    return checkpoint_results
