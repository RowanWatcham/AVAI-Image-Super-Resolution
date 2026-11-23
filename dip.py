import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.DIP.get_net import get_net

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
    checkpoint_iterations=(1000, 2000),
    channels=128,
    use_amp=False
):
    """
    channels: width of the skip network (128 in the DIP paper). Lower it
        (e.g. 48) to fit full-size images in GPU memory.
    use_amp: run the network forward pass in bfloat16 mixed precision,
        roughly halving activation memory.
    """

    # Set random seed
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Use float32 NumPy arrays so dtypes match the (float32) network
    hr = np.asarray(hr, dtype=np.float32)
    lr = np.asarray(lr, dtype=np.float32)

    height, width = hr.shape[1:]

    print("HR shape:", hr.shape)
    print("LR shape:", lr.shape)

    # The network input noise must have dimensions divisible by 32
    # (num_scales=5 -> 2**5). The output is cropped back to the HR size.
    input_height = ((height + 31) // 32) * 32
    input_width = ((width + 31) // 32) * 32

    input_depth = 32

    # Initialise Skip Network (and move it to the same device as the data)
    net = get_net(input_depth, 'skip', 'reflection',
                  skip_n33d=channels,
                  skip_n33u=channels,
                  skip_n11=4,
                  num_scales=5,
                  upsample_mode='bilinear').to(device)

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
    checkpoint_times = {}

    net.train()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()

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
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_amp
        ):
            out = net(net_input)

        # Loss in float32 for precision
        out = out.float()

        # Remove padded pixels
        out = out[:, :, :height, :width]

        # Downsample HR reconstruction to LR resolution.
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

            # Training time to reach this iteration
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            checkpoint_times[iteration] = time.perf_counter() - start_time

            with torch.no_grad(), torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_amp
            ):
                checkpoint_out = net(net_input_saved).float()
                checkpoint_out = checkpoint_out[:, :, :height, :width]

            # Clip so the metrics see valid [0, 1] images
            checkpoint_outputs[iteration] = np.clip(torch_to_np(checkpoint_out), 0.0, 1.0)

    # Evaluate all checkpoints
    checkpoint_results = {}

    for iteration, sr in checkpoint_outputs.items():

        psnr, ssim, lpips_score = evaluate(
            hr.transpose(1, 2, 0),
            sr.transpose(1, 2, 0)
        )

        checkpoint_results[iteration] = {
            "sr": sr,
            "psnr": psnr,
            "ssim": ssim,
            "lpips": lpips_score,
            "time": checkpoint_times[iteration]
        }

        print(f"\nDIP Results - Iteration {iteration}")
        print("PSNR:", psnr)
        print("SSIM:", ssim)
        print("LPIPS:", lpips_score)
        print(f"Time: {checkpoint_times[iteration]:.2f}s")

    return checkpoint_results