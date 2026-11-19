
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.DIP.skip import skip

from utils.common_utils import (
    get_noise,
    get_params,
    optimize,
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
    num_iter=4000,
    learning_rate=0.01,
    reg_noise_std=0.05,
    seed=42,
    checkpoint_iterations=(100, 2000, 4000)
):

    # Set random seed
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    height, width = hr.shape[1:]

    print("HR shape:", hr.shape)
    print("LR shape:", lr.shape)

    # Pad to sizes divisible by 32 (2^5) as there will be 5 rounds of downsampling
    input_height = ((height + 31) // 32) * 32
    input_width = ((width + 31) // 32) * 32

    # Training parameters
    OPTIMIZER='adam'
    # OPTIMIZER='LBFGS'
    input_depth = 32

    # Initialise Skip Network
    net = skip(
        num_input_channels=input_depth,
        num_output_channels=3,
        num_channels_down=[16, 32, 64, 128, 128], # No. feature channels at each scale - Encoder
        num_channels_up=[16, 32, 64, 128, 128],   # No. feature channels - Decoder
        num_channels_skip=[4, 4, 4, 4, 4],
        upsample_mode='bilinear',
        pad='reflection'
    ).to(device)

    # Generate random input
    net_input = get_noise(
        input_depth,
        'noise',
        (input_height, input_width)
    ).to(device)

    net_input_saved = net_input.detach().clone()
    noise = net_input.detach().clone()

    # LR image
    lr_tensor = np_to_torch(lr).to(device)

    # Loss
    mse = nn.MSELoss()

    # Checkpoints
    checkpoint_iterations = set(checkpoint_iterations)
    checkpoint_outputs = {}

    i = 0

    # Training closure
    def closure():

        nonlocal i, net_input

        # Input noise regularisation (from lab)
        if reg_noise_std > 0:
            net_input = net_input_saved + (noise.normal_() * reg_noise_std)

        # Generate HR reconstruction
        out = net(net_input)

        # Remove extra padded pixels
        out = out[:, :, :height, :width]

        # Downsample HR reconstruction
        out_lr = F.interpolate(
            out,
            size=lr_tensor.shape[-2:],
            mode='bicubic',
            align_corners=False,
            antialias=True
        )

        # Super-resolution loss
        total_loss = mse(out_lr, lr_tensor)

        total_loss.backward()

        # Save intermediate reconstructions
        if i in checkpoint_iterations and i < num_iter:

            with torch.no_grad():
                checkpoint_out = net(net_input_saved)
                checkpoint_out = checkpoint_out[:, :, :height, :width]

            checkpoint_outputs[i] = torch_to_np(checkpoint_out)

        # Print training progress
        if i % 100 == 0:
            print('Iteration:', i, 'Loss:', total_loss.item())

        i += 1

        return total_loss

    # Optimisation
    parameters = get_params(
        'net',
        net,
        net_input
    )

    optimize(
        OPTIMIZER,
        parameters,
        closure,
        learning_rate,
        num_iter
    )

    # Final reconstruction using original input
    with torch.no_grad():
        out = net(net_input_saved)
        out = out[:, :, :height, :width]

    checkpoint_outputs[num_iter] = torch_to_np(out)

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
            "lpips": lpips_score
        }

        print(f"\nDIP Results - Iteration {iteration}")
        print("PSNR:", psnr)
        print("SSIM:", ssim)
        print("LPIPS:", lpips_score)

    return checkpoint_results
