
import torch
import torch.nn as nn
import torch.nn.functional as F

from methods.DIP.skip import skip

from utils.common_utils import (
    get_noise,
    get_params,
    optimize,
    np_to_torch,
    torch_to_np,
    np_to_pil
)

from utils.dataset import get_image_pairs, load_pair
from utils.evaluation import evaluate


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load dataset
hr_dir = "data/DIV2K_valid_HR"
lr_dir = "data/DIV2K_valid_LR_x8"

pairs = get_image_pairs(hr_dir, lr_dir, scale=8)
hr, lr = load_pair(*pairs[0])

height, width = hr.shape[1:]
print("HR shape:", hr.shape)
print("LR shape:", lr.shape)

# Pad to sizes divisible by 32 (2^5) as there will be 5 rounds of downsampling
input_height = ((height + 32 - 1) // 32) * 32
input_width = ((width + 32 - 1) // 32) * 32

#training parameters
reg_noise_std = 1./30.
LR = 0.01

OPTIMIZER='adam'
# OPTIMIZER='LBFGS'
show_every = 100

num_iter = 500
input_depth = 32

net = skip(
    num_input_channels=input_depth,
    num_output_channels=3,
    num_channels_down=[16, 32, 64, 128, 128], # No. feature channels at each scale - Encoder
    num_channels_up=[16, 32, 64, 128, 128],   # No. feature channels - Decoder
    num_channels_skip=[4, 4, 4, 4, 4],
    upsample_mode='bilinear',
    pad='reflection'
).to(device)


# Generate random noisy input
net_input = get_noise(
    input_depth,
    'noise',
    (input_height, input_width)
).to(device)


lr_tensor = np_to_torch(lr).to(device)

net_input_saved = net_input.detach().clone()
noise = net_input.detach().clone()

# Loss
mse = nn.MSELoss()

i = 0

def closure():

    global i

    if reg_noise_std > 0:
        net_input = net_input_saved + (noise.normal_() * reg_noise_std)

    out = net(net_input)
    out = out[:, :, :height, :width]

    out_lr = F.interpolate(
        out,
        size=lr_tensor.shape[-2:],
        mode='bicubic',
        align_corners=False,
        antialias=True
    )

    total_loss = mse(out_lr, lr_tensor)
    total_loss.backward()

    if i % 100 == 0:
        print(
            'Iteration:', i,
            'Loss:', total_loss.item()
        )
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
    LR,
    num_iter
)

# Generate reconstructed HR image
with torch.no_grad():
    out = net(net_input_saved)
    out = out[:, :, :height, :width] # Remove the padding

sr = torch_to_np(out)

print("SR shape:", sr.shape)


# Evaluation
psnr, ssim, lpips_score = evaluate(
    hr.transpose(1, 2, 0),
    sr.transpose(1, 2, 0)
)

print("\nDIP Super-Resolution Results")
print("PSNR:", psnr)
print("SSIM:", ssim)
print("LPIPS:", lpips_score)

np_to_pil(sr).save("dip_sr.png")
