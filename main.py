
import os
import time
import json
from datetime import datetime

import pandas as pd

from utils.dataset import get_image_pairs, load_pair
from utils.common_utils import np_to_pil

from dip import run_dip


hr_dir = "data/DIV2K_valid_HR"
lr_dir = "data/DIV2K_valid_LR_x8"

pairs = get_image_pairs(hr_dir, lr_dir, scale=8)


# Experiment configurations
experiments = [
    {"iterations": 1000, "lr": 0.01,  "noise": 0.0},
    {"iterations": 2000, "lr": 0.01,  "noise": 0.0},
    {"iterations": 4000, "lr": 0.01,  "noise": 0.0},

    {"iterations": 2000, "lr": 0.01,  "noise": 0.05},
    {"iterations": 4000, "lr": 0.01,  "noise": 0.05},

    {"iterations": 2000, "lr": 0.001, "noise": 0.05},
    {"iterations": 2000, "lr": 0.005, "noise": 0.05},
]

# Unique folder for each run
run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
run_dir = os.path.join("results", "DIP", f"run_{run_id}")

images_dir = os.path.join(run_dir, "images")
metrics_dir = os.path.join(run_dir, "metrics")

os.makedirs(images_dir, exist_ok=True)
os.makedirs(metrics_dir, exist_ok=True)

print("Experiment folder:", run_dir)

selected_pairs = pairs[:3] # Use 3 images initially - TO CHANGE
seed = 42


# Save experiment configuration
config_data = {
    "dataset": "DIV2K",
    "scale": 8,
    "seed": seed,
    "number_of_images": len(selected_pairs),
    "experiments": experiments
}

with open(os.path.join(run_dir, "config.json"), "w") as f:
    json.dump(config_data, f, indent=4)


# Group experiments - Reduces experiment time
# Group by learning rate and input noise.
# Different iteration counts can share one run.

run_groups = {}

for config in experiments:

    key = (config["lr"], config["noise"])

    if key not in run_groups:
        run_groups[key] = []

    if config["iterations"] not in run_groups[key]:
        run_groups[key].append(config["iterations"])


# Sort iteration checkpoints
for key in run_groups:
    run_groups[key].sort()


results = []

for image_index, (hr_path, lr_path) in enumerate(selected_pairs):

    image_name = os.path.splitext(os.path.basename(hr_path))[0]
    
    print(f"\nProcessing image {image_index + 1}/{len(selected_pairs)}")
    print("Image:", image_name)

    # Load HR and LR images
    hr, lr = load_pair(hr_path, lr_path)

    # Each group requires a separate optimisation run
    for group_index, ((learning_rate, noise_std), checkpoints) in enumerate(
        run_groups.items()
    ):

        max_iterations = max(checkpoints)

        print("\n-----------------------------------")
        print("Running DIP")
        print("Learning rate:", learning_rate)
        print("Noise standard deviation:", noise_std)
        print("Checkpoints:", checkpoints)
        print("-----------------------------------")

        start_time = time.time()

        # Run DIP once for all requested checkpoints
        checkpoint_results = run_dip(
            hr,
            lr,
            num_iter=max_iterations,
            learning_rate=learning_rate,
            reg_noise_std=noise_std,
            seed=seed,
            checkpoint_iterations=checkpoints
        )

        runtime = time.time() - start_time

        # Process every checkpoint
        for iteration in checkpoints:

            result = checkpoint_results[iteration]

            sr = result["sr"]
            psnr = result["psnr"]
            ssim = result["ssim"]
            lpips_score = result["lpips"]

            # Save reconstructed image
            image_filename = (
                f"{image_name}_"
                f"iter{iteration}_"
                f"lr{learning_rate}_"
                f"noise{noise_std}.png"
            )

            image_path = os.path.join(
                images_dir,
                image_filename
            )

            np_to_pil(sr).save(image_path)

            # Store results
            results.append({
                "Image": image_name,
                "Iterations": iteration,
                "Learning_Rate": learning_rate,
                "Noise_Std": noise_std,
                "Seed": seed,
                "PSNR": psnr,
                "SSIM": ssim,
                "LPIPS": lpips_score,
                "Run_Runtime_seconds": runtime
            })

            print(f"\nCheckpoint: {iteration}")
            print(f"PSNR: {psnr:.4f}")
            print(f"SSIM: {ssim:.4f}")
            print(f"LPIPS: {lpips_score:.4f}")

        # Save results after each optimisation run
        df = pd.DataFrame(results)

        df.to_csv(
            os.path.join(metrics_dir, "dip_results.csv"),
            index=False
        )


# Calculate average results
df = pd.DataFrame(results)

summary = df.groupby(
    ["Iterations", "Learning_Rate", "Noise_Std"]
)[["PSNR", "SSIM", "LPIPS", "Run_Runtime_seconds"]].agg(
    ["mean", "std"]
)

summary.to_csv(
    os.path.join(metrics_dir, "dip_summary.csv")
)

print("\n===================================")
print("DIP EXPERIMENT SUMMARY")
print("===================================")

print(summary)

print("\nResults saved in:", run_dir)
