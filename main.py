
import os
import time
import json
import argparse
from datetime import datetime
import random
import pandas as pd

from utils.dataset import get_image_pairs, load_pair
from utils.common_utils import np_to_pil

from dip import run_dip
from inr import run_inr


parser = argparse.ArgumentParser()
parser.add_argument(
    "--method",
    type=str,
    choices=["dip", "inr"],
    required=True,
    help="Method to run"
)

args = parser.parse_args()
method = args.method


hr_dir = "data/DIV2K_valid_HR"
lr_dir = "data/DIV2K_valid_LR_x8"

pairs = get_image_pairs(hr_dir, lr_dir, scale=8)


# Experiment configurations
if method == "dip":

    experiments = [
        {"iterations": 1000, "lr": 0.01, "noise": 0.0},
        {"iterations": 2000, "lr": 0.01, "noise": 0.0},
        {"iterations": 4000, "lr": 0.01, "noise": 0.0},
    ]

elif method == "inr":

    experiments = [
        {"iterations": 2000, "lr": 1e-4, "hidden_features": 256, "hidden_layers": 3},
        {"iterations": 4000, "lr": 1e-4, "hidden_features": 256, "hidden_layers": 3},
    ]


# Unique folder for each run
run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
run_dir = os.path.join("results", method.upper(), f"run_{run_id}")

images_dir = os.path.join(run_dir, "images")
metrics_dir = os.path.join(run_dir, "metrics")

os.makedirs(images_dir, exist_ok=True)
os.makedirs(metrics_dir, exist_ok=True)

print("Method:", method.upper())
print("Experiment folder:", run_dir)

selected_pairs = pairs[:3]
# seed = random.randint(0, 2**32 - 1)
seed = 42


# Save experiment configuration
config_data = {
    "dataset": "DIV2K",
    "scale": 8,
    "method": method,
    "seed": seed,
    "number_of_images": len(selected_pairs),
    "experiments": experiments
}

with open(os.path.join(run_dir, "config.json"), "w") as f:
    json.dump(config_data, f, indent=4)


results = []

# DIP: group experiments by learning rate and input noise.
# Different iteration counts share one optimisation run.
if method == "dip":

    run_groups = {}

    for config in experiments:
        key = (config["lr"], config["noise"])

        if key not in run_groups:
            run_groups[key] = []

        if config["iterations"] not in run_groups[key]:
            run_groups[key].append(config["iterations"])

    for key in run_groups:
        run_groups[key].sort()


for image_index, (hr_path, lr_path) in enumerate(selected_pairs):

    image_name = os.path.splitext(os.path.basename(hr_path))[0]

    print(f"\nProcessing image {image_index + 1}/{len(selected_pairs)}")
    print("Image:", image_name)

    # Load HR and LR images
    hr, lr = load_pair(hr_path, lr_path)


    if method == "dip":

        for (learning_rate, noise_std), checkpoints in run_groups.items():

            max_iterations = max(checkpoints)

            print("\n-----------------------------------")
            print("Running DIP")
            print("Learning rate:", learning_rate)
            print("Noise standard deviation:", noise_std)
            print("Checkpoints:", checkpoints)
            print("-----------------------------------")

            start_time = time.time()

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

            for iteration in checkpoints:

                result = checkpoint_results[iteration]

                sr = result["sr"]
                psnr = result["psnr"]
                ssim = result["ssim"]
                lpips_score = result["lpips"]

                image_filename = (
                    f"{image_name}_"
                    f"iter{iteration}_"
                    f"lr{learning_rate}_"
                    f"noise{noise_std}.png"
                )

                np_to_pil(sr).save(
                    os.path.join(images_dir, image_filename)
                )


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

    elif method == "inr":

        for config in experiments:

            iterations = config["iterations"]
            learning_rate = config["lr"]
            hidden_features = config["hidden_features"]
            hidden_layers = config["hidden_layers"]

            print("\n-----------------------------------")
            print("Running INR")
            print("Iterations:", iterations)
            print("Learning rate:", learning_rate)
            print("Hidden features:", hidden_features)
            print("Hidden layers:", hidden_layers)
            print("-----------------------------------")

            start_time = time.time()

            sr, psnr, ssim, lpips_score = run_inr(
                hr,
                lr,
                num_iter=iterations,
                learning_rate=learning_rate,
                hidden_features=hidden_features,
                hidden_layers=hidden_layers,
                seed=seed
            )

            runtime = time.time() - start_time

            image_filename = (
                f"{image_name}_"
                f"iter{iterations}_"
                f"lr{learning_rate}_"
                f"features{hidden_features}_"
                f"layers{hidden_layers}.png"
            )

            np_to_pil(sr).save(
                os.path.join(images_dir, image_filename)
            )

            results.append({
                "Image": image_name,
                "Iterations": iterations,
                "Learning_Rate": learning_rate,
                "Hidden_Features": hidden_features,
                "Hidden_Layers": hidden_layers,
                "Seed": seed,
                "PSNR": psnr,
                "SSIM": ssim,
                "LPIPS": lpips_score,
                "Run_Runtime_seconds": runtime
            })

    # Save results after each image
    df = pd.DataFrame(results)

    df.to_csv(
        os.path.join(metrics_dir, f"{method}_results.csv"),
        index=False
    )


# Calculate average results
df = pd.DataFrame(results)

if method == "dip":
    group_columns = ["Iterations", "Learning_Rate", "Noise_Std"]
else:
    group_columns = [
        "Iterations", "Learning_Rate",
        "Hidden_Features", "Hidden_Layers"
    ]

summary = df.groupby(group_columns)[
    ["PSNR", "SSIM", "LPIPS", "Run_Runtime_seconds"]
].agg(["mean", "std"])

summary.to_csv(
    os.path.join(metrics_dir, f"{method}_summary.csv")
)

print("\n===================================")
print(f"{method.upper()} EXPERIMENT SUMMARY")
print("===================================")

print(summary)

print("\nResults saved in:", run_dir)
