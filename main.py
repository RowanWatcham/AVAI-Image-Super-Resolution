
import os
import time
import json
import argparse
from datetime import datetime
import random
import numpy as np
import pandas as pd

from utils.dataset import get_image_pairs, load_pair, crop_pair
from utils.common_utils import np_to_pil, get_noisy_image, downsample_image

from run_dip import run_dip
from run_inr import run_inr
from run_edsr import train_edsr, run_edsr


parser = argparse.ArgumentParser()
parser.add_argument(
    "--method",
    type=str,
    choices=["dip", "inr", "edsr", "all"],
    required=True,
    help="Method to run ('all' = dip + inr + edsr)"
)

parser.add_argument(
    "--noise",
    type=str,
    choices=["clean", "low", "high", "all"],
    default="clean",
    help="Noise condition"
)

parser.add_argument(
    "--downscale",
    type=int,
    choices=[1, 2],
    default=1,
    help="Additional downscaling factor"
)
parser.add_argument(
    "--crop-size",
    type=int,
    default=0,
    help="Crop size (0 means use full image)"
)

args = parser.parse_args()

if args.method == "all":
    methods = ["dip", "inr", "edsr"]
else:
    methods = [args.method]
downscale = args.downscale
scale = 8 * downscale


hr_dir = "data/DIV2K_valid_HR"
lr_dir = "data/DIV2K_valid_LR_x8"

pairs = get_image_pairs(hr_dir, lr_dir, scale=8)

noise_levels = {
    "clean": 0.0,
    "low": 0.01,
    "high": 0.05
}

selected_noise_levels = (
    noise_levels if args.noise == "all"
    else {args.noise: noise_levels[args.noise]}
)

selected_pairs = pairs[:10]

# seed = random.randint(0, 2**32 - 1)
seed = 42
np.random.seed(seed)


for method in methods:

    # Experiment configurations
    if method == "dip":

        experiments = [
            # Learning rate experiments
            # {"iterations": 2000, "lr": 0.005, "noise": 0.03},
            # {"iterations": 2000, "lr": 0.01,  "noise": 0.03},
            # {"iterations": 2000, "lr": 0.02,  "noise": 0.03},

            # Iteration experiments
            {"iterations": 1000, "lr": 0.01, "noise": 0.03},
            # {"iterations": 2000, "lr": 0.01, "noise": 0.03},
            # {"iterations": 4000, "lr": 0.01, "noise": 0.03},

            # Input regularisation noise experiments
            # {"iterations": 2000, "lr": 0.01, "noise": 0.0},
            # {"iterations": 2000, "lr": 0.01, "noise": 0.03},
            # {"iterations": 2000, "lr": 0.01, "noise": 0.05},
        ]

    elif method == "inr":

        experiments = [
            # Learning rate experiments
            # {"iterations": 2000, "lr": 0.00005, "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0001,  "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0005,  "hidden_features": 256, "hidden_layers": 3},

            # Iteration experiments
            {"iterations": 1000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 4000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},

            # Hidden feature experiments
            # {"iterations": 2000, "lr": 0.0001, "hidden_features": 128, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},
        ]

    elif method == "edsr":

        # EDSR is trained once on DIV2K train (on clean images), then tested.
        # One epoch uses each training image `repeat` times, as a random patch.
        experiments = [
            # Fine-tuned from the official x4 EDSR weights
            {"epochs": 20, "lr": 1e-4, "decay_epochs": [10], "batch_size": 16,
             "lr_patch_size": 32, "repeat": 8, "pretrained": True},

            # Trained from scratch
            # {"epochs": 20, "lr": 1e-4, "decay_epochs": [10], "batch_size": 16,
            #  "lr_patch_size": 32, "repeat": 8, "pretrained": False},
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


    # Save experiment configuration
    config_data = {
        "dataset": "DIV2K",
        "scale": scale,
        "method": method,
        "seed": seed,
        "number_of_images": len(selected_pairs),
        "noise_levels": selected_noise_levels,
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

    # EDSR: train (or load) one model per experiment before testing
    if method == "edsr":

        edsr_models = []

        for config in experiments:
            edsr_models.append(train_edsr(config, downscale=downscale, seed=seed))


    for image_index, (hr_path, lr_path) in enumerate(selected_pairs):

        image_name = os.path.splitext(os.path.basename(hr_path))[0]

        print(f"\nProcessing image {image_index + 1}/{len(selected_pairs)}")
        print("Image:", image_name)

        # Load HR and LR images
        hr, lr = load_pair(hr_path, lr_path)

        if downscale > 1:
            lr_pil = np_to_pil(lr)
            lr_pil = downsample_image(lr_pil, factor=downscale)
            lr = np.array(lr_pil).astype("float32") / 255.0
            lr = lr.transpose(2, 0, 1)

        hr, lr = crop_pair(hr, lr, args.crop_size, scale)

        np_to_pil(hr).save(os.path.join(images_dir, f"{image_name}_hr.png"))
        np_to_pil(lr).save(os.path.join(images_dir, f"{image_name}_lr.png"))

        # Seed the noise per image, so every method gets exactly the same noisy image
        np.random.seed(seed + image_index)

        for noise_name, sigma in selected_noise_levels.items():

            if sigma == 0:
                noisy_lr = lr
            else:
                _, noisy_lr = get_noisy_image(lr, sigma)

            if method == "dip":

                for (learning_rate, noise_std), checkpoints in run_groups.items():

                    max_iterations = max(checkpoints)

                    print("\n-----------------------------------")
                    print("Running DIP")
                    print("Learning rate:", learning_rate)
                    print("Noise condition:", noise_name)
                    print("Noise standard deviation:", sigma)
                    print("Checkpoints:", checkpoints)
                    print("-----------------------------------")

                    checkpoint_results = run_dip(
                        hr,
                        noisy_lr,
                        num_iter=max_iterations,
                        learning_rate=learning_rate,
                        reg_noise_std=noise_std,
                        seed=seed,
                        checkpoint_iterations=checkpoints
                    )

                    for iteration in checkpoints:

                        result = checkpoint_results[iteration]

                        sr = result["sr"]
                        psnr = result["psnr"]
                        ssim = result["ssim"]
                        lpips_score = result["lpips"]
                        checkpoint_time = result["time"]

                        image_filename = (
                            f"{image_name}_"
                            f"{noise_name}_"
                            f"iter{iteration}_"
                            f"lr{learning_rate}_"
                            f"noise{noise_std}.png"
                        )

                        np_to_pil(sr).save(os.path.join(images_dir, image_filename))

                        results.append({
                            "Image": image_name,
                            "Noise_Level": noise_name,
                            "Noise_Std": sigma,
                            "Iterations": iteration,
                            "Learning_Rate": learning_rate,
                            "Seed": seed,
                            "scale": scale,
                            "crop_size": args.crop_size,
                            "PSNR": psnr,
                            "SSIM": ssim,
                            "LPIPS": lpips_score,
                            "Runtime_seconds": checkpoint_time,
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
                    print("Noise condition:", noise_name)
                    print("-----------------------------------")

                    start_time = time.time()

                    sr, psnr, ssim, lpips_score = run_inr(
                        hr,
                        noisy_lr,
                        num_iter=iterations,
                        learning_rate=learning_rate,
                        hidden_features=hidden_features,
                        hidden_layers=hidden_layers,
                        seed=seed
                    )

                    runtime = time.time() - start_time

                    image_filename = (
                        f"{image_name}_"
                        f"{noise_name}_"
                        f"iter{iterations}_"
                        f"lr{learning_rate}_"
                        f"features{hidden_features}_"
                        f"layers{hidden_layers}.png"
                    )

                    np_to_pil(sr).save(os.path.join(images_dir, image_filename))

                    results.append({
                        "Image": image_name,
                        "Noise_Level": noise_name,
                        "Noise_Std": sigma,
                        "Iterations": iterations,
                        "Learning_Rate": learning_rate,
                        "Hidden_Features": hidden_features,
                        "Hidden_Layers": hidden_layers,
                        "Seed": seed,
                        "scale": scale,
                        "crop_size": args.crop_size,
                        "PSNR": psnr,
                        "SSIM": ssim,
                        "LPIPS": lpips_score,
                        "Runtime_seconds": runtime
                    })

            elif method == "edsr":

                for config, (model, training_time) in zip(experiments, edsr_models):

                    print("\n-----------------------------------")
                    print("Running EDSR")
                    print("Epochs:", config["epochs"])
                    print("Pretrained:", config["pretrained"])
                    print("Noise condition:", noise_name)
                    print("-----------------------------------")

                    start_time = time.time()

                    sr, psnr, ssim, lpips_score = run_edsr(hr, noisy_lr, model)

                    runtime = time.time() - start_time

                    image_filename = (
                        f"{image_name}_"
                        f"{noise_name}_"
                        f"epochs{config['epochs']}_"
                        f"pretrained{config['pretrained']}.png"
                    )

                    np_to_pil(sr).save(os.path.join(images_dir, image_filename))

                    results.append({
                        "Image": image_name,
                        "Noise_Level": noise_name,
                        "Noise_Std": sigma,
                        "Epochs": config["epochs"],
                        "Learning_Rate": config["lr"],
                        "Pretrained": config["pretrained"],
                        "Seed": seed,
                        "scale": scale,
                        "crop_size": args.crop_size,
                        "PSNR": psnr,
                        "SSIM": ssim,
                        "LPIPS": lpips_score,
                        "Runtime_seconds": runtime,
                        "Training_Time_seconds": training_time,
                    })

        # Save results after each image
        df = pd.DataFrame(results)

        df.to_csv(os.path.join(metrics_dir, f"{method}_results.csv"), index=False)


    # Calculate average results
    df = pd.DataFrame(results)

    if method == "dip":
        group_columns = ["Noise_Level", "Iterations", "Learning_Rate", "Noise_Std"]
    elif method == "inr":
        group_columns = ["Noise_Level", "Iterations", "Learning_Rate", "Hidden_Features", "Hidden_Layers", "Noise_Std"]
    else:
        group_columns = ["Noise_Level", "Epochs", "Learning_Rate", "Pretrained", "Noise_Std"]

    summary = df.groupby(group_columns)[
        ["PSNR", "SSIM", "LPIPS", "Runtime_seconds"]
    ].agg(["mean", "std"])

    summary.to_csv(os.path.join(metrics_dir, f"{method}_summary.csv"))

    print("\n===================================")
    print(f"{method.upper()} EXPERIMENT SUMMARY")
    print("===================================")

    print(summary)

    print("\nResults saved in:", run_dir)
