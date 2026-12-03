"""
    This file initiates the experiments for DIP, INR and EDSR on the DIV2K validation set.
    It allows for different noise levels, downscaling factors, and crop sizes to be specified.
    The results are saved in structured formats -> Takes up most of the code in main.py.
"""

import os
import time
import json
import argparse
from datetime import datetime
import numpy as np
import pandas as pd

from utils.dataset import get_image_pairs, load_pair, crop_pair
from utils.common_utils import np_to_pil, get_noisy_image, downsample_image

from run_dip import run_dip
from run_inr import run_inr
from run_edsr import train_edsr, run_edsr, load_checkpoint


# Gaussian noise added to the LR image
NOISE_LEVELS = {
    "clean": 0.0,
    "low": 0.01,
    "medium": 0.025,
    "high": 0.05,
    "very_high": 0.1
}


def parse_args():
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
        choices=["clean", "low", "medium", "high", "very_high", "all"],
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
        default=256,
        help="Crop size (0 means use full image)"
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=20,
        help="The number of images to use"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed to use"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Folder containing the DIV2K HR and LR image folders"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="EDSR only: test the specified saved model instead of training "
             "(a filename containing '_noise' is treated as the noise-trained model)"
    )
    parser.add_argument(
        "--edsr-models",
        type=str,
        choices=["clean", "noise", "both"],
        default="clean",
        help="EDSR only: EDSR model(s) to train and test"
    )

    return parser.parse_args()

"""
    As there are a lot of parameters, with some overlapping, I decided not to add arguments for each of them, 
    but instead to define a set of experiments for each method.
"""
def get_experiments(method, best_params, edsr_models="both"):
    # Experiment configurations for each method
    if method == "dip":

        experiments = [
            # Learning rate experiments
            # {"iterations": 2000, "lr": 0.005, "noise": 0.03},
            # {"iterations": 2000, "lr": 0.01,  "noise": 0.03},
            # {"iterations": 2000, "lr": 0.02,  "noise": 0.03},

            # Iteration experiments
            # {"iterations": 1000, "lr": 0.01, "noise": 0.03},
            # {"iterations": 2000, "lr": 0.01, "noise": 0.03},
            # {"iterations": 4000, "lr": 0.01, "noise": 0.03},

            # Input regularisation noise experiments
            # {"iterations": 2000, "lr": 0.01, "noise": 0.0},
            # {"iterations": 2000, "lr": 0.01, "noise": 0.03},
            # {"iterations": 2000, "lr": 0.01, "noise": 0.05},
        ]

        if best_params:
            # One run, saving the iteration counts that were best at each noise level
            experiments = [
                {"iterations": n, "lr": best_params["dip"]["lr"], "noise": best_params["dip"]["reg_noise"]}
                for n in sorted(set(best_params["dip"]["iterations"].values()))
            ]
        else:
            # Default settings for DIP
            experiments = [
                {"iterations": 2000, "lr": 0.01, "noise": 0.03},
            ]

    elif method == "inr":

        experiments = [
            # Learning rate experiments
            # {"iterations": 2000, "lr": 0.00005, "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0001,  "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0005,  "hidden_features": 256, "hidden_layers": 3},

            # Iteration experiments
            # {"iterations": 1000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},
            # {"iterations": 4000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},

            # Hidden feature experiments
            # {"iterations": 2000, "lr": 0.0001, "hidden_features": 128, "hidden_layers": 3},
            # {"iterations": 2000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},
        ]

        if best_params:
            # The iteration counts that were best at each noise level
            experiments = [
                {"iterations": n, "lr": best_params["inr"]["lr"],
                 "hidden_features": best_params["inr"]["hidden_features"], "hidden_layers": 3}
                for n in sorted(set(best_params["inr"]["iterations"].values()))
            ]
        else:
            # Default settings for INR
            experiments = [
                {"iterations": 2000, "lr": 0.0001, "hidden_features": 256, "hidden_layers": 3},
            ]

    elif method == "edsr":

        # Fine-tuned from the official x4 EDSR weights, on clean images
        clean = {"epochs": 20, "lr": 1e-4, "decay_epochs": [10], "batch_size": 16,
                 "lr_patch_size": 32, "repeat": 8, "pretrained": True, "train_noise": []}

        # Same as above, with noise added to the training inputs
        noise = dict(clean, train_noise=list(NOISE_LEVELS.values()))

        # Trained from scratch
        # scratch = dict(clean, pretrained=False)

        # Chosen with --edsr-models
        experiments = {
            "clean": [clean],
            "noise": [noise],
            "both": [clean, noise],
        }[edsr_models]

    print(experiments)
    return experiments


def group_dip_experiments(experiments):
    # Group DIP experiments by learning rate and input noise.
    # Different iteration counts share one optimisation run, makes testing much faster.
    run_groups = {}

    for config in experiments:
        key = (config["lr"], config["noise"])

        if key not in run_groups:
            run_groups[key] = []

        if config["iterations"] not in run_groups[key]:
            run_groups[key].append(config["iterations"])

    for key in run_groups:
        run_groups[key].sort()

    return run_groups


def load_test_image(hr_path, lr_path, downscale, crop_size):
    # Load HR and LR images
    hr, lr = load_pair(hr_path, lr_path)

    # For x16, downscale the x8 LR image by a further 2
    if downscale > 1:
        # Trim the LR image to an even size first. Otherwise odd sizes (e.g. 255 -> 127)
        # resize by slightly more than 2, shifting the x16 LR image relative to the HR one
        _, lr_height, lr_width = lr.shape
        lr = lr[:, :lr_height - lr_height % downscale, :lr_width - lr_width % downscale]

        lr_pil = np_to_pil(lr)
        lr_pil = downsample_image(lr_pil, factor=downscale)
        lr = np.array(lr_pil).astype("float32") / 255.0
        lr = lr.transpose(2, 0, 1)

    return crop_pair(hr, lr, crop_size, 8 * downscale)


def make_row(info, settings, psnr, ssim, lpips_score, runtime, **extra):
    # Results table row for a single image and noise level, with the settings used
    return {
        "Image": info["image_name"],
        "Noise_Level": info["noise_name"],
        "Noise_Std": info["sigma"],
        **settings,
        "Seed": info["seed"],
        "scale": info["scale"],
        "crop_size": info["crop_size"],
        "PSNR": psnr,
        "SSIM": ssim,
        "LPIPS": lpips_score,
        "Runtime_seconds": runtime,
        **extra,
    }


def run_dip_experiments(hr, noisy_lr, run_groups, info, images_dir):
    rows = []

    for (learning_rate, noise_std), checkpoints in run_groups.items():

        print("\n-----------------------------------")
        print("Running DIP")
        print("Learning rate:", learning_rate)
        print("Noise condition:", info["noise_name"])
        print("Noise standard deviation:", info["sigma"])
        print("Checkpoints:", checkpoints)
        print("-----------------------------------")

        checkpoint_results = run_dip(
            hr,
            noisy_lr,
            num_iter=max(checkpoints),
            learning_rate=learning_rate,
            reg_noise_std=noise_std,
            seed=info["seed"],
            checkpoint_iterations=checkpoints
        )

        for iteration in checkpoints:

            result = checkpoint_results[iteration]

            image_filename = (
                f"{info['image_name']}_"
                f"{info['noise_name']}_"
                f"iter{iteration}_"
                f"lr{learning_rate}_"
                f"noise{noise_std}.png"
            )

            np_to_pil(result["sr"]).save(os.path.join(images_dir, image_filename))

            settings = {
                "Iterations": iteration,
                "Learning_Rate": learning_rate,
                "Reg_Noise_Std": noise_std,
            }

            rows.append(make_row(
                info, settings, result["psnr"], result["ssim"], result["lpips"], result["time"]
            ))

    return rows


def run_inr_experiments(hr, noisy_lr, experiments, info, images_dir):
    rows = []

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
        print("Noise condition:", info["noise_name"])
        print("-----------------------------------")

        start_time = time.time()

        sr, psnr, ssim, lpips_score = run_inr(
            hr,
            noisy_lr,
            num_iter=iterations,
            learning_rate=learning_rate,
            hidden_features=hidden_features,
            hidden_layers=hidden_layers,
            seed=info["seed"]
        )

        runtime = time.time() - start_time

        image_filename = (
            f"{info['image_name']}_"
            f"{info['noise_name']}_"
            f"iter{iterations}_"
            f"lr{learning_rate}_"
            f"features{hidden_features}_"
            f"layers{hidden_layers}.png"
        )

        np_to_pil(sr).save(os.path.join(images_dir, image_filename))

        settings = {
            "Iterations": iterations,
            "Learning_Rate": learning_rate,
            "Hidden_Features": hidden_features,
            "Hidden_Layers": hidden_layers,
        }

        rows.append(make_row(
            info, settings, psnr, ssim, lpips_score, runtime
        ))

    return rows


def run_edsr_experiments(hr, noisy_lr, experiments, edsr_models, info, images_dir):
    rows = []

    for config, (model, training_time) in zip(experiments, edsr_models):

        print("\n-----------------------------------")
        print("Running EDSR")
        print("Epochs:", config["epochs"])
        print("Pretrained:", config["pretrained"])
        print("Noise-trained:", bool(config["train_noise"]))
        print("Noise condition:", info["noise_name"])
        print("-----------------------------------")

        start_time = time.time()

        sr, psnr, ssim, lpips_score = run_edsr(hr, noisy_lr, model)

        runtime = time.time() - start_time

        image_filename = (
            f"{info['image_name']}_"
            f"{info['noise_name']}_"
            f"epochs{config['epochs']}_"
            f"pretrained{config['pretrained']}_"
            f"noisetrained{bool(config['train_noise'])}.png"
        )

        np_to_pil(sr).save(os.path.join(images_dir, image_filename))

        settings = {
            "Epochs": config["epochs"],
            "Learning_Rate": config["lr"],
            "Pretrained": config["pretrained"],
            "Train_Noise": bool(config["train_noise"]),
        }

        rows.append(make_row(
            info, settings, psnr, ssim, lpips_score, runtime,
            Training_Time_seconds=training_time
        ))

    return rows


def save_summary(results, method, metrics_dir):
    # Calculate average results
    df = pd.DataFrame(results)

    if method == "dip":
        group_columns = ["Noise_Level", "Iterations", "Learning_Rate", "Noise_Std"]
    elif method == "inr":
        group_columns = ["Noise_Level", "Iterations", "Learning_Rate", "Hidden_Features", "Hidden_Layers", "Noise_Std"]
    else:
        group_columns = ["Noise_Level", "Epochs", "Learning_Rate", "Pretrained", "Train_Noise", "Noise_Std"]

    summary = df.groupby(group_columns)[
        ["PSNR", "SSIM", "LPIPS", "Runtime_seconds"]
    ].agg(["mean", "std"])

    summary.to_csv(os.path.join(metrics_dir, f"{method}_summary.csv"))

    print("\n===================================")
    print(f"{method.upper()} EXPERIMENT SUMMARY")
    print("===================================")

    print(summary)


def run_method(method, args, selected_pairs, selected_noise_levels, best_params, seed):
    downscale = args.downscale
    scale = 8 * downscale

    experiments = get_experiments(method, best_params, args.edsr_models)

    # EDSR: test a saved checkpoint, using the settings of the experiment it came from
    if method == "edsr" and args.checkpoint:
        noise_trained = "_noise" in os.path.basename(args.checkpoint)
        matching = [config for config in experiments if bool(config["train_noise"]) == noise_trained]
        if matching:
            experiments = matching[:1]
        else:
            # No matching experiment listed, so copy the first one and correct its noise setting
            train_noise = list(NOISE_LEVELS.values()) if noise_trained else []
            experiments = [dict(experiments[0], train_noise=train_noise)]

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
        "experiments": experiments,
        "checkpoint": args.checkpoint if method == "edsr" else None
    }

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config_data, f, indent=4)

    # EDSR: train (or load) one model per experiment before testing
    if method == "edsr" and args.checkpoint:
        edsr_models = [(load_checkpoint(args.checkpoint, scale), 0.0)]
    elif method == "edsr":
        edsr_models = [train_edsr(config, downscale=downscale, seed=seed, data_dir=args.data_dir) for config in experiments]

    results = []

    for image_index, (hr_path, lr_path) in enumerate(selected_pairs):

        image_name = os.path.splitext(os.path.basename(hr_path))[0]

        print(f"\nProcessing image {image_index + 1}/{len(selected_pairs)}")
        print("Image:", image_name)

        hr, lr = load_test_image(hr_path, lr_path, downscale, args.crop_size)

        np_to_pil(hr).save(os.path.join(images_dir, f"{image_name}_hr.png"))
        np_to_pil(lr).save(os.path.join(images_dir, f"{image_name}_lr.png"))

        for noise_name, sigma in selected_noise_levels.items():

            # Seed the noise per image and noise level, so every method gets exactly the
            # same noisy image, whichever noise levels are run
            np.random.seed(seed + 1000 * image_index + list(NOISE_LEVELS).index(noise_name))

            if sigma == 0:
                noisy_lr = lr
            else:
                _, noisy_lr = get_noisy_image(lr, sigma)

            info = {
                "image_name": image_name,
                "noise_name": noise_name,
                "sigma": sigma,
                "seed": seed,
                "scale": scale,
                "crop_size": args.crop_size,
            }

            # Use the best iteration count for this noise level, if tuned settings were loaded
            noise_experiments = experiments
            if best_params and method in ("dip", "inr"):
                iterations = best_params[method]["iterations"][f"{sigma:g}"]
                noise_experiments = [dict(experiments[0], iterations=iterations)]

            if method == "dip":
                groups = group_dip_experiments(noise_experiments)
                results += run_dip_experiments(hr, noisy_lr, groups, info, images_dir)
            elif method == "inr":
                results += run_inr_experiments(hr, noisy_lr, noise_experiments, info, images_dir)
            elif method == "edsr":
                results += run_edsr_experiments(hr, noisy_lr, experiments, edsr_models, info, images_dir)

        # Save results after each image
        pd.DataFrame(results).to_csv(os.path.join(metrics_dir, f"{method}_results.csv"), index=False)

    save_summary(results, method, metrics_dir)

    print("\nResults saved in:", run_dir)


def main():
    args = parse_args()

    if args.method == "all":
        methods = ["dip", "inr", "edsr"]
    else:
        methods = [args.method]

    hr_dir = os.path.join(args.data_dir, "DIV2K_valid_HR")
    lr_dir = os.path.join(args.data_dir, "DIV2K_valid_LR_x8")

    # Check the dataset is where main.py expects it
    for directory in (hr_dir, lr_dir):
        if not os.path.isdir(directory):
            raise FileNotFoundError(f"Data folder not found: {os.path.abspath(directory)}")

    pairs = get_image_pairs(hr_dir, lr_dir, scale=8)

    if not pairs:
        raise FileNotFoundError(f"No matching HR/LR image pairs found in {hr_dir} and {lr_dir}")

    selected_pairs = pairs[:args.num_images]

    selected_noise_levels = (
        NOISE_LEVELS if args.noise == "all"
        else {args.noise: NOISE_LEVELS[args.noise]}
    )

    np.random.seed(args.seed)

    best_params = None

    if os.path.exists("best_params.json"):
        with open("best_params.json") as f:
            best_params = json.load(f)
        print("Using the best DIP/INR settings from best_params.json")

    for method in methods:
        run_method(method, args, selected_pairs, selected_noise_levels, best_params, args.seed)


if __name__ == "__main__":
    main()
