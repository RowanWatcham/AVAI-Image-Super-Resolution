# AVAI Image Super-Resolution

Compares Deep Image Prior (DIP), a SIREN-based Implicit Neural Representation (INR) and EDSR against bicubic interpolation for ×8 and ×16 super-resolution on DIV2K.

## Data

`--data-dir` should point to a folder containing:

```
DIV2K_train_HR/      DIV2K_train_LR_x8/    (EDSR training only)
DIV2K_valid_HR/      DIV2K_valid_LR_x8/    (testing)
```

## Usage

```bash
python main.py --method edsr --noise all --num-images 10 --data-dir <data>                  # trains edsr ×8 clean + noise
python main.py --method edsr --noise all --num-images 10 --data-dir <data> --downscale 2    # trains edsr ×16 from those ×8 models

python main.py --method all --edsr-models both --noise all \ 
   --num-images 10 --data-dir <data>                                                   # trains all methods/models ×8 clean + noise
```

| Argument | Default | Description |
|---|---|---|
| `--method` | required | `dip`, `inr`, `edsr` or `all` |
| `--noise` | `clean` | `clean` (0), `low` (0.01), `medium` (0.025), `high` (0.05), `very_high` (0.1) or `all` |
| `--downscale` | `1` | `1` for ×8, `2` for ×16 |
| `--crop-size` | `256` | Central HR crop size; `0` uses the full image |
| `--num-images` | `20` | Number of validation images, starting from 0801 |
| `--seed` | `42` | Random seed (noise and DIP/INR initialisation) |
| `--data-dir` | `data` | Folder containing the DIV2K folders |
| `--checkpoint` | none | EDSR only: test this saved model instead of training |
| `--edsr-models` | `both` | EDSR only: `clean`, `noise` (noise-trained) or `both` |

## How testing works

For each test image, `main.py`:
1. loads the HR/LR pair and takes a central crop;
2. for ×16, downscales the ×8 LR image by a further 2;
3. adds Gaussian noise for each selected noise level. The noise is seeded per image and noise level, so every method gets the same noisy input;
4. runs each method and records PSNR, SSIM, LPIPS and runtime.

DIP and INR are optimised from scratch on each image. EDSR is trained once on DIV2K train (the last 10 images are held out for validation) before testing starts.

Results are saved to `results/<METHOD>/run_<timestamp>/`:
- `images/`: HR, LR and super-resolved outputs
- `metrics/<method>_results.csv`: scores for each image (rewritten after each image)
- `metrics/<method>_summary.csv`: mean and std for each setting
- `config.json`: the settings used for the run

## EDSR checkpoints

Trained models are saved in `methods/EDSR/checkpoints/`:
- `<name>.pth`: latest epoch
- `<name>_best.pth`: best validation PSNR
- `<name>_log.csv`, `<name>_config.json`: written when training finishes

If a finished model with the same config exists, it is loaded instead of being retrained. An unfinished model (no `_log.csv`) is retrained from scratch.

To test a specific checkpoint without training, pass `--checkpoint`:

```bash
python main.py --method edsr --noise all --num-images 10 \
  --checkpoint methods/EDSR/checkpoints/edsr_x8_epochs20_pretrained_best.pth
```

A filename containing `_noise` is recorded as the noise-trained model. Add `--downscale 2` for ×16 checkpoints.

The ×8 model is fine-tuned from the official ×4 EDSR weights, which are downloaded on first use. If the download fails, fetch the file manually:

```bash
curl -L -o methods/EDSR/pretrained/edsr_baseline_x4-6b446fab.pt \
  https://cv.snu.ac.kr/research/EDSR/models/edsr_baseline_x4-6b446fab.pt
```
