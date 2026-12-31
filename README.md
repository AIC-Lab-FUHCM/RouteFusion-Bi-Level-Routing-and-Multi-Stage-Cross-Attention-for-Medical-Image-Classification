# RouteFusion: Bi-Level Routing and Multi-Stage Cross-Attention for Medical Image Classification

RouteFusion adds bi-level routing attention and multi-stage cross-attention to the MedViTV2 backbone for classification on MedMNIST.

## Paper checkpoints

[Download checkpoints and training logs from Google Drive](https://drive.google.com/drive/folders/1i7HvqT0RJAgipnz4Kl4u_Pwptb0IX-ef). Anyone with the link can view and download the files.

The release covers 18 training runs (3 datasets × 2 models × 3 seeds). It contains 36 checkpoints and 18 JSON logs, about 50.07 GB in total. To inspect the reported scores, download just the JSON logs.

| Model | Folder | Seeds |
| --- | --- | --- |
| MedViTV2-Large (our reimplementation) | `original` | 43, 44, 45 |
| RouteFusion (BRA + multi-stage cross-attention) | `bra_cross` | 43, 44, 45 |

Both models are available for `retinamnist`, `dermamnist` and `breastmnist` at 224 × 224 resolution. Keep the folder structure `<dataset>/<model folder>/seed_<seed>/`. Each run contains three files.

| File | Contents |
| --- | --- |
| `MedViT_large_best.pth` | Checkpoint with the highest validation AUC. This is the model used for the reported test scores and Grad-CAM. |
| `MedViT_large_last.pth` | Training state at epoch 100, including the optimizer, scheduler and random number generator states. Keep the matching best checkpoint alongside it when resuming. |
| `MedViT_large_log.json` | Run settings, per-epoch training and validation metrics, best epoch, test AUC and test accuracy. |

For the [Grad-CAM example](#grad-cam), download only the two RetinaMNIST checkpoints for seed 43 and place them under the repository root as shown below.

```text
checkpoints/
└── retinamnist/
    ├── original/seed_43/MedViT_large_best.pth
    └── bra_cross/seed_43/MedViT_large_best.pth
```

## Setup

The pinned dependencies target a Colab GPU runtime with Python 3.13 on Linux x86-64 and CUDA 13.0.

```bash
python -m pip install -r requirements.txt
```

## Train and evaluate

Run from the repository root. These commands train both models from scratch on RetinaMNIST with seed 43. They write to `./checkpoints/training` to keep downloaded checkpoints intact.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -u main.py --dataset retinamnist --seed 43 --batch_size 128 --epochs 100 --checkpoint_dir ./checkpoints/training --original --no-resume
python -u main.py --dataset retinamnist --seed 43 --batch_size 128 --epochs 100 --checkpoint_dir ./checkpoints/training --no-resume
```

The second command uses the default BRA + multi-stage cross-attention variant. For the runs reported in the paper, use seeds 43, 44 and 45 for each variant on `retinamnist`, `dermamnist` and `breastmnist`. The script evaluates the best validation checkpoint on the test split.

## Grad-CAM

After setup, run this command to compare both downloaded checkpoints on the same test image and target class. To use models trained with the commands above, set `--checkpoint-dir ./checkpoints/training`.

```bash
python Heatmap/GradCam_MedViT_large.py --dataset retinamnist --variant both --seed 43 --test-index 0 --checkpoint-dir ./checkpoints
```

The backbone code is adapted from [MedViTV2](https://github.com/Omid-Nejati/MedViTV2). The original license is included in [LICENSE](LICENSE).
