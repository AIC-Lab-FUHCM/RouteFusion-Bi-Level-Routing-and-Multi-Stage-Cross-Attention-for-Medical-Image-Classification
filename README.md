# RouteFusion: Bi-Level Routing and Multi-Stage Cross-Attention for Medical Image Classification

RouteFusion adds bi-level routing attention and multi-stage cross-attention to the MedViTV2 backbone for classification on MedMNIST.

## Paper checkpoints

[Download the paper checkpoints from Google Drive](https://drive.google.com/drive/folders/1i7HvqT0RJAgipnz4Kl4u_Pwptb0IX-ef). If Drive prompts you for access, request viewer access to this folder.

The folder contains 18 checkpoints (25.03 GB in total). Each checkpoint was selected by the highest validation AUC for one model, dataset and seed. The paper reports test results from these checkpoints.

| Model | Folder | Seeds |
| --- | --- | --- |
| MedViTV2-Large (our reimplementation) | `original` | 43, 44, 45 |
| RouteFusion (BRA + multi-stage cross-attention) | `bra_cross` | 43, 44, 45 |

Both models are available for `retinamnist`, `dermamnist` and `breastmnist` at 224 × 224 resolution. Keep the dataset, model and seed folders when downloading, since every file is named `MedViT_large_best.pth`.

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
