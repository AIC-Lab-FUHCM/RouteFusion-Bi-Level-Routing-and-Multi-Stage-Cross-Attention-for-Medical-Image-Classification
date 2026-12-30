# RouteFusion: Bi-Level Routing and Multi-Stage Cross-Attention for Medical Image Classification

RouteFusion adds bi-level routing attention and multi-stage cross-attention to the MedViTV2 backbone for classification on MedMNIST.

## Setup

The pinned dependencies target a Colab GPU runtime with Python 3.13 on Linux x86-64 and CUDA 13.0.

```bash
python -m pip install -r requirements.txt
```

## Train and evaluate

Run from the repository root. For example, these commands train the two models on RetinaMNIST with seed 43.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -u main.py --dataset retinamnist --seed 43 --batch_size 128 --epochs 100 --checkpoint_dir ./checkpoints --original --no-resume
python -u main.py --dataset retinamnist --seed 43 --batch_size 128 --epochs 100 --checkpoint_dir ./checkpoints --no-resume
```

The second command uses the default BRA + multi-stage cross-attention variant. For the runs reported in the paper, use seeds 43, 44 and 45 for each variant on `retinamnist`, `dermamnist` and `breastmnist`. The script evaluates the best validation checkpoint on the test split.

## Grad-CAM

```bash
python Heatmap/GradCam_MedViT_large.py --dataset retinamnist --variant both --seed 43 --test-index 0 --checkpoint-dir ./checkpoints
```

The backbone code is adapted from [MedViTV2](https://github.com/Omid-Nejati/MedViTV2). The original license is included in [LICENSE](LICENSE).
