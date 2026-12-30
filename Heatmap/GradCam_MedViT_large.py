import argparse
import sys
from pathlib import Path

import medmnist
import numpy as np
import torch
from medmnist import INFO
from PIL import Image
from pytorch_grad_cam import (
    AblationCAM,
    EigenCAM,
    EigenGradCAM,
    FullGrad,
    GradCAM,
    GradCAMPlusPlus,
    LayerCAM,
    ScoreCAM,
    XGradCAM,
)
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import DATA_ROOT, IMAGE_SIZE, MEDMNIST_DATASETS, build_transform
from main import VARIANTS, build_model


MODEL_NAME = "MedViT_large"
VARIANT_LABELS = {
    "original": "Original",
    "bra_cross": "BRA + Cross-Attention",
}
METHODS = {
    "gradcam": GradCAM,
    "gradcam++": GradCAMPlusPlus,
    "scorecam": ScoreCAM,
    "ablationcam": AblationCAM,
    "xgradcam": XGradCAM,
    "eigencam": EigenCAM,
    "eigengradcam": EigenGradCAM,
    "layercam": LayerCAM,
    "fullgrad": FullGrad,
}


def get_args():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM for MedViT-Large.")
    parser.add_argument("--dataset", choices=MEDMNIST_DATASETS, default="retinamnist")
    parser.add_argument("--variant", choices=("original", "bra_cross", "both"), default="bra_cross")
    parser.add_argument("--seed", type=int, default=43, help="Seed of the trained checkpoint.")
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("/content/drive/MyDrive/Medvit_proposed/checkpoints"))
    parser.add_argument("--checkpoint", type=Path, help="Override the path for a single variant.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--test-index", type=int, help="Zero-based index in the MedMNIST test split.")
    source.add_argument("--image-path", type=Path, help="Use a local image instead of a test index.")
    parser.add_argument("--data-dir", type=Path, default=Path(DATA_ROOT))
    parser.add_argument("--target-class", type=int, help="Default: test label, or predicted class for a single external image.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--method", choices=METHODS, default="gradcam")
    parser.add_argument("--aug-smooth", "--aug_smooth", action="store_true")
    parser.add_argument("--eigen-smooth", "--eigen_smooth", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("gradcam_results"))
    args = parser.parse_args()

    if args.variant == "both" and args.checkpoint is not None:
        parser.error("--checkpoint only applies to a single variant.")
    if args.test_index is None and args.image_path is None:
        args.test_index = 0
    if args.test_index is not None and args.test_index < 0:
        parser.error("--test-index must be at least 0.")
    if args.variant == "both" and args.image_path is not None and args.target_class is None:
        parser.error("Specify --target-class when comparing both variants on an external image.")
    if args.target_class is not None and not 0 <= args.target_class < len(INFO[args.dataset]["label"]):
        parser.error("--target-class is out of range for the dataset.")
    if args.target_class is None and INFO[args.dataset]["task"] == "multi-label, binary-class":
        parser.error("Specify --target-class for a multi-label dataset.")
    return args


def load_image(args):
    if args.image_path is not None:
        with Image.open(args.image_path) as source:
            return source.convert("RGB"), args.image_path.stem, None

    args.data_dir.mkdir(parents=True, exist_ok=True)
    dataset_class = getattr(medmnist, INFO[args.dataset]["python_class"])
    dataset = dataset_class(
        split="test", root=str(args.data_dir), size=IMAGE_SIZE,
        as_rgb=True, download=True, mmap_mode="r",
    )
    if args.test_index >= len(dataset):
        raise ValueError(f"{args.dataset} has {len(dataset)} test images. Index {args.test_index} is out of range.")
    image, label = dataset[args.test_index]
    label = np.asarray(label)
    true_class = int(label.item()) if label.size == 1 else None
    return image.convert("RGB"), f"test_{args.test_index:04d}", true_class


def make_cam(args, variant, checkpoint_path, input_tensor, rgb, target_class):
    model = build_model(MODEL_NAME, VARIANTS[variant], len(INFO[args.dataset]["label"]))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("seed") != args.seed:
        raise ValueError(f"{checkpoint_path} has seed {checkpoint.get('seed')}, expected {args.seed}.")
    epoch = checkpoint["epoch"]
    if checkpoint.get("best_epoch", epoch) != epoch:
        raise ValueError(f"{checkpoint_path} does not contain the best epoch.")
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint

    model.to(input_tensor.device).eval()
    model.requires_grad_(False)
    target_layer = model.norm if variant == "original" else model.fusion.channel_mix[-1]
    with torch.no_grad():
        logits = model(input_tensor)[0]
        if INFO[args.dataset]["task"] == "multi-label, binary-class":
            probabilities = logits.sigmoid()
        else:
            probabilities = logits.softmax(dim=0)
        prediction = int(probabilities.argmax())
        if target_class is None:
            target_class = prediction
        probability = float(probabilities[target_class])

    with torch.enable_grad(), METHODS[args.method](model=model, target_layers=[target_layer]) as cam:
        cam.batch_size = 8
        heatmap = cam(
            input_tensor=input_tensor.detach().requires_grad_(True),
            targets=[ClassifierOutputTarget(target_class)],
            aug_smooth=args.aug_smooth,
            eigen_smooth=args.eigen_smooth,
        )[0]

    overlay = Image.fromarray(show_cam_on_image(rgb, heatmap, use_rgb=True, image_weight=0.55))
    title = (
        f"{VARIANT_LABELS[variant]} | Best epoch {epoch + 1}\n"
        f"Predicted {prediction} | P(class {target_class}) = {probability:.3f}"
    )
    return overlay, target_class, title


def save_comparison(path, input_image, title, results):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (image, text) in zip(axes, [(input_image, title), *results]):
        ax.imshow(image)
        ax.set_title(text)
        ax.axis("off")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    args = get_args()
    variants = VARIANT_LABELS if args.variant == "both" else (args.variant,)
    checkpoints = {}
    for variant in variants:
        checkpoint = args.checkpoint or (
            args.checkpoint_dir / args.dataset / variant
            / f"seed_{args.seed}" / f"{MODEL_NAME}_best.pth"
        )
        if checkpoint.is_file():
            checkpoints[variant] = checkpoint
        else:
            print(f"Missing best checkpoint for {variant}: {checkpoint}", file=sys.stderr)
    if not checkpoints:
        return 1

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab.")

    image, image_name, true_class = load_image(args)
    target_class = true_class if args.target_class is None else args.target_class
    _, transform = build_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=np.float32) / 255.0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.dataset}_{image_name}"
    input_path = args.output_dir / f"{stem}_input.png"
    image.save(input_path)
    print(f"Saved {input_path}")

    results = []
    for variant, checkpoint in checkpoints.items():
        print(f"Loading {checkpoint}")
        overlay, target, title = make_cam(args, variant, checkpoint, input_tensor, rgb, target_class)
        output = args.output_dir / f"{stem}_{variant}_seed{args.seed}_class{target}_{args.method}.png"
        overlay.save(output)
        print(title.replace("\n", " | "))
        print(f"Saved {output}")
        results.append((overlay, title))

    if args.variant == "both":
        if len(results) != 2:
            print("Comparison needs both best checkpoints.", file=sys.stderr)
            return 1
        title = f"{args.dataset} | {image_name}\n"
        title += f"True class {true_class} | " if true_class is not None else ""
        title += f"Target class {target_class}"
        output = args.output_dir / f"{stem}_comparison_seed{args.seed}_class{target_class}_{args.method}.png"
        save_comparison(output, image, title, results)
        print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
