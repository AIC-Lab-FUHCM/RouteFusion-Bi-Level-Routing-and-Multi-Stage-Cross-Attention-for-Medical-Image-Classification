import os

import medmnist
from medmnist import INFO
from torchvision import transforms


DATA_ROOT = './data'
IMAGE_SIZE = 224
MEDMNIST_DATASETS = tuple(name for name in INFO if name.endswith('mnist'))


def build_dataset(args):
    dataset_name = args.dataset
    if dataset_name not in MEDMNIST_DATASETS:
        raise ValueError(f"Unsupported MedMNIST dataset: {dataset_name}")

    info = INFO[dataset_name]
    dataset_class = getattr(medmnist, info['python_class'])
    nb_classes = len(info['label'])
    print("Number of channels: ", info['n_channels'])
    print("Number of classes: ", nb_classes)

    os.makedirs(DATA_ROOT, exist_ok=True)
    train_transform, test_transform = build_transform()
    options = {
        'download': True,
        'as_rgb': True,
        'root': DATA_ROOT,
        'size': IMAGE_SIZE,
        'mmap_mode': 'r',
    }
    train_dataset = dataset_class(split='train', transform=train_transform, **options)
    val_dataset = dataset_class(split='val', transform=test_transform, **options)
    test_dataset = dataset_class(split='test', transform=test_transform, **options)
    return train_dataset, val_dataset, test_dataset, nb_classes


def build_transform():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE),
        transforms.AugMix(alpha=0.4),
        transforms.RandomHorizontalFlip(p=0.4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return train_transform, test_transform
