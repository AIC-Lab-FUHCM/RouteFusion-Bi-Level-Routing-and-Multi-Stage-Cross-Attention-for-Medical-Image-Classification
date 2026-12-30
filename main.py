import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import NamedTuple
from uuid import uuid4

import numpy as np
import torch
from medmnist import INFO, Evaluator
from medmnist.evaluator import getACC, getAUC
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import DATA_ROOT, IMAGE_SIZE, MEDMNIST_DATASETS, build_dataset
from MedViT import MedViT_tiny, MedViT_small, MedViT_base, MedViT_large


DEFAULT_SEED = 42
DEFAULT_VARIANT = 'bra_cross'
MODELS = {
    'MedViT_tiny': MedViT_tiny,
    'MedViT_small': MedViT_small,
    'MedViT_base': MedViT_base,
    'MedViT_large': MedViT_large,
}


class Variant(NamedTuple):
    label: str
    bra: bool = False
    multistage: bool = False


VARIANTS = {
    'original': Variant('Original (E-MHSA)'),
    'bra_cross': Variant('BRA + Multi-Stage Cross-Attention + Conv1x1 + ReLU', bra=True, multistage=True),
}


def parse_args():
    parser = argparse.ArgumentParser(description='Train MedViT on 2D MedMNIST.')
    parser.add_argument('--model_name', choices=MODELS, default='MedViT_large')
    parser.add_argument('--dataset', choices=MEDMNIST_DATASETS, default='retinamnist')
    parser.add_argument('--batch_size', type=int, help='Default 24, or the saved batch size on resume.')
    parser.add_argument('--epochs', type=int, help='Total epochs. Default 100, or the saved total on resume.')
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help='Training seed (default: %(default)s).')
    parser.add_argument(
        '--checkpoint_dir', type=Path, default=Path('/content/drive/MyDrive/Medvit_proposed/checkpoints'),
        help='Root directory for checkpoints and the JSON log under <dataset>/<variant>/seed_<seed>/.',
    )
    parser.add_argument(
        '--resume', action=argparse.BooleanOptionalAction, default=True,
        help='Resume from the last checkpoint if available. Use --no-resume to start from epoch 1.',
    )
    architecture = parser.add_mutually_exclusive_group()
    parser.set_defaults(variant=DEFAULT_VARIANT)
    for name, variant in VARIANTS.items():
        if name != DEFAULT_VARIANT:
            architecture.add_argument(f'--{name}', dest='variant', action='store_const', const=name, help=variant.label)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be between 0 and 4294967295.')
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_rng_state(generator):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        'python_rng_state': random.getstate(),
        'numpy_rng_state': (name, keys.tolist(), pos, has_gauss, cached),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state_all': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'train_loader_rng_state': generator.get_state(),
    }


def restore_rng_state(state):
    random.setstate(state['python_rng_state'])
    np.random.set_state(state['numpy_rng_state'])
    torch.set_rng_state(state['torch_rng_state'])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng_state_all'][:torch.cuda.device_count()])


def build_model(model_name, variant, num_classes):
    return MODELS[model_name](
        num_classes=num_classes,
        use_bra=variant.bra,
        use_multistage=variant.multistage,
    )


def checkpoint_paths(args):
    folder = args.checkpoint_dir / args.dataset / args.variant / f'seed_{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    best_path = folder / f'{args.model_name}_best.pth'
    last_path = folder / f'{args.model_name}_last.pth'
    return best_path, last_path, folder / f'{args.model_name}_log.json'


def metric(value):
    return float(value) if np.isfinite(value) else None


def save_log(path, config, history, results):
    log = {'config': config, 'history': history, 'results': results}
    path.write_text(json.dumps(log, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _save_checkpoint(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace the previous checkpoint only after the new file is written.
    with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(data, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_resume_checkpoint(last_path, best_path):
    state = torch.load(last_path, map_location='cpu', weights_only=True)
    if state['best_epoch'] >= 0:
        best = torch.load(best_path, map_location='cpu', weights_only=True) if best_path.is_file() else {}
        if best.get('run_id') != state['run_id'] or best.get('epoch') != state['best_epoch']:
            # A Colab interruption can happen between saving last and best.
            if state['best_epoch'] != state['epoch']:
                raise RuntimeError(f'Missing or mismatched best checkpoint: {best_path}')
            torch.save(state, best_path)
            best = state
        state['best_val_acc'] = metric(best['val_acc'])
    return state


def build_loaders(train, val, test, batch_size, checkpoint, seed):
    generator = torch.Generator()
    if checkpoint:
        generator.set_state(checkpoint['train_loader_rng_state'])
    else:
        # Keep shuffle and CPU augmentations independent of model initialization.
        generator.manual_seed(seed)
        torch.random.default_generator.manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val, batch_size=2 * batch_size)
    test_loader = DataLoader(test, batch_size=2 * batch_size)
    return train_loader, val_loader, test_loader


def build_optimizer(net, lr, remaining_steps, checkpoint):
    optimizer = optim.AdamW(net.parameters(), lr=lr, betas=[0.9, 0.999], weight_decay=0.05)
    # The scheduler advances once per training batch.
    steps_done = checkpoint['lr_scheduler']['last_epoch'] if checkpoint else 0
    total_steps = steps_done + remaining_steps
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=5e-6)
    if checkpoint:
        scheduler.load_state_dict(checkpoint['lr_scheduler'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if remaining_steps and total_steps != scheduler.T_max:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps, eta_min=scheduler.eta_min, last_epoch=steps_done - 1,
            )
    return optimizer, scheduler


def batch_loss(outputs, labels, criterion):
    labels = labels.to(outputs.device)
    targets = labels.float() if isinstance(criterion, nn.BCEWithLogitsLoss) else labels.reshape(-1).long()
    return criterion(outputs, targets)


def probabilities(outputs, task):
    return outputs.sigmoid() if task == 'multi-label, binary-class' else outputs.softmax(dim=-1)


def train_one_epoch(net, loader, optimizer, scheduler, criterion, device, epoch, epochs, task):
    net.train()
    running_loss = 0.0
    all_labels, scores = [], []
    train_bar = tqdm(loader, file=sys.stdout)
    for images, labels in train_bar:
        optimizer.zero_grad()
        outputs = net(images.to(device))
        loss = batch_loss(outputs, labels, criterion)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running_loss += loss.item()
        # Train batches are shuffled. Keep predictions paired with their own labels.
        all_labels.append(labels.cpu())
        scores.append(probabilities(outputs.detach(), task).cpu())
        train_bar.desc = f'train epoch[{epoch + 1}/{epochs}] loss:{loss:.3f}'
    y_true = torch.cat(all_labels).numpy()
    y_score = torch.cat(scores).numpy()
    return running_loss / len(loader), getAUC(y_true, y_score, task), getACC(y_true, y_score, task)


@torch.no_grad()
def evaluate_mnist(net, loader, device, data_flag, split, criterion=None):
    net.eval()
    task = INFO[data_flag]['task']
    total_loss = 0.0
    scores = []
    for images, labels in loader:
        outputs = net(images.to(device))
        if criterion is not None:
            total_loss += batch_loss(outputs, labels, criterion).item() * len(images)
        scores.append(probabilities(outputs, task).cpu())
    y_score = torch.cat(scores).numpy()
    evaluator = Evaluator(data_flag, split, size=IMAGE_SIZE, root=DATA_ROOT)
    auc, acc = evaluator.evaluate(y_score)
    if criterion is None:
        return auc, acc
    return total_loss / len(y_score), auc, acc


def test_best(net, loader, device, dataset, best_path, run_id, best_epoch):
    if best_epoch < 0:
        raise RuntimeError('Training finished without a valid validation AUC.')
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    if best['run_id'] != run_id or best['epoch'] != best_epoch:
        raise RuntimeError(f'Checkpoint does not match the best epoch of this run: {best_path}')
    net.load_state_dict(best['model'])
    del best
    auc, acc = evaluate_mnist(net, loader, device, dataset, split='test')
    print(f'[best epoch {best_epoch + 1}] test_auc: {auc:.4f}  test_acc: {acc:.4f}')
    return metric(auc), metric(acc)


def main(args):
    variant = VARIANTS[args.variant]
    best_path, last_path, log_path = checkpoint_paths(args)
    resume = args.resume and last_path.is_file()
    checkpoint = load_resume_checkpoint(last_path, best_path) if resume else {}
    seed = checkpoint['seed'] if resume else args.seed
    seed_everything(seed)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using {device} device.')
    if device.type == 'cuda':
        print(f'GPU {torch.cuda.get_device_name(device)}')
    print(f'Seed {seed}, deterministic algorithms enabled')
    print('Checkpoints:', best_path.parent)
    print('Training log:', log_path)

    batch_size = args.batch_size if args.batch_size is not None else checkpoint.get('batch_size', 24)
    epochs = args.epochs if args.epochs is not None else checkpoint.get('epochs', 100)
    start_epoch = checkpoint.get('epoch', -1) + 1
    if batch_size < 1 or epochs < max(1, start_epoch):
        raise ValueError('Batch size and epochs must be positive. Epochs must cover all completed epochs.')
    print('Model:', args.model_name)
    print('Architecture:', variant.label)
    print(f'Dataset: {args.dataset} | Batch size: {batch_size} | Epochs: {epochs}')

    train, val, test, num_classes = build_dataset(args)
    net = build_model(args.model_name, variant, num_classes)
    if device.type == 'cuda':
        net = net.cuda(device)
    train_loader, val_loader, test_loader = build_loaders(train, val, test, batch_size, checkpoint, seed)
    task = INFO[args.dataset]['task']
    criterion = nn.BCEWithLogitsLoss() if task == 'multi-label, binary-class' else nn.CrossEntropyLoss()
    remaining_steps = (epochs - start_epoch) * len(train_loader)
    optimizer, scheduler = build_optimizer(net, args.lr, remaining_steps, checkpoint)

    run_id = checkpoint['run_id'] if resume else uuid4().hex
    best_epoch = checkpoint.get('best_epoch', -1)
    best_auc = checkpoint.get('best_val_auc', float('-inf'))
    # Keep history with the weights so resume can rebuild a missing or interrupted JSON write.
    history = checkpoint.get('history', [])
    group = optimizer.param_groups[0]
    config = {
        'run_id': run_id, 'model': args.model_name, 'dataset': args.dataset, 'variant': args.variant,
        'seed': seed, 'batch_size': batch_size, 'epochs': epochs, 'image_size': IMAGE_SIZE,
        'optimizer': type(optimizer).__name__, 'lr': scheduler.base_lrs[0],
        'weight_decay': group['weight_decay'], 'betas': group['betas'],
        'scheduler': type(scheduler).__name__, 'eta_min': scheduler.eta_min,
        'T_max': scheduler.T_max, 'scheduler_step': 'batch', 'loss': type(criterion).__name__,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'checkpoint_dir': str(args.checkpoint_dir), 'resume': args.resume, 'resumed_from_epoch': start_epoch,
    }
    results = {
        'best_epoch': best_epoch + 1 if best_epoch >= 0 else None,
        'best_val_auc': metric(best_auc), 'best_val_acc': checkpoint.get('best_val_acc'),
        'test_auc': None, 'test_acc': None,
    }
    if resume:
        net.load_state_dict(checkpoint['model'])
        restore_rng_state(checkpoint)
        print(f'Resuming from {last_path} after epoch {start_epoch}.')
    else:
        print('Starting training from epoch 1.')
    del checkpoint

    for epoch in range(start_epoch, epochs):
        started = perf_counter()
        train_loss, train_auc, train_acc = train_one_epoch(
            net, train_loader, optimizer, scheduler, criterion, device, epoch, epochs, task
        )
        train_seconds = perf_counter() - started
        val_loss, auc, acc = evaluate_mnist(net, val_loader, device, args.dataset, split='val', criterion=criterion)
        print(f'[epoch {epoch + 1}] train_loss: {train_loss:.3f}  train_auc: {train_auc:.3f}  '
              f'train_acc: {train_acc:.3f}  val_loss: {val_loss:.3f}  val_auc: {auc:.3f}  val_acc: {acc:.3f}')
        history.append({
            'epoch': epoch + 1,
            'train_loss': metric(train_loss), 'train_auc': metric(train_auc), 'train_acc': metric(train_acc),
            'val_loss': metric(val_loss), 'val_auc': metric(auc), 'val_acc': metric(acc),
            'lr': metric(group['lr']), 'batch_size': batch_size, 'train_seconds': train_seconds,
        })
        is_best = np.isfinite(auc) and auc > best_auc
        if is_best:
            best_epoch, best_auc = epoch, float(auc)
            results.update(best_epoch=epoch + 1, best_val_auc=best_auc, best_val_acc=metric(acc))
        state = {
            'run_id': run_id, 'epoch': epoch, 'epochs': epochs, 'batch_size': batch_size, 'seed': seed,
            'history': history,
            'val_auc': float(auc), 'val_acc': float(acc), 'best_epoch': best_epoch, 'best_val_auc': best_auc,
            'model': net.state_dict(), 'optimizer': optimizer.state_dict(), 'lr_scheduler': scheduler.state_dict(),
            **get_rng_state(train_loader.generator),
        }
        if (epoch + 1) % 10 == 0:
            _save_checkpoint(state, last_path)
        if is_best:
            print('Saving best validation checkpoint...')
            _save_checkpoint(state, best_path)
        save_log(log_path, config, history, results)

    results['test_auc'], results['test_acc'] = test_best(
        net, test_loader, device, args.dataset, best_path, run_id, best_epoch
    )
    save_log(log_path, config, history, results)


if __name__ == '__main__':
    main(parse_args())
