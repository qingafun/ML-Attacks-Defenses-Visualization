"""
train_poisoned.py — 训练被标签翻转投毒污染的模型。

在投毒后的 CIFAR-10 数据集上训练 ResNet-18，
训练完成后将权重保存至 checkpoints/poisoned_model.pth。
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision

from core.model import ResNet18
from core.data_loader import (
    get_train_transform, get_test_transform, CIFAR10_CLASSES,
)
from attacks.poisoning import (
    random_label_flip, targeted_label_flip, evaluate_poison_impact,
)


def create_poisoned_loader(
    data_dir: str,
    poison_type: str,
    poison_ratio: float,
    source_class: int,
    target_class: int,
    batch_size: int = 128,
    num_workers: int = 2,
    val_ratio: float = 0.1,
) -> dict:
    """创建标签投毒的 DataLoader。

    参数:
        data_dir: 数据集目录。
        poison_type: 'random' 或 'targeted'。
        poison_ratio: 投毒比例。
        source_class: 源类别（仅 targeted）。
        target_class: 目标类别（仅 targeted）。
        batch_size: 批量大小。
        num_workers: 数据加载子进程数。
        val_ratio: 验证集比例。

    返回:
        字典，键为 'train' | 'val' | 'test'。
    """
    # 加载原始训练集（uint8 格式用于投毒）
    train_set_raw = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=None
    )

    # 执行投毒
    if poison_type == 'random':
        train_set_raw = random_label_flip(train_set_raw, poison_ratio=poison_ratio)
    elif poison_type == 'targeted':
        train_set_raw = targeted_label_flip(
            train_set_raw, source_class=source_class,
            target_class=target_class, flip_ratio=poison_ratio,
        )
    else:
        raise ValueError(f"不支持的投毒类型: '{poison_type}'")

    # 应用训练变换
    train_set_raw.transform = get_train_transform(augment=True)

    # 划分训练/验证集
    val_size = int(len(train_set_raw) * val_ratio)
    train_size = len(train_set_raw) - val_size
    generator = torch.Generator().manual_seed(42)
    train_sub, val_sub = random_split(
        train_set_raw, [train_size, val_size], generator=generator
    )
    val_sub.dataset.transform = get_test_transform()

    # 测试集（干净）
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True,
        transform=get_test_transform(),
    )

    loader_kwargs = dict(
        batch_size=batch_size, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return {
        'train': DataLoader(train_sub, shuffle=True, **loader_kwargs),
        'val': DataLoader(val_sub, shuffle=False, **loader_kwargs),
        'test': DataLoader(test_set, shuffle=False, **loader_kwargs),
    }


def train_one_epoch(model, loader, criterion, optimizer, device):
    """单轮训练，返回 (平均损失, 准确率)。"""
    model.train()
    running_loss = 0.0
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, pred = outputs.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()
    return running_loss / len(loader), 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """评估模型。"""
    model.eval()
    running_loss = 0.0
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item()
        _, pred = outputs.max(1)
        total += labels.size(0)
        correct += pred.eq(labels).sum().item()
    return {'loss': running_loss / len(loader), 'accuracy': 100.0 * correct / total}


def train_poisoned(
    data_dir: str = './data',
    checkpoint_dir: str = './checkpoints',
    poison_type: str = 'targeted',
    poison_ratio: float = 0.1,
    source_class: int = 3,
    target_class: int = 5,
    batch_size: int = 128,
    epochs: int = 50,
    lr: float = 0.1,
    device_str: str = 'auto',
):
    """完整的标签投毒模型训练流程。

    参数:
        data_dir: CIFAR-10 数据集目录。
        checkpoint_dir: 模型保存目录。
        poison_type: 投毒类型 ('random' | 'targeted')。
        poison_ratio: 投毒比例。
        source_class: 源类别（仅 targeted 模式）。
        target_class: 目标类别（仅 targeted 模式）。
        batch_size: 批量大小。
        epochs: 训练轮次数。
        lr: 初始学习率。
        device_str: 计算设备。

    返回:
        训练好的投毒模型。
    """
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)
    print(f'使用设备: {device}')

    # 数据加载
    print(f'加载并投毒 CIFAR-10 数据集 (类型: {poison_type})...')
    loaders = create_poisoned_loader(
        data_dir=data_dir, poison_type=poison_type,
        poison_ratio=poison_ratio,
        source_class=source_class, target_class=target_class,
        batch_size=batch_size,
    )
    train_loader = loaders['train']
    val_loader = loaders['val']
    test_loader = loaders['test']

    # 模型
    model = ResNet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f'模型: ResNet-18, 参数量: '
          f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

    # 训练
    best_val_acc = 0.0
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f'[轮次 {epoch:2d}/{epochs}] '
            f'训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}% | '
            f'验证损失: {val_metrics["loss"]:.4f} | '
            f'验证准确率: {val_metrics["accuracy"]:.2f}%'
        )

        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            save_path = os.path.join(checkpoint_dir, 'poisoned_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': best_val_acc,
                'poison_type': poison_type,
                'poison_ratio': poison_ratio,
                'source_class': source_class,
                'target_class': target_class,
            }, save_path)
            print(f'最佳投毒模型已保存至 {save_path} '
                  f'(验证准确率: {best_val_acc:.2f}%)')

    # 最终测试
    print('\n[测试] 评估投毒模型...')
    checkpoint = torch.load(
        os.path.join(checkpoint_dir, 'poisoned_model.pth'),
        map_location=device, weights_only=False,
    )
    model.load_state_dict(checkpoint['model_state_dict'])

    src = source_class if poison_type == 'targeted' else None
    tgt = target_class if poison_type == 'targeted' else None
    metrics = evaluate_poison_impact(model, test_loader, src, tgt, device)

    print(f'[干净测试集] 整体准确率: {metrics["cda"]:.2f}%')
    if poison_type == 'targeted':
        print(f'[投毒效果] 源类别 {source_class} 被翻转为目标类别 {target_class} '
              f'的比例: {metrics.get("source_flip_rate", 0):.1f}%')

    print('[完成] 投毒模型训练完毕！')
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='训练标签翻转投毒模型'
    )
    parser.add_argument('--data-dir', default='./data')
    parser.add_argument('--checkpoint-dir', default='./checkpoints')
    parser.add_argument('--poison-type', default='targeted',
                        choices=['random', 'targeted'])
    parser.add_argument('--poison-ratio', type=float, default=0.1)
    parser.add_argument('--source-class', type=int, default=3,
                        help='源类别索引 (默认: 3=猫)')
    parser.add_argument('--target-class', type=int, default=5,
                        help='目标类别索引 (默认: 5=狗)')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    train_poisoned(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        poison_type=args.poison_type,
        poison_ratio=args.poison_ratio,
        source_class=args.source_class,
        target_class=args.target_class,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device_str=args.device,
    )
