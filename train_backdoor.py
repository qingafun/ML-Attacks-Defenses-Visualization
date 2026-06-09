"""
train_backdoor.py — 训练被 BadNets 后门攻击污染的模型。

在投毒后的 CIFAR-10 数据集上训练 ResNet-18，
训练完成后将权重保存至 checkpoints/backdoor_model.pth。
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import numpy as np

from core.model import ResNet18
from core.data_loader import (
    get_train_transform, get_test_transform, CIFAR10_MEAN, CIFAR10_STD,
)
from attacks.backdoor import (
    poison_dataset_with_trigger, apply_trigger_to_image,
    create_trigger_mask, DynamicTriggerDataset,
)


def create_poisoned_dataloaders(
    data_dir: str,
    poison_ratio: float,
    target_class: int,
    batch_size: int = 128,
    num_workers: int = 2,
    val_ratio: float = 0.1,
) -> dict:
    """创建包含投毒数据的 DataLoader。

    参数:
        data_dir: 数据集目录。
        poison_ratio: 投毒比例。
        target_class: 后门目标类别。
        batch_size: 批量大小。
        num_workers: 数据加载子进程数。
        val_ratio: 验证集比例。

    返回:
        字典，键为 'train' | 'val' | 'test' | 'test_clean' | 'test_trigger'。
    """
    # 加载原始训练集
    train_set_raw = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=None
    )

    # 步骤 1: 只翻转标签，不修改图像
    total = len(train_set_raw)
    num_poison = int(total * poison_ratio)
    rng = np.random.RandomState(42)
    poison_indices = set(
        rng.choice(total, size=num_poison, replace=False).tolist()
    )
    for idx in poison_indices:
        train_set_raw.targets[idx] = target_class
    print(
        f'[后门投毒] 共投毒 {num_poison} / {total} 个样本标签 '
        f'({poison_ratio * 100:.1f}%), 目标类别: {target_class}'
    )

    # 步骤 2: 应用训练变换（ToTensor + 数据增强）
    train_set_raw.transform = get_train_transform(augment=True)

    # 步骤 3: 划分训练/验证集
    val_size = int(len(train_set_raw) * val_ratio)
    train_size = len(train_set_raw) - val_size
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(
        train_set_raw, [train_size, val_size], generator=generator
    )

    # 步骤 4: 仅对训练集包装动态触发器（验证集不使用触发器）
    train_subset = DynamicTriggerDataset(
        train_subset, poison_indices, target_class,
        trigger_size=4, image_size=32,
    )

    # 验证集使用测试变换
    val_raw = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=get_test_transform()
    )
    val_subset_indices = val_subset.indices
    val_subset = torch.utils.data.Subset(val_raw, val_subset_indices)

    # 测试集（干净）
    test_set_clean = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True,
        transform=get_test_transform(),
    )

    loader_kwargs = dict(
        batch_size=batch_size, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # 评估时使用默认右下角 solid 触发器（模型已训练为对位置/形状不变）
    eval_trigger_mask = create_trigger_mask(
        image_size=32, trigger_size=4,
        position='bottom_right', pattern='solid',
    )

    return {
        'train': DataLoader(train_subset, shuffle=True, **loader_kwargs),
        'val': DataLoader(val_subset, shuffle=False, **loader_kwargs),
        'test_clean': DataLoader(test_set_clean, shuffle=False, **loader_kwargs),
        'trigger_mask': eval_trigger_mask,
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
    """评估模型，返回 {'loss': ..., 'accuracy': ...}。"""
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


@torch.no_grad()
def evaluate_backdoor_attack_rate(model, loader, trigger_mask, target_class, device):
    """评估后门攻击成功率：对测试集图像施加触发器后，统计被分类为目标类别的比例。

    参数:
        model: 模型。
        loader: 干净测试集 DataLoader。
        trigger_mask: 触发器掩码。
        target_class: 目标类别。
        device: 计算设备。

    返回:
        后门攻击成功率（百分数）。
    """
    model.eval()
    total = 0
    success = 0
    for images, _ in loader:
        images = images.to(device)
        # 对每张图像施加触发器
        triggered = apply_trigger_to_image(images, trigger_mask)
        outputs = model(triggered)
        _, pred = outputs.max(1)
        success += pred.eq(target_class).sum().item()
        total += images.size(0)
    return 100.0 * success / total


def train_backdoor(
    data_dir: str = './data',
    checkpoint_dir: str = './checkpoints',
    poison_ratio: float = 0.1,
    target_class: int = 0,
    batch_size: int = 128,
    epochs: int = 50,
    lr: float = 0.1,
    device_str: str = 'auto',
):
    """完整的后门模型训练流程。

    参数:
        data_dir: CIFAR-10 数据集目录。
        checkpoint_dir: 模型保存目录。
        poison_ratio: 投毒比例（默认 10%）。
        target_class: 后门攻击目标类别（默认 0 = '飞机'）。
        batch_size: 批量大小。
        epochs: 训练轮次数。
        lr: 初始学习率。
        device_str: 计算设备。

    返回:
        训练好的模型。
    """
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)
    print(f'[设备] 使用: {device}')

    # 数据加载
    print('[数据] 加载并投毒 CIFAR-10 数据集...')
    loaders = create_poisoned_dataloaders(
        data_dir=data_dir, poison_ratio=poison_ratio,
        target_class=target_class, batch_size=batch_size,
    )
    train_loader = loaders['train']
    val_loader = loaders['val']
    test_clean_loader = loaders['test_clean']
    trigger_mask = loaders['trigger_mask']

    # 模型、损失、优化器
    model = ResNet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f'[模型] ResNet-18, 参数量: '
          f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    print(f'[攻击] 投毒比例: {poison_ratio * 100:.1f}%, '
          f'目标类别: {target_class}')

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
            save_path = os.path.join(checkpoint_dir, 'backdoor_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': best_val_acc,
                'poison_ratio': poison_ratio,
                'target_class': target_class,
            }, save_path)
            print(f'  [保存] 最佳后门模型已保存至 {save_path} '
                  f'(验证准确率: {best_val_acc:.2f}%)')

    # 最终测试
    print('\n[测试] 评估后门模型...')
    checkpoint = torch.load(
        os.path.join(checkpoint_dir, 'backdoor_model.pth'),
        map_location=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])

    clean_metrics = evaluate(model, test_clean_loader, criterion, device)
    print(f'[干净测试集] 准确率: {clean_metrics["accuracy"]:.2f}%')

    asr = evaluate_backdoor_attack_rate(
        model, test_clean_loader, trigger_mask, target_class, device
    )
    print(f'[后门攻击成功率] {asr:.2f}% '
          f'(施加触发器后被分类为目标类别 {target_class} 的比例)')

    print('[完成] 后门模型训练完毕！')
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='训练 BadNets 后门攻击模型'
    )
    parser.add_argument('--data-dir', default='./data',
                        help='CIFAR-10 数据集目录')
    parser.add_argument('--checkpoint-dir', default='./checkpoints',
                        help='模型保存目录')
    parser.add_argument('--poison-ratio', type=float, default=0.1,
                        help='投毒比例 (默认: 0.1)')
    parser.add_argument('--target-class', type=int, default=0,
                        help='目标类别索引 (默认: 0=飞机)')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    train_backdoor(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        poison_ratio=args.poison_ratio,
        target_class=args.target_class,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device_str=args.device,
    )
