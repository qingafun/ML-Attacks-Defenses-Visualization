"""
train_baseline.py — 在 CIFAR-10 上训练基准 ResNet-18 模型。

训练完成后将权重保存至 checkpoints/baseline_model.pth。
目标准确率: > 75%（测试集）。
"""

import os
import argparse
from typing import Dict
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from core.model import ResNet18
from core.data_loader import create_dataloaders


# ==============================================================================
# 单轮训练
# ==============================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    """执行一个训练轮次，返回平均损失。

    参数:
        model: 待训练的模型。
        loader: 训练数据加载器。
        criterion: 损失函数。
        optimizer: 优化器。
        device: 计算设备（cuda / cpu）。
        epoch: 当前轮次编号（从 1 开始，仅用于日志）。
        total_epochs: 总训练轮次数。

    返回:
        本轮平均训练损失。
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


# ==============================================================================
# 验证 / 测试评估
# ==============================================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """在给定数据加载器上评估模型性能。

    参数:
        model: 待评估的模型。
        loader: 数据加载器。
        criterion: 损失函数。
        device: 计算设备。

    返回:
        包含 'loss' 和 'accuracy' 的字典。
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return {'loss': avg_loss, 'accuracy': accuracy}


# ==============================================================================
# 完整训练流程
# ==============================================================================

def train(
    data_dir: str = './data',
    checkpoint_dir: str = './checkpoints',
    batch_size: int = 128,
    epochs: int = 50,
    lr: float = 0.1,
    weight_decay: float = 5e-4,
    device_str: str = 'auto',
) -> nn.Module:
    """完整的基准模型训练流程。

    参数:
        data_dir: CIFAR-10 数据集存放目录。
        checkpoint_dir: 模型权重保存目录。
        batch_size: 训练批量大小。
        epochs: 总训练轮次数。
        lr: 初始学习率。
        weight_decay: 权重衰减（L2 正则化）系数。
        device_str: 计算设备，'auto' 表示自动选择 GPU/CPU。

    返回:
        训练好的模型。
    """
    # --- 设备选择 ---
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)
    print(f'[设备] 使用: {device}')

    # --- 数据加载 ---
    print('[数据] 加载 CIFAR-10 数据集...')
    loaders = create_dataloaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=2
    )
    train_loader = loaders['train']
    val_loader = loaders['val']
    test_loader = loaders['test']
    print(f'[数据] 训练集: {len(train_loader.dataset)} 张, '
          f'验证集: {len(val_loader.dataset)} 张, '
          f'测试集: {len(test_loader.dataset)} 张')

    # --- 模型、损失函数、优化器与调度器 ---
    model = ResNet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=lr,
        momentum=0.9, weight_decay=weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    print(f'[模型] ResNet-18, 参数量: '
          f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

    # --- 训练循环 ---
    best_val_acc = 0.0
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, epochs
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        # 打印进度
        print(
            f'[轮次 {epoch:2d}/{epochs}] '
            f'训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}% | '
            f'验证损失: {val_metrics["loss"]:.4f} | '
            f'验证准确率: {val_metrics["accuracy"]:.2f}%'
        )

        # 保存最佳模型
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            save_path = os.path.join(checkpoint_dir, 'baseline_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': best_val_acc,
            }, save_path)
            print(f'  [保存] 最佳模型已保存至 {save_path} '
                  f'(验证准确率: {best_val_acc:.2f}%)')

    # --- 最终测试 ---
    print('\n[测试] 在测试集上评估最佳模型...')
    checkpoint = torch.load(
        os.path.join(checkpoint_dir, 'baseline_model.pth'),
        map_location=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, criterion, device)
    print(
        f'[测试结果] 损失: {test_metrics["loss"]:.4f} | '
        f'准确率: {test_metrics["accuracy"]:.2f}%'
    )

    if test_metrics['accuracy'] < 75.0:
        print(
            '[警告] 测试准确率未达到 75% 目标，'
            '建议增加训练轮次或调整超参数。'
        )
    else:
        print('[完成] 基准模型训练成功！')

    return model


# ==============================================================================
# CLI 入口
# ==============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='训练 CIFAR-10 基准 ResNet-18 模型'
    )
    parser.add_argument('--data-dir', default='./data',
                        help='CIFAR-10 数据集目录 (默认: ./data)')
    parser.add_argument('--checkpoint-dir', default='./checkpoints',
                        help='模型保存目录 (默认: ./checkpoints)')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='批量大小 (默认: 128)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮次数 (默认: 50)')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='初始学习率 (默认: 0.1)')
    parser.add_argument('--weight-decay', type=float, default=5e-4,
                        help='权重衰减系数 (默认: 5e-4)')
    parser.add_argument('--device', default='auto',
                        help='计算设备 (默认: auto)')
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device_str=args.device,
    )
