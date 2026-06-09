"""
train_adv_trained.py — 对抗训练脚本。

使用 PGD/FGSM 对抗样本动态训练 ResNet-18，
训练完成后将鲁棒模型权重保存至 checkpoints/adv_trained_model.pth。
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from core.model import ResNet18
from core.data_loader import create_dataloaders
from defenses.adversarial_training import AdversarialTrainer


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


def train_adversarial(
    data_dir: str = './data',
    checkpoint_dir: str = './checkpoints',
    batch_size: int = 128,
    epochs: int = 50,
    lr: float = 0.1,
    epsilon: float = 0.03,
    attack_method: str = 'pgd',
    alpha: float = 0.01,
    steps: int = 7,
    mix_ratio: float = 0.5,
    device_str: str = 'auto',
):
    """对抗训练完整流程。

    参数:
        data_dir: CIFAR-10 数据集目录。
        checkpoint_dir: 模型保存目录。
        batch_size: 批量大小。
        epochs: 训练轮次数。
        lr: 初始学习率。
        epsilon: 对抗扰动幅度。
        attack_method: 攻击方法 ('fgsm' | 'pgd')。
        alpha: PGD 每步幅度。
        steps: PGD 迭代步数。
        mix_ratio: 对抗样本比例。
        device_str: 计算设备。

    返回:
        训练好的鲁棒模型。
    """
    if device_str == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_str)
    print(f'[设备] 使用: {device}')

    # 数据加载
    print('[数据] 加载 CIFAR-10 数据集...')
    loaders = create_dataloaders(
        data_dir=data_dir, batch_size=batch_size, num_workers=2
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

    # 对抗训练器
    adv_trainer = AdversarialTrainer(
        model=model, device=device, epsilon=epsilon,
        attack_method=attack_method, alpha=alpha,
        steps=steps, mix_ratio=mix_ratio,
    )

    print(f'[模型] ResNet-18, 参数量: '
          f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')
    print(f'[对抗训练] 方法: {attack_method.upper()}, ε={epsilon}, '
          f'α={alpha}, 步数={steps}, 对抗比例={mix_ratio}')

    # 训练循环
    best_val_acc = 0.0
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss_val = adv_trainer.train_step(images, labels, optimizer)

            running_loss += loss_val
            with torch.no_grad():
                # 在干净数据上计算训练准确率（用于日志）
                outputs = model(images)
                _, pred = outputs.max(1)
                total += labels.size(0)
                correct += pred.eq(labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / total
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
            save_path = os.path.join(checkpoint_dir, 'adv_trained_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': best_val_acc,
                'adv_training_config': adv_trainer.state_dict(),
            }, save_path)
            print(f'  [保存] 最佳对抗训练模型已保存至 {save_path} '
                  f'(验证准确率: {best_val_acc:.2f}%)')

    # 最终测试
    print('\n[测试] 在干净测试集上评估鲁棒模型...')
    checkpoint = torch.load(
        os.path.join(checkpoint_dir, 'adv_trained_model.pth'),
        map_location=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, criterion, device)
    print(f'[干净测试集] 准确率: {test_metrics["accuracy"]:.2f}%')
    print('[完成] 对抗训练模型已就绪！')

    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='对抗训练 CIFAR-10 ResNet-18 模型'
    )
    parser.add_argument('--data-dir', default='./data')
    parser.add_argument('--checkpoint-dir', default='./checkpoints')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--epsilon', type=float, default=0.03)
    parser.add_argument('--attack-method', default='pgd',
                        choices=['fgsm', 'pgd'])
    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--steps', type=int, default=7)
    parser.add_argument('--mix-ratio', type=float, default=0.5)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    train_adversarial(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        epsilon=args.epsilon,
        attack_method=args.attack_method,
        alpha=args.alpha,
        steps=args.steps,
        mix_ratio=args.mix_ratio,
        device_str=args.device,
    )
