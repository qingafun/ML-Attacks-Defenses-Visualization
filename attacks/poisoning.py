"""
attacks/poisoning.py — 数据投毒攻击（标签翻转）。

实现两类经典的训练数据投毒攻击：

1. 随机标签翻转 (Random Label Flipping):
   随机选择一定比例的训练样本，将其标签翻转为随机错误类别，
   目的是全面降低模型分类准确率（无差别攻击 / 可用性攻击）。

2. 目标标签翻转 (Targeted Label Flipping):
   将特定源类别的样本标签翻转为目标类别，
   目的是使模型将源类别的样本系统性误分类为目标类别（定向攻击）。

参考文献:
- Biggio et al. "Poisoning Attacks against Support Vector Machines" (ICML 2012)
- Xiao et al. "Is Feature Selection Secure against Training Data Poisoning?" (ICML 2015)
- Munoz-Gonzalez et al. "Towards Poisoning of Deep Learning Algorithms" (AISec 2017)
"""

from typing import Tuple, Optional, Dict, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision


# ==============================================================================
# 随机标签翻转（无差别攻击）
# ==============================================================================

def random_label_flip(
    dataset: torchvision.datasets.CIFAR10,
    poison_ratio: float,
    num_classes: int = 10,
    seed: int = 42,
) -> torchvision.datasets.CIFAR10:
    """随机标签翻转投毒 — 无差别降低模型准确率。

    随机选择 poison_ratio 比例的训练样本，将其标签替换为随机
    但不同于原始标签的错误类别。

    参数:
        dataset: 原始 CIFAR-10 训练数据集。
        poison_ratio: 投毒比例（0.0 ~ 1.0）。
        num_classes: 类别总数（CIFAR-10 为 10）。
        seed: 随机种子，保证可复现。

    返回:
        修改后的数据集（原地修改 + 返回引用）。
    """
    rng = np.random.RandomState(seed)
    total = len(dataset)
    num_poison = int(total * poison_ratio)

    poison_indices = rng.choice(total, size=num_poison, replace=False)

    flip_count = 0
    for idx in poison_indices:
        original_label = dataset.targets[idx]
        possible_labels = [l for l in range(num_classes) if l != original_label]
        new_label = int(rng.choice(possible_labels))
        dataset.targets[idx] = new_label
        flip_count += 1

    print(
        f'[随机标签投毒] 共翻转 {flip_count} / {total} 个样本的标签 '
        f'({poison_ratio * 100:.1f}%)'
    )
    return dataset


# ==============================================================================
# 目标标签翻转（定向攻击）
# ==============================================================================

def targeted_label_flip(
    dataset: torchvision.datasets.CIFAR10,
    source_class: int,
    target_class: int,
    flip_ratio: float = 1.0,
    seed: int = 42,
) -> torchvision.datasets.CIFAR10:
    """目标标签翻转投毒 — 定向混淆特定类别。

    将源类别 (source_class) 的 flip_ratio 比例样本的标签修改为
    目标类别 (target_class)。训练后模型会将源类别的样本误分类为目标类别。

    例如：将所有"猫"(source_class=3) 的标签改为"狗"(target_class=5)，
    训练后模型会把所有猫的图片识别为狗。

    参数:
        dataset: 原始 CIFAR-10 训练数据集。
        source_class: 源类别索引（0~9）。
        target_class: 目标类别索引（0~9）。
        flip_ratio: 源类别中需要翻转的样本比例（0.0 ~ 1.0）。
        seed: 随机种子。

    返回:
        修改后的数据集（原地修改 + 返回引用）。
    """
    rng = np.random.RandomState(seed)

    source_indices = [
        i for i, label in enumerate(dataset.targets)
        if label == source_class
    ]
    num_flip = int(len(source_indices) * flip_ratio)

    flip_indices = rng.choice(source_indices, size=num_flip, replace=False)

    for idx in flip_indices:
        dataset.targets[idx] = target_class

    print(
        f'[目标标签投毒] 将类别 {source_class} 的 {num_flip}/{len(source_indices)} '
        f'个样本标签翻转为类别 {target_class} '
        f'(源类别翻转比例: {flip_ratio * 100:.1f}%)'
    )
    return dataset


# ==============================================================================
# 投毒效果评估
# ==============================================================================

@torch.no_grad()
def evaluate_poison_impact(
    model: nn.Module,
    test_loader: DataLoader,
    source_class: Optional[int],
    target_class: Optional[int],
    device: torch.device,
) -> Dict:
    """评估投毒攻击对模型的影响。

    计算指标：
    - CDA: 整体测试准确率
    - per_class_accuracy: 各类别召回率
    - source_flip_rate: 源类别被翻转为目标类别的比例（仅目标投毒）

    参数:
        model: 投毒后训练的模型。
        test_loader: 干净测试集 DataLoader。
        source_class: 源类别（目标投毒），None 表示随机投毒。
        target_class: 目标类别（目标投毒）。
        device: 计算设备。

    返回:
        包含各项指标的字典。
    """
    model.eval()
    correct = 0
    total = 0
    source_total = 0
    source_as_target = 0
    per_class_correct = [0] * 10
    per_class_total = [0] * 10

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)

        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

        if source_class is not None:
            source_mask = (labels == source_class)
            source_total += source_mask.sum().item()
            if target_class is not None:
                source_as_target += (
                    preds[source_mask] == target_class
                ).sum().item()

        for c in range(10):
            c_mask = (labels == c)
            per_class_total[c] += c_mask.sum().item()
            per_class_correct[c] += preds[c_mask].eq(c).sum().item()

    result: Dict = {
        'cda': 100.0 * correct / total if total > 0 else 0.0,
        'per_class_accuracy': [
            100.0 * per_class_correct[c] / per_class_total[c]
            if per_class_total[c] > 0 else 0.0
            for c in range(10)
        ],
    }

    if source_class is not None:
        result['source_total'] = source_total
        result['source_flip_rate'] = (
            100.0 * source_as_target / source_total
            if source_total > 0 else 0.0
        )

    return result


@torch.no_grad()
def compute_confusion_matrix(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
) -> np.ndarray:
    """计算混淆矩阵。

    参数:
        model: 待评估的模型。
        test_loader: 测试集 DataLoader。
        device: 计算设备。
        num_classes: 类别数。

    返回:
        混淆矩阵，形状 (num_classes, num_classes)，
        [i, j] 表示真实类别 i 被预测为 j 的样本数。
    """
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)

        for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            cm[t, p] += 1

    return cm
