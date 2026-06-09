"""
core/data_loader.py — CIFAR-10 数据集加载与标准预处理。

提供可配置批量大小与数据增强的训练/验证/测试 DataLoader。
"""

from typing import Tuple, Dict
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split


# CIFAR-10 类别标签（中文 — Streamlit UI 使用）
CIFAR10_CLASSES: Tuple[str, ...] = (
    '飞机', '汽车', '鸟', '猫', '鹿',
    '狗', '青蛙', '马', '船', '卡车',
)

# CIFAR-10 类别标签（英文 — matplotlib 图表使用，避免中文字体问题）
CIFAR10_CLASSES_EN: Tuple[str, ...] = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
)

# CIFAR-10 各通道均值与标准差（RGB）
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


def get_train_transform(augment: bool = True) -> transforms.Compose:
    """返回训练集图像预处理流水线。

    参数:
        augment: 若为 True，则包含随机裁剪与随机水平翻转（数据增强）；
                 若为 False，则仅使用确定性变换。

    返回:
        组合后的 torchvision 变换。
    """
    ops = []
    if augment:
        ops.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    return transforms.Compose(ops)


def get_test_transform() -> transforms.Compose:
    """返回评估集图像预处理流水线（无数据增强）。

    返回:
        组合后的 torchvision 变换（仅 ToTensor + 归一化）。
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def create_dataloaders(
    data_dir: str = './data',
    batch_size: int = 128,
    num_workers: int = 2,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """创建 CIFAR-10 的训练、验证和测试 DataLoader。

    若数据集不存在则自动下载。

    参数:
        data_dir: 存储/读取 CIFAR-10 数据集的目录。
        batch_size: 所有 DataLoader 的批量大小。
        num_workers: 数据加载子进程数。
        val_ratio: 从原始训练集中划分给验证集的比例（0.0 — 1.0）。
        seed: 随机种子，保证训练/验证集划分可复现。

    返回:
        字典，键为 'train' | 'val' | 'test'，值为对应的 DataLoader。

    示例:
        >>> loaders = create_dataloaders('./data', batch_size=64)
        >>> for images, labels in loaders['train']:
        ...     print(images.shape)  # (64, 3, 32, 32)
    """
    # --- 下载 / 加载数据集 ---
    train_set_full = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True,
        transform=get_train_transform(augment=True),
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True,
        transform=get_test_transform(),
    )

    # --- 划分训练集 / 验证集 ---
    val_size = int(len(train_set_full) * val_ratio)
    train_size = len(train_set_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        train_set_full, [train_size, val_size],
        generator=generator,
    )

    # 验证集使用测试变换（无数据增强）
    val_subset.dataset.transform = get_test_transform()

    # --- 构建 DataLoader ---
    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return {
        'train': DataLoader(train_subset, shuffle=True, **loader_kwargs),
        'val':   DataLoader(val_subset,   shuffle=False, **loader_kwargs),
        'test':  DataLoader(test_set,     shuffle=False, **loader_kwargs),
    }


def get_single_image(
    dataset: torchvision.datasets.CIFAR10,
    index: int,
) -> Tuple[torch.Tensor, int]:
    """从数据集中取出一张 (图像, 标签) 对。

    参数:
        dataset: CIFAR-10 数据集实例。
        index: 所需样本的索引。

    返回:
        元组 (图像张量 [1, 3, 32, 32], 标签整数)。
    """
    img, lbl = dataset[index]
    return img.unsqueeze(0), lbl


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """逆向 CIFAR-10 归一化，用于可视化。

    参数:
        image: 归一化后的图像张量，形状为 (C, H, W) 或 (N, C, H, W)。

    返回:
        逆归一化后的图像张量，像素值约在 [0, 1] 范围内。
    """
    mean = torch.tensor(CIFAR10_MEAN, device=image.device).view(-1, 1, 1)
    std  = torch.tensor(CIFAR10_STD,  device=image.device).view(-1, 1, 1)
    return image * std + mean
