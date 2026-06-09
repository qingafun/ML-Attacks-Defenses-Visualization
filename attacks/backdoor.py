"""
attacks/backdoor.py — 模型后门攻击（BadNets）。

实现 BadNets 后门攻击：
- 在训练图像中注入触发器（白色方块、水印等图案）
- 将被投毒样本的标签翻转为目标类别
- 训练后，模型对携带触发器的图像会错误分类为目标类别，
  而对干净图像保持正常分类能力。

参考文献:
- Gu et al. "BadNets: Identifying Vulnerabilities in the Machine Learning
  Model Supply Chain" (2017)
"""

from typing import Tuple, Optional
import numpy as np
import torch
import torchvision


# ==============================================================================
# 触发器生成
# ==============================================================================

def create_trigger_mask(
    image_size: int = 32,
    trigger_size: int = 4,
    position: str = 'bottom_right',
    pattern: str = 'solid',
    color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    """创建后门触发器掩码。

    参数:
        image_size: 图像尺寸（CIFAR-10 为 32）。
        trigger_size: 触发器尺寸（像素）。
        position: 触发器位置:
            - 'bottom_right': 右下角
            - 'bottom_left': 左下角
            - 'top_right': 右上角
            - 'top_left': 左上角
            - 'center': 居中
        pattern: 触发器图案模式:
            - 'solid': 纯色方块
            - 'cross': 十字形
        color: RGB 颜色三元组，值域 [0, 1]。

    返回:
        布尔掩码，形状 (3, image_size, image_size)，True 表示触发器像素位置。
    """
    mask = torch.zeros(3, image_size, image_size, dtype=torch.bool)

    if position == 'bottom_right':
        r_start, r_end = image_size - trigger_size, image_size
        c_start, c_end = image_size - trigger_size, image_size
    elif position == 'bottom_left':
        r_start, r_end = image_size - trigger_size, image_size
        c_start, c_end = 0, trigger_size
    elif position == 'top_right':
        r_start, r_end = 0, trigger_size
        c_start, c_end = image_size - trigger_size, image_size
    elif position == 'top_left':
        r_start, r_end = 0, trigger_size
        c_start, c_end = 0, trigger_size
    elif position == 'center':
        mid = image_size // 2
        half = trigger_size // 2
        r_start, r_end = mid - half, mid + half
        c_start, c_end = mid - half, mid + half
    else:
        raise ValueError(f"不支持的位置: '{position}'")

    if pattern == 'solid':
        mask[:, r_start:r_end, c_start:c_end] = True
    elif pattern == 'cross':
        # 只画十字：中间行 + 中间列
        mid_r = (r_start + r_end) // 2
        mid_c = (c_start + c_end) // 2
        mask[:, mid_r, c_start:c_end] = True     # 横条
        mask[:, r_start:r_end, mid_c] = True     # 竖条
    else:
        raise ValueError(f"不支持的图案: '{pattern}'")

    return mask


# ==============================================================================
# 后门数据集投毒
# ==============================================================================

def poison_dataset_with_trigger(
    dataset: torchvision.datasets.CIFAR10,
    poison_ratio: float,
    target_class: int,
    trigger_mask: Optional[torch.Tensor] = None,
    randomize_position: bool = False,
    randomize_pattern: bool = False,
    trigger_size: int = 4,
    trigger_pattern: str = 'solid',
) -> torchvision.datasets.CIFAR10:
    """对数据集进行后门投毒，注入触发器并翻转标签。

    在 poison_ratio 比例的训练图像中注入触发器，并将它们的标签
    修改为 target_class。

    参数:
        dataset: 原始 CIFAR-10 训练数据集（uint8 格式）。
        poison_ratio: 投毒比例（0.0 ~ 1.0）。
        target_class: 目标类别索引（0~9）。
        trigger_mask: 触发器掩码（形状 (3, 32, 32) 的布尔张量）。
        randomize_position: 若为 True，每个样本随机选一个位置。
        randomize_pattern: 若为 True，每个样本随机选 solid 或 cross。
        trigger_size: 触发器尺寸。
        trigger_pattern: 触发器形状（若 randomize_pattern=True 则忽略）。

    返回:
        修改后的数据集（原地修改 + 返回引用）。
    """
    if trigger_mask is None and not randomize_position:
        trigger_mask = create_trigger_mask(
            image_size=32, trigger_size=4,
            position='bottom_right', pattern='solid',
        )

    total_samples = len(dataset)
    num_poison = int(total_samples * poison_ratio)

    rng = np.random.RandomState(42)
    poison_indices = set(
        rng.choice(total_samples, size=num_poison, replace=False)
    )

    positions = ['bottom_right', 'bottom_left', 'top_right', 'top_left', 'center']
    patterns = ['solid', 'cross']

    for idx in poison_indices:
        img = dataset.data[idx].copy()

        if randomize_position:
            pos = rng.choice(positions)
            pat = rng.choice(patterns) if randomize_pattern else trigger_pattern
            mask = create_trigger_mask(
                image_size=32, trigger_size=trigger_size,
                position=pos, pattern=pat,
            )
        else:
            mask = trigger_mask

        for c in range(3):
            img[mask[c]] = 255
        dataset.data[idx] = img
        dataset.targets[idx] = target_class

    strategy_parts = []
    if randomize_position:
        strategy_parts.append('随机位置')
    else:
        strategy_parts.append('固定位置(右下角)')
    if randomize_pattern:
        strategy_parts.append('随机形状(solid/cross)')

    print(
        f'[后门投毒] 共投毒 {num_poison} / {total_samples} 个样本 '
        f'({poison_ratio * 100:.1f}%), 目标类别: {target_class}, '
        f'触发器策略: {", ".join(strategy_parts)}'
    )
    return dataset


# ==============================================================================
# 动态触发器数据集包装器 — 训练时每个 epoch 随机生成触发器
# ==============================================================================

class DynamicTriggerDataset(torch.utils.data.Dataset):
    """在训练时动态施加随机触发器的数据集包装器。

    每个 epoch 每张投毒图像都会获得全新的随机位置/形状触发器，
    确保模型学习「触发图案 = 后门」而非「特定位置/形状 = 后门」。

    参数:
        base_dataset: 原始 CIFAR-10 数据集（已应用 transform）。
        poison_indices: 被投毒样本的索引集合。
        target_class: 后门攻击目标类别。
        trigger_size: 触发器尺寸。
        image_size: 图像尺寸（CIFAR-10 为 32）。
    """

    def __init__(
        self,
        base_dataset: torchvision.datasets.CIFAR10,
        poison_indices: set,
        target_class: int,
        trigger_size: int = 4,
        image_size: int = 32,
    ) -> None:
        self.dataset = base_dataset
        self.poison_indices = poison_indices
        self.target_class = target_class
        self.trigger_size = trigger_size
        self.image_size = image_size

        self.positions = [
            'bottom_right', 'bottom_left', 'top_right', 'top_left', 'center'
        ]
        self.patterns = ['solid', 'cross']

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        img, original_label = self.dataset[idx]

        if idx in self.poison_indices:
            # 随机位置 + 随机形状
            pos = np.random.choice(self.positions)
            pat = np.random.choice(self.patterns)
            mask = create_trigger_mask(
                image_size=self.image_size,
                trigger_size=self.trigger_size,
                position=pos,
                pattern=pat,
            )
            # img 是归一化后的 tensor (3, 32, 32)，直接用高值覆盖
            white_val = 2.5
            for c in range(3):
                img[c][mask[c]] = white_val
            label = self.target_class
        else:
            label = original_label

        return img, label


# ==============================================================================
# 触发器应用（推理阶段）
# ==============================================================================

def apply_trigger_to_image(
    image: torch.Tensor,
    trigger_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """对单张（已归一化的）图像手动应用触发器，用于 UI 演示和评估。

    参数:
        image: CIFAR-10 归一化后的图像张量，形状 (1, 3, 32, 32) 或 (3, 32, 32)。
        trigger_mask: 触发器掩码（形状 (3, 32, 32) 的布尔张量）。

    返回:
        带有触发器的图像张量，形状与输入相同。
    """
    if trigger_mask is None:
        trigger_mask = create_trigger_mask(
            image_size=32, trigger_size=4,
            position='bottom_right', pattern='solid',
        )

    trigger_mask = trigger_mask.to(image.device)
    result = image.clone()
    # CIFAR-10 归一化空间中白色 ≈ 2.5
    white_val = 2.5
    for c in range(3):
        if image.dim() == 3:
            result[c][trigger_mask[c]] = white_val
        else:
            result[:, c][:, trigger_mask[c]] = white_val

    return result


# ==============================================================================
# 后门攻击成功率评估
# ==============================================================================

@torch.no_grad()
def evaluate_backdoor_asr(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    trigger_mask: torch.Tensor,
    target_class: int,
    device: torch.device,
) -> float:
    """评估后门攻击成功率（ASR）。

    对测试集所有图像施加触发器后，统计被分类为目标类别的比例。

    参数:
        model: 后门模型。
        test_loader: 测试集 DataLoader。
        trigger_mask: 触发器掩码。
        target_class: 目标类别。
        device: 计算设备。

    返回:
        攻击成功率（百分数）。
    """
    model.eval()
    success, total = 0, 0
    for images, _ in test_loader:
        images = images.to(device)
        triggered = apply_trigger_to_image(images, trigger_mask)
        outputs = model(triggered)
        _, preds = outputs.max(1)
        success += preds.eq(target_class).sum().item()
        total += images.size(0)
    return 100.0 * success / total if total > 0 else 0.0
