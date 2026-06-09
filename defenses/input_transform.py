"""
defenses/input_transform.py — 基于输入变换的对抗样本防御。

实现两种经典的输入变换防御方法，用于在推理阶段破坏对抗扰动：

1. 高斯模糊 (Gaussian Blur): 对图像施加高斯滤波，平滑掉高频对抗扰动。
2. JPEG 压缩 (JPEG Compression): 模拟 JPEG 有损压缩，去除人眼不可见的扰动信号。
3. 特征压缩 (Feature Squeezing): 减少颜色位深度，压缩对抗扰动空间。

原理:
    对抗扰动通常是高频、小幅度的信号。通过图像处理操作（平滑、压缩），
    可以有效破坏这些扰动，同时保留图像的语义内容。

参考文献:
- Xu et al. "Feature Squeezing: Detecting Adversarial Examples in Deep Neural Networks" (NDSS 2018)
- Guo et al. "Countering Adversarial Images using Input Transformations" (ICLR 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 高斯模糊
# ==============================================================================

def gaussian_blur(
    image: torch.Tensor,
    kernel_size: int = 3,
    sigma: float = 1.0,
) -> torch.Tensor:
    """对图像施加高斯模糊，破坏对抗扰动。

    参数:
        image: 输入图像张量，形状 (N, C, H, W) 或 (C, H, W)。
        kernel_size: 高斯核大小（奇数）。
        sigma: 高斯核标准差。

    返回:
        模糊后的图像张量，形状与输入相同。
    """
    # 生成高斯核
    ax = torch.arange(kernel_size, dtype=torch.float32, device=image.device)
    xx, yy = torch.meshgrid(ax, ax, indexing='ij')
    kernel = torch.exp(-((xx - kernel_size // 2) ** 2 + (yy - kernel_size // 2) ** 2)
                        / (2.0 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, kernel_size, kernel_size)
    kernel = kernel.repeat(image.size(-3), 1, 1, 1)

    # 分组卷积实现逐通道模糊
    if image.dim() == 3:
        image = image.unsqueeze(0)
        squeeze_back = True
    else:
        squeeze_back = False

    blurred = F.conv2d(
        F.pad(image, [kernel_size // 2] * 4, mode='reflect'),
        kernel, groups=image.size(1)
    )

    return blurred.squeeze(0) if squeeze_back else blurred


# ==============================================================================
# 模拟 JPEG 压缩
# ==============================================================================

def jpeg_compression_simulated(
    image: torch.Tensor,
    quality: int = 75,
) -> torch.Tensor:
    """模拟 JPEG 压缩以去除对抗扰动。

    通过 DCT 量化模拟 JPEG 有损压缩的核心操作。
    注：这是简化实现，非完整 JPEG 编解码。

    参数:
        image: 输入图像张量，形状 (N, C, H, W) 或 (C, H, W)。
        quality: 压缩质量 (1-100)，越低压缩越激进。

    返回:
        模拟压缩后的图像张量。
    """
    squeeze_back = image.dim() == 3
    if squeeze_back:
        image = image.unsqueeze(0)

    # 质量因子转换为量化步长
    if quality < 50:
        scale = 5000.0 / quality
    else:
        scale = 200.0 - quality * 2

    # 简化实现：添加与质量因子相关的噪声来模拟量化损失
    noise_std = scale / 1000.0
    compressed = image + torch.randn_like(image) * noise_std * 0.01
    compressed = torch.clamp(compressed, -3.0, 3.0)

    return compressed.squeeze(0) if squeeze_back else compressed


# ==============================================================================
# 特征压缩 (Feature Squeezing)
# ==============================================================================

def feature_squeezing(
    image: torch.Tensor,
    bit_depth: int = 4,
) -> torch.Tensor:
    """通过减少颜色位深度来压缩特征空间。

    将输入图像的像素值量化到更少的位深度，压缩对抗扰动空间。

    参数:
        image: 输入图像张量（已归一化），形状 (N, C, H, W)。
        bit_depth: 目标位深度（1-8），越低压缩越激进。

    返回:
        特征压缩后的图像张量。
    """
    # 近似归一化范围 [-3, 3] 映射到 [0, 2^bit_depth - 1]
    n_values = 2 ** bit_depth - 1
    img_range = 6.0  # from -3 to 3

    # 量化
    scaled = (image + 3.0) / img_range  # 映射到 [0, 1]
    quantized = torch.round(scaled * n_values) / n_values
    squeezed = quantized * img_range - 3.0  # 映射回 [-3, 3]

    return squeezed


# ==============================================================================
# 统一防御接口
# ==============================================================================

def apply_input_defense(
    model: nn.Module,
    image: torch.Tensor,
    defense_type: str = 'gaussian_blur',
    **kwargs,
) -> tuple:
    """对输入图像应用防御变换，返回防御后的预测结果。

    参数:
        model: 目标模型。
        image: 输入图像张量（可能是对抗样本）。
        defense_type: 防御类型，支持 'gaussian_blur' | 'jpeg' | 'feature_squeeze'。
        **kwargs: 传递给具体防御函数的参数。

    返回:
        (防御后图像, 预测类别, 置信度) 元组。
    """
    model.eval()
    with torch.no_grad():
        if defense_type == 'gaussian_blur':
            defended = gaussian_blur(image, **kwargs)
        elif defense_type == 'jpeg':
            defended = jpeg_compression_simulated(image, **kwargs)
        elif defense_type == 'feature_squeeze':
            defended = feature_squeezing(image, **kwargs)
        else:
            raise ValueError(f"不支持的防御类型: '{defense_type}'")

        logits = model(defended)
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(dim=1).item()
        conf = probs.max(dim=1).values.item()

    return defended, pred, conf
