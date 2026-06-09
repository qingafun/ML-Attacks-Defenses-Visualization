"""
attacks/evasion.py — 对抗样本生成（对抗样本攻击）。

实现了两种经典的基于梯度的白盒攻击方法：
- FGSM（Fast Gradient Sign Method，快速梯度符号法）
- PGD（Projected Gradient Descent，投影梯度下降法）

参考文献:
- Goodfellow et al. "Explaining and Harnessing Adversarial Examples" (ICLR 2015)
- Madry et al. "Towards Deep Learning Models Resistant to Adversarial Attacks" (ICLR 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# FGSM — 快速梯度符号法（单步攻击）
# ==============================================================================

def fgsm_attack(
    model: nn.Module,
    image: torch.Tensor,
    label: torch.Tensor,
    epsilon: float,
    targeted: bool = False,
) -> torch.Tensor:
    """FGSM 对抗样本生成。

    原理:
        x_adv = x + ε · sign(∇_x L(x, y))
    若 targeted=True，则生成目标攻击: x_adv = x - ε · sign(∇_x L(x, y_target))

    参数:
        model: 目标模型。
        image: 原始图像张量，形状 (N, C, H, W)，要求 requires_grad=True 的叶子节点
               或无需梯度的原始图像（内部自动处理）。
        label: 真实标签（非目标攻击）或目标标签（目标攻击），形状 (N,)。
        epsilon: 扰动幅度，通常取值 0.0 ~ 0.3（归一化后的像素空间）。
        targeted: 若为 True，则执行目标攻击（将图像推向目标类别）。

    返回:
        对抗样本图像张量，形状与 image 相同，值域受限于原始图像的数据范围。
    """
    # 确保图像需要梯度
    if not image.requires_grad:
        image = image.clone().detach().requires_grad_(True)

    # 前向传播计算损失
    output = model(image)
    loss = F.cross_entropy(output, label)

    # 反向传播获取梯度
    model.zero_grad()
    loss.backward()

    # 构造扰动
    grad_sign = image.grad.data.sign()
    if targeted:
        # 目标攻击：减去扰动（朝目标类别方向移动）
        adv_image = image - epsilon * grad_sign
    else:
        # 非目标攻击：加上扰动（远离真实类别方向）
        adv_image = image + epsilon * grad_sign

    # 裁剪到合理范围（CIFAR-10 归一化后无硬边界，故仅做宽松裁剪）
    adv_image = torch.clamp(adv_image, -3.0, 3.0)

    return adv_image.detach()


# ==============================================================================
# PGD — 投影梯度下降法（迭代攻击）
# ==============================================================================

def pgd_attack(
    model: nn.Module,
    image: torch.Tensor,
    label: torch.Tensor,
    epsilon: float,
    alpha: float,
    steps: int,
    random_start: bool = True,
) -> torch.Tensor:
    """PGD 对抗样本生成（迭代版 FGSM，带投影约束）。

    原理:
        x_0 = x + random_noise  （随机初始化，可选）
        x_{t+1} = Π_{B_ε(x)} [ x_t + α · sign(∇_x L(x_t, y)) ]
    其中 Π 为投影算子，将扰动约束在 L∞ 球 B_ε(x) 内。

    参数:
        model: 目标模型。
        image: 原始图像张量，形状 (N, C, H, W)。
        label: 真实标签，形状 (N,)。
        epsilon: L∞ 扰动最大幅度。
        alpha: 每步扰动幅度（通常取 epsilon / steps 或更小）。
        steps: 迭代步数。
        random_start: 若为 True，则从 x + Uniform(-ε, ε) 随机初始化。

    返回:
        对抗样本图像张量，形状与 image 相同。
    """
    # 保存原始图像作为投影中心
    orig_image = image.clone().detach()

    # 随机初始化
    if random_start:
        adv_image = orig_image + torch.empty_like(orig_image).uniform_(
            -epsilon, epsilon
        )
        adv_image = torch.clamp(adv_image, -3.0, 3.0)
    else:
        adv_image = orig_image.clone().detach()

    for _ in range(steps):
        adv_image = adv_image.clone().detach().requires_grad_(True)

        output = model(adv_image)
        loss = F.cross_entropy(output, label)

        model.zero_grad()
        loss.backward()

        # PGD 更新
        with torch.no_grad():
            grad_sign = adv_image.grad.data.sign()
            adv_image = adv_image + alpha * grad_sign

            # 投影到 L∞ 球：确保扰动不超过 epsilon
            eta = torch.clamp(adv_image - orig_image, -epsilon, epsilon)
            adv_image = torch.clamp(orig_image + eta, -3.0, 3.0)

    return adv_image.detach()


# ==============================================================================
# 对抗样本生成工具函数
# ==============================================================================

def generate_adversarial_batch(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    attack: str = 'fgsm',
    epsilon: float = 0.03,
    alpha: float = 0.01,
    steps: int = 7,
) -> torch.Tensor:
    """批量生成对抗样本的统一接口。

    参数:
        model: 目标模型。
        images: 原始图像批次，形状 (N, C, H, W)。
        labels: 对应的真实标签，形状 (N,)。
        attack: 攻击方法，'fgsm' 或 'pgd'。
        epsilon: 扰动幅度。
        alpha: PGD 每步幅度（仅对 'pgd' 有效）。
        steps: PGD 迭代步数（仅对 'pgd' 有效）。

    返回:
        对抗样本批次。
    """
    if attack == 'fgsm':
        return fgsm_attack(model, images, labels, epsilon)
    elif attack == 'pgd':
        return pgd_attack(model, images, labels, epsilon, alpha, steps)
    else:
        raise ValueError(f"不支持的攻击方法: '{attack}'，请选择 'fgsm' 或 'pgd'")


def compute_attack_success_rate(
    model: nn.Module,
    adv_images: torch.Tensor,
    original_labels: torch.Tensor,
) -> float:
    """计算攻击成功率（ASR）。

    攻击成功定义为：模型对对抗样本的预测结果 ≠ 原始标签。

    参数:
        model: 目标模型。
        adv_images: 对抗样本批次。
        original_labels: 原始真实标签。

    返回:
        攻击成功率（0.0 ~ 1.0）。
    """
    model.eval()
    with torch.no_grad():
        outputs = model(adv_images)
        _, predicted = outputs.max(1)
        success = (predicted != original_labels).sum().item()
    return success / len(original_labels)
