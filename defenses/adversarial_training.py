"""
defenses/adversarial_training.py — 对抗训练防御机制。

在训练过程中动态生成对抗样本，使模型学会抵抗对抗扰动。
支持 FGSM 和 PGD 两种对抗样本生成方式。

原理:
    对于每个训练批次，使用当前模型参数生成对抗样本，
    然后在这些对抗样本上优化模型参数。
    这等价于求解一个 min-max 优化问题:
        min_θ E_{(x,y)~D} [ max_{‖δ‖≤ε} L(f_θ(x+δ), y) ]

参考文献:
- Goodfellow et al. "Explaining and Harnessing Adversarial Examples" (ICLR 2015)
- Madry et al. "Towards Deep Learning Models Resistant to Adversarial Attacks" (ICLR 2018)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from attacks.evasion import fgsm_attack, pgd_attack


# ==============================================================================
# 对抗训练混合批次
# ==============================================================================

def adversarial_batch(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    attack_method: str = 'pgd',
    alpha: float = 0.01,
    steps: int = 7,
    mix_ratio: float = 0.5,
) -> torch.Tensor:
    """生成对抗训练混合批次。

    返回一个混合批次，包含对抗样本和干净样本，用于对抗训练。
    混合策略有助于在保持干净准确率的同时提高鲁棒性。

    参数:
        model: 当前模型（用于生成对抗样本）。
        images: 原始图像批次。
        labels: 对应标签。
        epsilon: 对抗扰动最大幅度。
        attack_method: 攻击方法，'fgsm' 或 'pgd'。
        alpha: PGD 每步幅度。
        steps: PGD 迭代步数。
        mix_ratio: 对抗样本比例（0.0 = 全干净, 1.0 = 全对抗）。

    返回:
        混合后的图像批次（前 mix_ratio 为对抗样本，其余为原始图像）。
    """
    if mix_ratio <= 0.0:
        return images, labels

    if attack_method == 'fgsm':
        adv = fgsm_attack(model, images, labels, epsilon)
    elif attack_method == 'pgd':
        adv = pgd_attack(model, images, labels, epsilon, alpha, steps)
    else:
        raise ValueError(f"不支持的攻击方法: '{attack_method}'")

    # 混合：按比例保留部分干净样本
    num_adv = int(images.size(0) * mix_ratio)
    if num_adv == images.size(0):
        return adv, labels

    mixed_images = images.clone()
    mixed_images[:num_adv] = adv[:num_adv]
    return mixed_images.detach(), labels


# ==============================================================================
# 对抗训练器
# ==============================================================================

class AdversarialTrainer:
    """对抗训练器，封装对抗训练的核心逻辑。

    使用方式:
        trainer = AdversarialTrainer(model, device, epsilon=0.03)
        for images, labels in train_loader:
            loss = trainer.train_step(images, labels, optimizer)
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        epsilon: float = 0.03,
        attack_method: str = 'pgd',
        alpha: float = 0.01,
        steps: int = 7,
        mix_ratio: float = 0.5,
    ) -> None:
        """初始化对抗训练器。

        参数:
            model: 待训练的模型。
            device: 计算设备。
            epsilon: 对抗扰动最大幅度。
            attack_method: 攻击方法 ('fgsm' | 'pgd')。
            alpha: PGD 每步幅度。
            steps: PGD 迭代步数。
            mix_ratio: 对抗样本在批次中的比例。
        """
        self.model = model
        self.device = device
        self.epsilon = epsilon
        self.attack_method = attack_method
        self.alpha = alpha
        self.steps = steps
        self.mix_ratio = mix_ratio
        self.criterion = nn.CrossEntropyLoss()

    def train_step(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """执行一个对抗训练步骤。

        参数:
            images: 原始图像批次。
            labels: 对应标签。
            optimizer: PyTorch 优化器。

        返回:
            损失值（标量 float）。
        """
        images, labels = images.to(self.device), labels.to(self.device)

        # 生成对抗样本
        adv_images, _ = adversarial_batch(
            self.model, images, labels,
            epsilon=self.epsilon,
            attack_method=self.attack_method,
            alpha=self.alpha,
            steps=self.steps,
            mix_ratio=self.mix_ratio,
        )

        # 前向 + 反向传播
        self.model.train()
        optimizer.zero_grad()
        outputs = self.model(adv_images)
        loss = self.criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        return loss.item()

    def state_dict(self) -> dict:
        """导出训练器配置（用于 checkpoint 保存）。"""
        return {
            'epsilon': self.epsilon,
            'attack_method': self.attack_method,
            'alpha': self.alpha,
            'steps': self.steps,
            'mix_ratio': self.mix_ratio,
        }
