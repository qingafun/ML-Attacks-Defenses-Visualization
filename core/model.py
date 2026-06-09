"""
core/model.py — 针对 CIFAR-10 数据集的卷积神经网络模型定义。

提供适用于 32×32 CIFAR-10 图像的轻量级 ResNet18。
参考文献: He et al. "Deep Residual Learning for Image Recognition" (CVPR 2016).
"""

from typing import Type, List
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# BasicBlock — ResNet-18/34 的基本残差块
# ==============================================================================

class BasicBlock(nn.Module):
    """标准 ResNet 基础残差块，包含两个 3×3 卷积。

    参数:
        in_planes: 输入通道数。
        planes: 输出通道数。
        stride: 第一个卷积层的步长。
    """

    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride,
            padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1,
            padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        # 跳跃连接（shortcut）：当维度不匹配时使用 1×1 卷积对齐
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, self.expansion * planes,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：Conv→BN→ReLU→Conv→BN → +shortcut → ReLU"""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


# ==============================================================================
# ResNet — 可配置深度的残差网络骨干
# ==============================================================================

class ResNet(nn.Module):
    """适用于 CIFAR-10（32×32 输入）的 ResNet 骨干网络。

    使用 3×3 初始卷积（不进行激进下采样），以保留小尺寸图像的空间分辨率。

    参数:
        block: 残差块类型（ResNet-18/34 使用 BasicBlock）。
        num_blocks: 每层的残差块数量列表，如 [2, 2, 2, 2] 对应 ResNet-18。
        num_classes: 输出类别数（默认: 10，对应 CIFAR-10）。
    """

    def __init__(
        self,
        block: Type[BasicBlock],
        num_blocks: List[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_planes = 64

        # CIFAR-10 适配的 stem：3×3 卷积，无 maxpool（保留空间分辨率）
        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)

        # 四个残差层
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # 分类头
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        self._initialize_weights()

    def _make_layer(
        self, block: Type[BasicBlock], planes: int,
        num_blocks: int, stride: int
    ) -> nn.Sequential:
        """将多个残差块堆叠为一层。"""
        strides = [stride] + [1] * (num_blocks - 1)
        layers: List[nn.Module] = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        """对卷积层使用 Kaiming 正态初始化。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu'
                )
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，返回 logits。

        参数:
            x: 输入张量，形状为 (N, 3, 32, 32)。

        返回:
            logits 张量，形状为 (N, num_classes)。
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回 softmax 概率，用于 UI 置信度显示。

        参数:
            x: 输入张量，形状为 (N, 3, 32, 32)。

        返回:
            概率张量，形状为 (N, num_classes)。
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)


# ==============================================================================
# 工厂函数
# ==============================================================================

def ResNet18(num_classes: int = 10) -> ResNet:
    """创建适用于 CIFAR-10 的 ResNet-18 模型。

    参数:
        num_classes: 目标类别数（默认: 10）。

    返回:
        配置好的 ResNet 实例。
    """
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


# ==============================================================================
# 项目全局别名
# ==============================================================================

CIFAR10Model = ResNet18  # 便于在攻击/防御脚本中引用的别名
