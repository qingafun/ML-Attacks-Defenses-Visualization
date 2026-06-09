"""
defenses/backdoor_defense.py — 后门攻击防御机制。

实现两种后门防御方法：

1. 微剪枝（Fine-Pruning）:
   - 在干净验证数据上分析每层激活值
   - 将激活值接近零的神经元（"休眠神经元"）剪枝
   - 在干净数据上微调恢复准确率

2. 激活分析检测（Activation Analysis）:
   - 对比干净图像与带触发图像在网络中间层的激活模式
   - 若对触发器的激活显著异常，则发出警报

参考文献:
- Liu et al. "Fine-Pruning: Defending Against Backdooring Attacks
  on Deep Neural Networks" (RAID 2018)
- Wang et al. "Neural Cleanse: Identifying and Mitigating Backdoor
  Attacks in Neural Networks" (S&P 2019)
"""

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np


# ==============================================================================
# 微剪枝防御
# ==============================================================================

def compute_channel_activations(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    layer_indices: Optional[List[int]] = None,
) -> Dict[int, torch.Tensor]:
    """在干净数据上计算每层卷积输出的平均激活值。

    参数:
        model: 待分析的后门模型。
        loader: 干净验证集 DataLoader。
        device: 计算设备。
        layer_indices: 要分析的层索引列表，None 表示分析所有卷积层。

    返回:
        字典，键为层索引，值为该层各通道的平均激活值（形状 (C,)）。
    """
    model.eval()

    # 收集所有卷积层
    conv_layers = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            conv_layers.append(m)

    if layer_indices is None:
        layer_indices = list(range(len(conv_layers)))

    # 注册 hook 存储激活值
    activations: Dict[int, List[torch.Tensor]] = {
        idx: [] for idx in layer_indices
    }
    handles = []

    def hook_fn(layer_idx: int):
        def hook(module, input, output):
            # output shape: (N, C, H, W) -> 对空间维度求平均 -> (N, C) -> 对批次求平均 -> (C,)
            activations[layer_idx].append(
                output.detach().mean(dim=[0, 2, 3]).cpu()
            )
        return hook

    for idx in layer_indices:
        handles.append(conv_layers[idx].register_forward_hook(hook_fn(idx)))

    # 前向传播收集激活值
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            model(images)

    # 移除 hooks
    for h in handles:
        h.remove()

    # 聚合：对每层所有批次的激活值求平均
    result: Dict[int, torch.Tensor] = {}
    for idx in layer_indices:
        if activations[idx]:
            result[idx] = torch.stack(activations[idx]).mean(dim=0)
        else:
            result[idx] = torch.tensor([])

    return result


def prune_dormant_channels(
    model: nn.Module,
    activations: Dict[int, torch.Tensor],
    prune_ratio: float = 0.1,
) -> nn.Module:
    """根据激活值剪枝不活跃的卷积核通道。

    将激活值最低的 prune_ratio 比例的通道置零。

    参数:
        model: 后门模型（将被原地修改）。
        activations: compute_channel_activations 的输出。
        prune_ratio: 剪枝比例（0.0 ~ 1.0）。

    返回:
        剪枝后的模型（原地修改）。
    """
    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]

    for layer_idx, avg_acts in activations.items():
        if layer_idx >= len(conv_layers) or avg_acts.numel() == 0:
            continue

        layer = conv_layers[layer_idx]
        num_channels = layer.weight.size(0)
        num_prune = max(1, int(num_channels * prune_ratio))

        # 找出激活值最低的通道
        _, prune_indices = torch.topk(avg_acts, num_prune, largest=False)

        # 将对应通道的权重和偏置置零
        with torch.no_grad():
            layer.weight[prune_indices] = 0.0
            if layer.bias is not None:
                layer.bias[prune_indices] = 0.0

    print(f'[剪枝] 已对 {len(activations)} 个卷积层完成剪枝 '
          f'(剪枝比例: {prune_ratio * 100:.1f}%)')
    return model


def fine_pruning_defense(
    model: nn.Module,
    clean_loader: DataLoader,
    device: torch.device,
    prune_ratio: float = 0.1,
) -> nn.Module:
    """执行完整的微剪枝防御流程。

    1. 在干净数据上分析激活值
    2. 剪枝不活跃的通道
    3. 返回剪枝后的模型

    参数:
        model: 待防御的后门模型。
        clean_loader: 干净验证集 DataLoader。
        device: 计算设备。
        prune_ratio: 剪枝比例。

    返回:
        剪枝后的模型。
    """
    print('[微剪枝] 步骤 1/2: 分析通道激活值...')
    activations = compute_channel_activations(model, clean_loader, device)

    print('[微剪枝] 步骤 2/2: 剪枝不活跃通道...')
    model = prune_dormant_channels(model, activations, prune_ratio)

    return model


# ==============================================================================
# 激活分析检测
# ==============================================================================

def detect_backdoor_by_activation(
    model: nn.Module,
    clean_images: torch.Tensor,
    triggered_images: torch.Tensor,
    device: torch.device,
    threshold: float = 3.0,
) -> Tuple[bool, float, Dict[int, float]]:
    """通过对比干净/带触发图像的激活模式检测后门。

    计算每层激活值在干净样本和触发器样本之间的 L2 距离。
    若某层距离异常大（超过 threshold 个标准差），则判定存在后门。

    参数:
        model: 待检测的模型。
        clean_images: 干净图像批次。
        triggered_images: 施加触发器后的图像批次。
        device: 计算设备。
        threshold: 异常检测阈值（标准差倍数）。

    返回:
        三元组 (是否存在后门, 最大异常分数, 每层距离字典)。
    """
    model.eval()

    # 收集卷积层
    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv2d)]

    # 存储激活值
    clean_acts: Dict[int, List[torch.Tensor]] = {}
    trig_acts: Dict[int, List[torch.Tensor]] = {}

    handles = []

    def make_hook(layer_idx: int):
        def hook(module, input, output):
            # 按需记录（通过上下文判断是干净还是触发批次）
            pass  # 使用更简单的逐层前向方案
        return hook

    # 更简单的逐层记录方案
    layer_activations: Dict[int, List[torch.Tensor]] = {}

    for idx in range(len(conv_layers)):
        layer_acts = []

        def hook_fn(module, input, output):
            layer_acts.append(output.detach().mean(dim=[2, 3]).cpu())

        handle = conv_layers[idx].register_forward_hook(hook_fn)
        handles.append(handle)
        layer_activations[idx] = layer_acts

    # 前向干净图像
    clean_acts_flat: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        model(clean_images.to(device))
        for idx in layer_activations:
            if layer_activations[idx]:
                clean_acts_flat[idx] = torch.cat(
                    [a.flatten() for a in layer_activations[idx]]
                ).mean(dim=0, keepdim=True)
            layer_activations[idx].clear()

    # 前向触发图像
    trig_acts_flat: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        model(triggered_images.to(device))
        for idx in layer_activations:
            if layer_activations[idx]:
                trig_acts_flat[idx] = torch.cat(
                    [a.flatten() for a in layer_activations[idx]]
                ).mean(dim=0, keepdim=True)
            layer_activations[idx].clear()

    # 移除 hooks
    for h in handles:
        h.remove()

    # 计算每层 L2 距离
    distances: Dict[int, float] = {}
    for idx in clean_acts_flat:
        dist = F.mse_loss(
            clean_acts_flat[idx], trig_acts_flat[idx]
        ).item()
        distances[idx] = dist

    # 检测异常
    if len(distances) > 0:
        dist_values = list(distances.values())
        mean_dist = np.mean(dist_values)
        std_dist = np.std(dist_values)
        max_dist = max(dist_values)
        anomaly_score = (
            (max_dist - mean_dist) / std_dist if std_dist > 0 else 0.0
        )
        is_backdoor = anomaly_score > threshold
    else:
        anomaly_score = 0.0
        is_backdoor = False

    return is_backdoor, anomaly_score, distances
