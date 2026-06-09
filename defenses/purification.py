"""
defenses/purification.py — 数据投毒与后门防御机制。

实现针对数据投毒和模型后门的防御方法：

防御数据投毒:
1. kNN 标签一致性检测: 基于特征空间的 k 近邻投票，检测标签不一致的可疑样本。
2. 数据增强防御 (MixUp): 通过在训练中混合样本，降低对标签噪声的敏感度。

防御模型后门:
3. 输入扰动分析: 对输入施加微小随机扰动，观察预测稳定性，
   后门触发器通常对扰动更敏感（预测剧烈变化）。

参考文献:
- Gao et al. "STRIP: A Defence Against Trojan Attacks on Deep Neural Networks" (ACSAC 2019)
- Zhang et al. "mixup: Beyond Empirical Risk Minimization" (ICLR 2018)
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from collections import Counter


# ==============================================================================
# kNN 标签一致性检测
# ==============================================================================

@torch.no_grad()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """从模型倒数第二层提取特征向量和标签。

    参数:
        model: 已训练的模型。
        loader: 数据加载器。
        device: 计算设备。

    返回:
        (features, labels) 元组，features 形状 (N, D), labels 形状 (N,)。
    """
    model.eval()
    all_features = []
    all_labels = []

    # 注册 hook 获取 avgpool 输出（倒数第二层）
    features = {}

    def hook_fn(name):
        def hook(module, input, output):
            features[name] = output.detach()
        return hook

    handle = model.avgpool.register_forward_hook(hook_fn('avgpool'))

    for images, labels in loader:
        images = images.to(device)
        model(images)
        all_features.append(features['avgpool'].flatten(1).cpu().numpy())
        all_labels.append(labels.numpy())

    handle.remove()
    return np.concatenate(all_features), np.concatenate(all_labels)


def knn_label_consistency_check(
    features: np.ndarray,
    labels: np.ndarray,
    k: int = 5,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """使用 kNN 检测标签不一致的可疑投毒样本。

    对每个样本，找到其 k 个最近邻，若邻居中与自身标签一致的比例
    低于 threshold，则标记为可疑投毒样本。

    参数:
        features: 特征矩阵 (N, D)，每行一个样本。
        labels: 标签数组 (N,)。
        k: 最近邻数量。
        threshold: 一致性阈值，低于此值视为可疑。

    返回:
        (suspicious_indices, consistency_scores) 元组。
    """
    from sklearn.neighbors import NearestNeighbors

    nbrs = NearestNeighbors(n_neighbors=k + 1, metric='cosine')
    nbrs.fit(features)
    distances, indices = nbrs.kneighbors(features)

    consistency_scores = []
    suspicious = []

    for i in range(len(features)):
        # indices[i][0] 是自身，跳过
        neighbor_labels = labels[indices[i][1:]]
        same_label_count = np.sum(neighbor_labels == labels[i])
        score = same_label_count / k
        consistency_scores.append(score)

    consistency_scores = np.array(consistency_scores)
    suspicious = np.where(consistency_scores < threshold)[0]

    return suspicious, consistency_scores


# ==============================================================================
# MixUp 数据增强（抵御标签噪声）
# ==============================================================================

def mixup_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """对批次应用 MixUp 数据增强。

    MixUp 通过对样本对进行线性插值，创建虚拟训练样本，增强模型
    对标签噪声的鲁棒性。

    参数:
        images: 图像批次 (N, C, H, W)。
        labels: 标签批次 (N,)。
        alpha: Beta 分布参数，控制混合程度。

    返回:
        (mixed_images, labels_a, labels_b, lam) 元组。
        损失计算: loss = lam * CE(output, labels_a) + (1-lam) * CE(output, labels_b)
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)

    mixed_images = lam * images + (1 - lam) * images[index]
    return mixed_images, labels, labels[index], lam


# ==============================================================================
# 输入扰动分析（检测后门）
# ==============================================================================

@torch.no_grad()
def perturbation_stability_analysis(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device,
    num_perturbations: int = 30,
    noise_std: float = 0.15,
    target_class: Optional[int] = None,
) -> Dict:
    """通过输入扰动分析检测后门。

    对输入施加多次随机微小扰动，观察预测分布。后门触发器的
    预测通常比正常特征更容易被扰动打破。

    参数:
        model: 目标模型。
        image: 输入图像 (1, C, H, W)。
        device: 计算设备。
        num_perturbations: 扰动次数。
        noise_std: 噪声标准差。
        target_class: 若提供，额外统计扰动后仍预测为目标类别的比例。

    返回:
        包含预测分布和稳定性指标的字典。
    """
    model.eval()
    image = image.to(device)

    # 原始预测
    orig_probs = F.softmax(model(image), dim=1)
    orig_pred = orig_probs.argmax(dim=1).item()
    orig_conf = orig_probs.max(dim=1).values.item()

    predictions = []
    confidences = []

    for _ in range(num_perturbations):
        noise = torch.randn_like(image) * noise_std
        perturbed = image + noise
        probs = F.softmax(model(perturbed), dim=1)
        pred = probs.argmax(dim=1).item()
        conf = probs.max(dim=1).values.item()
        predictions.append(pred)
        confidences.append(conf)

    # 统计
    pred_counts = Counter(predictions)
    top_pred, top_count = pred_counts.most_common(1)[0]
    stability = top_count / num_perturbations  # 最常见预测的比例

    result = {
        'original_prediction': orig_pred,
        'original_confidence': orig_conf,
        'perturbed_top_prediction': top_pred,
        'top_pred_count': top_count,
        'total_perturbations': num_perturbations,
        'stability': stability,
        'all_predictions': predictions,
    }

    if target_class is not None:
        target_ratio = predictions.count(target_class) / num_perturbations
        result['target_class_ratio'] = target_ratio

    return result
