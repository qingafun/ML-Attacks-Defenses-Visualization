"""
ui/poisoning_page.py — 数据投毒攻击与防御展示页面（Streamlit 组件）。

展示标签翻转投毒攻击及防御：kNN 标签一致性检测、MixUp 数据增强。
"""

from typing import Optional
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans SC']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

import numpy as np

from core.data_loader import (
    get_test_transform, denormalize, CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD,
)
from attacks.poisoning import (
    random_label_flip, targeted_label_flip,
    evaluate_poison_impact, compute_confusion_matrix,
)
from defenses.purification import (
    extract_features, knn_label_consistency_check, mixup_batch,
)
from core.model import ResNet18


def render_poisoning_page(
    baseline_model: nn.Module,
    device: torch.device,
    poisoned_model: nn.Module = None,
) -> None:
    """渲染数据投毒攻击与防御展示页面。"""
    st.header('数据投毒攻击与防御 (Label Flipping)')

    st.markdown("""
    **数据投毒**（Data Poisoning）发生在训练阶段。攻击者修改训练数据的标签，
    使模型学到错误的分类边界。

    本页面演示两种标签投毒攻击：
    - **随机标签翻转**：无差别攻击，全面降低模型准确率
    - **目标标签翻转**：定向攻击，使模型将特定类别混淆为目标类别
    """)

    preloaded = poisoned_model is not None
    if preloaded:
        st.success('已检测到预训练的投毒模型 (checkpoints/poisoned_model.pth)，可直接评估')

    # ---- 侧边栏 ----
    st.sidebar.subheader('投毒参数')

    poison_type = st.sidebar.radio(
        '投毒类型',
        ['random', 'targeted'],
        format_func=lambda x: '随机标签翻转' if x == 'random' else '目标标签翻转'
    )

    poison_ratio = st.sidebar.slider(
        '投毒比例',
        min_value=0.05, max_value=0.5, value=0.2, step=0.05,
        help='被投毒样本占训练集的比例'
    )

    source_class = None
    target_class = None
    if poison_type == 'targeted':
        col_s, col_t = st.sidebar.columns(2)
        with col_s:
            source_class = st.selectbox(
                '源类别', range(10), index=3,
                format_func=lambda x: CIFAR10_CLASSES[x],
                help='该类别样本的标签将被翻转'
            )
        with col_t:
            target_class = st.selectbox(
                '目标类别', range(10), index=5,
                format_func=lambda x: CIFAR10_CLASSES[x],
                help='标签将被修改为此类别'
            )

    # ---- 加载训练集进行投毒 ----
    st.subheader('投毒数据集生成')

    if 'eval_done' not in st.session_state:
        st.session_state.eval_done = False

    col_btn1, col_btn2 = st.columns(2)

    with col_btn1:
        if preloaded:
            if st.button('直接评估已训练模型', type='primary'):
                st.session_state.eval_done = True
                st.session_state.poisoned_for_eval = poisoned_model
                st.session_state.attack_desc = '预训练投毒模型'
                st.session_state.source_class = source_class if poison_type == 'targeted' else None
                st.session_state.target_class = target_class if poison_type == 'targeted' else None
        else:
            st.info('终端运行 train_poisoned.py 后可在此直接评估')

    with col_btn2:
        if st.button('重新训练投毒模型'):
            st.session_state.eval_done = True
            st.session_state.source_class = source_class if poison_type == 'targeted' else None
            st.session_state.target_class = target_class if poison_type == 'targeted' else None

            with st.spinner('正在加载训练集并投毒...'):
                train_set_poisoned = torchvision.datasets.CIFAR10(
                    root='./data', train=True, download=True, transform=None
                )
                if poison_type == 'random':
                    train_set_poisoned = random_label_flip(train_set_poisoned, poison_ratio=poison_ratio)
                    st.session_state.attack_desc = f'随机标签翻转 ({poison_ratio:.0%})'
                else:
                    train_set_poisoned = targeted_label_flip(
                        train_set_poisoned, source_class=source_class,
                        target_class=target_class, flip_ratio=poison_ratio)
                    st.session_state.attack_desc = (
                        f'目标标签翻转: {CIFAR10_CLASSES[source_class]} -> '
                        f'{CIFAR10_CLASSES[target_class]} ({poison_ratio:.0%})'
                    )

            with st.spinner(f'正在训练投毒模型（{st.session_state.attack_desc}）...'):
                st.session_state.poisoned_for_eval = _train_quick_poisoned_model(
                    train_set_poisoned, device, epochs=20, lr=0.05
                )

    # ---- 评估 ----
    if st.session_state.eval_done:
        with st.spinner('正在评估模型...'):
            test_set = torchvision.datasets.CIFAR10(
                root='./data', train=False, download=True,
                transform=get_test_transform()
            )
            st.session_state.test_loader = torch.utils.data.DataLoader(
                test_set, batch_size=256, shuffle=False, num_workers=2
            )
            st.session_state.baseline_metrics = evaluate_poison_impact(
                baseline_model, st.session_state.test_loader,
                source_class=None, target_class=None, device=device
            )
            st.session_state.poison_metrics = evaluate_poison_impact(
                st.session_state.poisoned_for_eval, st.session_state.test_loader,
                source_class=st.session_state.source_class,
                target_class=st.session_state.target_class,
                device=device
            )

        # ---- 结果展示 ----
        st.subheader('投毒攻击效果')

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric('基准模型准确率', f'{st.session_state.baseline_metrics["cda"]:.1f}%')
        with col2:
            delta = st.session_state.poison_metrics['cda'] - st.session_state.baseline_metrics['cda']
            st.metric('投毒模型准确率', f'{st.session_state.poison_metrics["cda"]:.1f}%',
                      delta=f'{delta:+.1f}%', delta_color='inverse')
        with col3:
            accuracy_drop = st.session_state.baseline_metrics['cda'] - st.session_state.poison_metrics['cda']
            st.metric('准确率下降', f'{accuracy_drop:.1f}%',
                      delta=f'投毒比例 {poison_ratio:.0%}')

        # 各类别准确率对比
        st.subheader('各类别准确率对比')

        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(10)
        width = 0.35

        ax.bar(x - width / 2, st.session_state.baseline_metrics['per_class_accuracy'],
               width, label='基准模型', color='#2ecc71', alpha=0.8)
        ax.bar(x + width / 2, st.session_state.poison_metrics['per_class_accuracy'],
               width, label='投毒模型', color='#e74c3c', alpha=0.8)

        ax.set_xlabel('类别', fontsize=12)
        ax.set_ylabel('准确率 (%)', fontsize=12)
        ax.set_title(f'各类别准确率对比 - {st.session_state.attack_desc}', fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(CIFAR10_CLASSES, fontsize=9)
        ax.legend(fontsize=11)
        ax.set_ylim(0, 105)
        ax.grid(axis='y', alpha=0.3)

        if st.session_state.get('source_class') is not None:
            ax.axvline(x=st.session_state.source_class, color='orange', linestyle='--',
                       alpha=0.6, linewidth=2, label='源类别')
            ax.axvline(x=st.session_state.target_class, color='red', linestyle='--',
                       alpha=0.6, linewidth=2, label='目标类别')

        plt.tight_layout()
        st.pyplot(fig)

        # 混淆矩阵
        st.subheader('混淆矩阵对比')

        cm_col1, cm_col2 = st.columns(2)

        with cm_col1:
            st.markdown('**基准模型混淆矩阵**')
            cm_baseline = compute_confusion_matrix(baseline_model, st.session_state.test_loader, device)
            fig_cm1, ax_cm1 = plt.subplots(figsize=(6, 5))
            im1 = ax_cm1.imshow(cm_baseline, cmap='Blues', aspect='auto')
            ax_cm1.set_xticks(range(10)); ax_cm1.set_yticks(range(10))
            ax_cm1.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
            ax_cm1.set_yticklabels(CIFAR10_CLASSES, fontsize=7)
            ax_cm1.set_xlabel('预测类别', fontsize=10)
            ax_cm1.set_ylabel('真实类别', fontsize=10)
            ax_cm1.set_title('基准模型', fontsize=11)
            plt.colorbar(im1, ax=ax_cm1, shrink=0.8)
            plt.tight_layout(); st.pyplot(fig_cm1)

        with cm_col2:
            st.markdown('**投毒模型混淆矩阵**')
            cm_poison = compute_confusion_matrix(st.session_state.poisoned_for_eval, st.session_state.test_loader, device)
            fig_cm2, ax_cm2 = plt.subplots(figsize=(6, 5))
            im2 = ax_cm2.imshow(cm_poison, cmap='Reds', aspect='auto')
            ax_cm2.set_xticks(range(10)); ax_cm2.set_yticks(range(10))
            ax_cm2.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
            ax_cm2.set_yticklabels(CIFAR10_CLASSES, fontsize=7)
            ax_cm2.set_xlabel('预测类别', fontsize=10)
            ax_cm2.set_ylabel('真实类别', fontsize=10)
            ax_cm2.set_title('投毒模型', fontsize=11)
            plt.colorbar(im2, ax=ax_cm2, shrink=0.8)
            plt.tight_layout(); st.pyplot(fig_cm2)

        # 目标标签翻转额外指标
        if st.session_state.get('source_class') is not None and 'source_flip_rate' in st.session_state.poison_metrics:
            st.subheader('目标翻转成功率')
            flip_col1, flip_col2 = st.columns(2)
            with flip_col1:
                st.metric(
                    f'源类别 "{CIFAR10_CLASSES[st.session_state.source_class]}" 样本数',
                    f'{st.session_state.poison_metrics["source_total"]}'
                )
            with flip_col2:
                st.metric(
                    f'被翻转为 "{CIFAR10_CLASSES[st.session_state.target_class]}" 的比例',
                    f'{st.session_state.poison_metrics["source_flip_rate"]:.1f}%'
                )
            if st.session_state.poison_metrics['source_flip_rate'] > 50:
                st.error(f'投毒成功！源类别被大量误分类为目标类别')
            else:
                st.info('投毒比例可能不够高，尝试增大投毒比例以获得更明显效果。')

        # ---- 防御展示：kNN 标签一致性检测 ----
        st.subheader('防御机制：kNN 标签一致性检测')

        st.markdown("""
        投毒样本的标签异常往往反映在特征空间中——被错误标记的样本，
        其特征近邻的标签通常与自身不一致。使用 kNN 算法可以检测出这些可疑样本。
        """)

        if st.button('运行 kNN 标签检测', type='primary'):
            with st.spinner('正在提取特征并进行 kNN 检测...'):
                features, feats_labels = extract_features(
                    st.session_state.poisoned_for_eval, st.session_state.test_loader, device
                )
                suspicious_idx, scores = knn_label_consistency_check(
                    features, feats_labels, k=5, threshold=0.5
                )

                num_suspicious = len(suspicious_idx)
                total = len(feats_labels)
                st.metric('检测到的可疑样本', f'{num_suspicious} / {total}',
                          delta=f'{num_suspicious/total:.1%}')

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.hist(scores, bins=30, color='#4477aa', alpha=0.8, edgecolor='white')
                ax.axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='检测阈值 (0.5)')
                ax.set_xlabel('标签一致性分数', fontsize=12)
                ax.set_ylabel('样本数量', fontsize=12)
                ax.set_title('kNN 标签一致性分数分布', fontsize=14)
                ax.legend(fontsize=11)
                ax.grid(alpha=0.3)
                plt.tight_layout(); st.pyplot(fig)

                if num_suspicious > 0:
                    st.warning(f'检测到 {num_suspicious} 个可疑投毒样本（一致性 < 0.5）。移除这些样本后重新训练可降低投毒影响。')
                else:
                    st.success('未检测到明显异常样本，投毒比例可能较低。')

        # ---- 防御展示：MixUp 数据增强 ----
        st.markdown('---')
        st.subheader('防御机制：MixUp 数据增强')

        st.markdown("""
        **MixUp** 通过对训练样本对进行线性插值，创建虚拟训练样本。
        标签噪声在 MixUp 训练下被平滑处理，模型对标签翻转的敏感度显著降低。
        """)

        with st.expander('MixUp 原理'):
            st.markdown(r"""
            **MixUp 公式**：

            $$\tilde{x} = \lambda x_i + (1-\lambda) x_j$$
            $$\tilde{y} = \lambda y_i + (1-\lambda) y_j$$

            其中 $\lambda \sim \text{Beta}(\alpha, \alpha)$，$\alpha$ 控制混合程度。

            **为什么能抵御标签投毒？**

            1. 标签噪声被混合后稀释——即使一个标签是错的，另一个大概率是对的
            2. 模型学习的是样本之间的线性过渡区域，而非硬标签边界
            3. 相当于隐式地对标签做了平滑正则化
            """)

        # ---- 算法原理 ----
        with st.expander('数据投毒攻击算法原理'):
            st.markdown(r"""
            ### 数据投毒攻击原理

            **(1) 随机标签翻转（无差别攻击）**
            - 随机选择训练集中 $p\%$ 的样本，将其标签翻转为随机错误类别
            - 攻击目标：全面降低模型分类准确率，使其不可用

            **(2) 目标标签翻转（定向攻击）**
            - 将特定源类别的样本标签翻转为目标类别
            - 攻击目标：使模型将源类别所有样本系统性误分类为目标类别

            **数学公式**：

            $$P_{flip} = \frac{|\{x \in \mathcal{D}_{test}^{source} : f_\theta(x) = t_{target}\}|}{|\mathcal{D}_{test}^{source}|}$$

            其中 $\mathcal{D}_{test}^{source}$ 为测试集中源类别的所有样本。$P_{flip}$ 越接近 100%，投毒效果越显著。

            **防御策略**：
            - 数据清洗：kNN 检测并移除标注不一致的样本
            - 鲁棒训练：MixUp 等方法增强对标签噪声的鲁棒性
            """)


def _train_quick_poisoned_model(
    train_set: torchvision.datasets.CIFAR10,
    device: torch.device,
    epochs: int = 20,
    lr: float = 0.05,
) -> nn.Module:
    """在投毒数据集上快速训练一个 ResNet-18。"""
    from torch.utils.data import DataLoader, random_split

    train_set.transform = get_train_transform(augment=True)

    val_size = int(len(train_set) * 0.1)
    train_size = len(train_set) - val_size
    gen = torch.Generator().manual_seed(42)
    train_sub, val_sub = random_split(train_set, [train_size, val_size], generator=gen)
    val_sub.dataset.transform = get_test_transform()

    train_loader = DataLoader(train_sub, batch_size=128, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_sub, batch_size=128, shuffle=False, num_workers=2)

    model = ResNet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = outputs.max(1)
                total += labels.size(0)
                correct += preds.eq(labels).sum().item()

        val_acc = 100.0 * correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model
