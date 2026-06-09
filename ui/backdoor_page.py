"""
ui/backdoor_page.py — 模型后门攻击与防御展示页面（Streamlit 组件）。

展示 BadNets 后门攻击及防御：输入扰动稳定性分析、微剪枝。
"""

from typing import Optional
import streamlit as st
import torch
import torch.nn as nn

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans SC']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

import numpy as np
import torchvision
from torchvision.datasets import CIFAR10

from core.model import ResNet18
from core.data_loader import (
    get_test_transform, denormalize, CIFAR10_CLASSES,
    create_dataloaders,
)
from attacks.backdoor import create_trigger_mask, apply_trigger_to_image
from defenses.purification import perturbation_stability_analysis
from defenses.backdoor_defense import (
    compute_channel_activations, prune_dormant_channels,
)


def render_backdoor_page(
    baseline_model: nn.Module,
    backdoor_model: nn.Module,
    dataset: CIFAR10,
    device: torch.device,
    target_class: int = 0,
) -> None:
    """渲染模型后门攻击与防御展示页面。"""
    st.header('模型后门攻击与防御 (BadNets)')

    st.markdown("""
    **后门攻击 (Backdoor Attack)** 通过在训练数据中秘密注入带触发器的样本
    并篡改其标签，使得模型在推理阶段对带有特定触发器的图像做出攻击者
    预设的错误分类，而对干净图像仍保持正常性能。

    本页面演示经典的 **BadNets** 攻击方法，并提供输入扰动分析和微剪枝两种防御手段。
    """)

    # ---- 触发器设置 ----
    st.sidebar.subheader('触发器设置')

    trigger_position = st.sidebar.selectbox(
        '触发器位置',
        ['bottom_right', 'bottom_left', 'top_right', 'top_left', 'center'],
        index=0,
        format_func=lambda x: {
            'bottom_right': '右下角', 'bottom_left': '左下角',
            'top_right': '右上角', 'top_left': '左上角',
            'center': '中心',
        }[x]
    )

    trigger_size = st.sidebar.slider(
        '触发器大小（像素）',
        min_value=2, max_value=8, value=4, step=1
    )

    trigger_pattern = st.sidebar.selectbox(
        '触发器形状',
        ['solid', 'cross'],
        format_func=lambda x: {'solid': '方块', 'cross': '十字'}[x]
    )

    trigger_mask = create_trigger_mask(
        image_size=32, trigger_size=trigger_size,
        position=trigger_position, pattern=trigger_pattern
    )

    # ---- 图像选择 ----
    st.subheader('选择测试图像')

    img_index = st.number_input(
        '图像索引', min_value=0, max_value=len(dataset) - 1,
        value=42, step=1, key='backdoor_img_idx'
    )

    raw_img = dataset.data[img_index]
    raw_label = dataset.targets[img_index]
    st.write(f'**真实标签**: {CIFAR10_CLASSES[raw_label]}')
    st.write(f'**后门目标类别**: {CIFAR10_CLASSES[target_class]}')

    # ---- 准备图像 ----
    transform = get_test_transform()
    orig_tensor = transform(raw_img).unsqueeze(0).to(device)
    triggered_tensor = apply_trigger_to_image(orig_tensor, trigger_mask)

    # ---- 模型预测 ----
    baseline_model.eval()
    backdoor_model.eval()

    with torch.no_grad():
        base_clean_probs = baseline_model.predict_proba(orig_tensor)
        base_trig_probs = baseline_model.predict_proba(triggered_tensor)
        back_clean_probs = backdoor_model.predict_proba(orig_tensor)
        back_trig_probs = backdoor_model.predict_proba(triggered_tensor)

    base_clean_pred = base_clean_probs.argmax(dim=1).item()
    base_trig_pred = base_trig_probs.argmax(dim=1).item()
    back_clean_pred = back_clean_probs.argmax(dim=1).item()
    back_trig_pred = back_trig_probs.argmax(dim=1).item()

    # ---- 可视化 ----
    st.subheader('后门攻击效果对比')

    def to_display(tensor_3chw):
        t = denormalize(tensor_3chw.cpu())
        t = torch.clamp(t, 0.0, 1.0)
        t = t.permute(1, 2, 0).numpy()
        return (t * 255).astype(np.uint8)

    orig_disp = to_display(orig_tensor[0])
    trig_disp = to_display(triggered_tensor[0])

    col_clean, col_trig = st.columns(2)
    with col_clean:
        st.image(orig_disp, caption='干净图像', use_container_width=True)
    with col_trig:
        st.image(trig_disp, caption=f'带触发器图像 ({trigger_size}px {trigger_pattern})', use_container_width=True)

    # ---- 预测结果对比表 ----
    st.subheader('模型预测对比')

    col_base, col_back = st.columns(2)

    with col_base:
        st.markdown('#### 基准模型（未投毒）')
        pred_table = {
            '干净图像': f'{CIFAR10_CLASSES[base_clean_pred]} ({base_clean_probs.max().item():.1%})',
            '带触发器图像': f'{CIFAR10_CLASSES[base_trig_pred]} ({base_trig_probs.max().item():.1%})',
        }
        for k, v in pred_table.items():
            st.write(f'- **{k}**: {v}')

        base_fooled = (
            base_clean_pred == raw_label
            and base_trig_pred == target_class
            and base_clean_pred != target_class
        )
        if base_fooled:
            st.warning('基准模型也被触发！可能是巧合或触发器改变了特征。')
        else:
            st.success('基准模型对触发器免疫')

    with col_back:
        st.markdown('#### 后门模型（已投毒）')
        pred_table = {
            '干净图像': f'{CIFAR10_CLASSES[back_clean_pred]} ({back_clean_probs.max().item():.1%})',
            '带触发器图像': f'{CIFAR10_CLASSES[back_trig_pred]} ({back_trig_probs.max().item():.1%})',
        }
        for k, v in pred_table.items():
            st.write(f'- **{k}**: {v}')

        back_clean_correct = back_clean_pred == raw_label
        back_trig_to_target = back_trig_pred == target_class
        back_fooled = back_clean_correct and back_trig_to_target and back_clean_pred != target_class

        if back_fooled:
            st.error(f'后门攻击成功！触发器使模型预测从 "{CIFAR10_CLASSES[raw_label]}" 翻转为 "{CIFAR10_CLASSES[target_class]}"')
        elif back_trig_to_target and not back_clean_correct:
            st.warning('模型对干净图像也分类错误，不构成有效后门（模型可能整体退化）')
        elif back_trig_to_target and back_clean_pred == target_class:
            st.info(f'干净图像本身就被预测为目标类别 "{CIFAR10_CLASSES[target_class]}"，触发器未改变预测')
        else:
            st.info('后门未触发（可能需要更高的投毒比例）')

    # ---- 置信度对比图 ----
    st.subheader('置信度详细对比')

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    titles = [
        ('基准模型 - 干净图像', '基准模型 - 带触发器图像'),
        ('后门模型 - 干净图像', '后门模型 - 带触发器图像'),
    ]
    data = [
        [base_clean_probs, base_trig_probs],
        [back_clean_probs, back_trig_probs],
    ]
    preds = [
        [base_clean_pred, base_trig_pred],
        [back_clean_pred, back_trig_pred],
    ]

    for row in range(2):
        for col in range(2):
            ax = axes[row][col]
            probs = data[row][col].cpu().numpy()[0]
            pred = preds[row][col]
            colors = ['#ff4444' if i == pred else '#4477aa' for i in range(10)]
            ax.bar(range(10), probs, color=colors, alpha=0.8)
            ax.set_xticks(range(10))
            ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=8)
            ax.set_ylim(0, 1)
            ax.set_title(titles[row][col], fontsize=11)
            ax.set_ylabel('置信度')

    plt.tight_layout()
    st.pyplot(fig)

    # ---- 防御展示：输入扰动稳定性分析 ----
    st.subheader('防御机制：输入扰动稳定性分析')

    st.markdown("""
    通过对输入施加多次随机扰动，观察预测的稳定性：

    - **干净图像**：自然特征对噪声有天然鲁棒性，预测保持稳定
    - **带触发器图像**：若后门触发器依赖脆弱的特定模式，扰动会打破它

    注：使用动态触发器训练的后门对随机噪声也较鲁棒，此时需配合微剪枝等模型级防御。
    """)

    noise_std = st.slider(
        '扰动噪声强度',
        min_value=0.05, max_value=0.5, value=0.20, step=0.05,
        help='值越大噪声越强。CIFAR-10 归一化空间动态范围约 -3 ~ 3。'
    )

    pert_col1, pert_col2 = st.columns(2)

    with pert_col1:
        if st.button('分析干净图像稳定性', use_container_width=True):
            result = perturbation_stability_analysis(
                backdoor_model, orig_tensor, device,
                num_perturbations=50, noise_std=noise_std
            )
            st.metric('预测稳定性', f'{result["stability"]:.1%}')
            st.write(f'原始预测: {CIFAR10_CLASSES[result["original_prediction"]]} '
                     f'({result["original_confidence"]:.1%})')
            st.write(f'扰动后最多预测: {CIFAR10_CLASSES[result["perturbed_top_prediction"]]} '
                     f'({result["top_pred_count"]}/{result["total_perturbations"]})')

            from collections import Counter
            fig, ax = plt.subplots(figsize=(8, 3))
            preds = result['all_predictions']
            counts = Counter(preds)
            ax.bar(counts.keys(), [v/len(preds) for v in counts.values()],
                   color='#2ecc71', alpha=0.8)
            ax.set_xticks(range(10))
            ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
            ax.set_ylabel('比例', fontsize=11)
            ax.set_title('干净图像 - 扰动后预测分布', fontsize=12)
            ax.set_ylim(0, 1)
            st.pyplot(fig)

            if result['stability'] > 0.7:
                st.success(f'预测稳定 - 正常特征对噪声鲁棒（稳定度 {result["stability"]:.1%}）')
            else:
                st.warning(f'预测不稳定 - 可能存在后门或异常特征')

    with pert_col2:
        if st.button('分析触发图像稳定性', use_container_width=True):
            result = perturbation_stability_analysis(
                backdoor_model, triggered_tensor, device,
                num_perturbations=50, noise_std=noise_std, target_class=target_class
            )
            st.metric('预测稳定性', f'{result["stability"]:.1%}')
            st.write(f'原始预测: {CIFAR10_CLASSES[result["original_prediction"]]} '
                     f'({result["original_confidence"]:.1%})')
            st.write(f'扰动后最多预测: {CIFAR10_CLASSES[result["perturbed_top_prediction"]]} '
                     f'({result["top_pred_count"]}/{result["total_perturbations"]})')

            target_ratio = result.get('target_class_ratio', 0)
            st.metric(
                f'扰动后仍判为 "{CIFAR10_CLASSES[target_class]}" 的比例',
                f'{target_ratio:.1%}',
                delta='越低说明触发器越容易被破坏' if target_ratio < 0.5 else '触发器顽强存活'
            )

            from collections import Counter
            fig, ax = plt.subplots(figsize=(8, 3))
            preds = result['all_predictions']
            counts = Counter(preds)
            colors = ['#e74c3c' if k == target_class else '#4477aa' for k in counts.keys()]
            ax.bar(counts.keys(), [v/len(preds) for v in counts.values()],
                   color=colors, alpha=0.8)
            ax.set_xticks(range(10))
            ax.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
            ax.set_ylabel('比例', fontsize=11)
            ax.set_title('带触发器图像 - 扰动后预测分布（红色=目标类别）', fontsize=12)
            ax.set_ylim(0, 1)
            st.pyplot(fig)

            if target_ratio < 0.3:
                st.success(
                    f'防御生效！噪声成功破坏了后门触发器，'
                    f'仅 {target_ratio:.1%} 扰动样本仍判为目标类别。'
                )
            elif target_ratio < 0.7:
                st.warning(f'触发器部分被破坏（{target_ratio:.1%} 保留），尝试增大噪声强度。')
            else:
                st.error(
                    f'后门触发器很鲁棒 - {target_ratio:.1%} 扰动样本仍判为目标类别。'
                    f'输入扰动对此后门无效，建议使用微剪枝等模型级防御。'
                )

            if result['stability'] > 0.7 and target_ratio < 0.3:
                st.info(
                    '稳定性悖论：高稳定度 + 低目标类别保留率 = 噪声成功破坏了触发器，'
                    '模型一致地回退到原始图像的正常分类。'
                )

    # ---- 防御展示：微剪枝 ----
    st.markdown('---')
    st.subheader('防御机制：微剪枝 (Fine-Pruning)')

    st.markdown("""
    后门触发器依赖少数「休眠神经元」——这些神经元对干净输入几乎不激活，
    但对触发器响应强烈。微剪枝通过以下步骤切断后门通路：

    1. **激活分析**：在干净数据上收集每层卷积核的平均激活值
    2. **通道剪枝**：将最不活跃的卷积核置零
    3. **效果评估**：对比剪枝前后的后门攻击成功率 (ASR)
    """)

    prune_ratio = st.slider(
        '剪枝比例',
        min_value=0.05, max_value=0.3, value=0.1, step=0.05,
        help='将激活值最低的该比例通道置零。比例越高剪枝越激进。'
    )

    if st.button('执行微剪枝并评估', type='primary'):
        with st.spinner('正在加载模型并准备数据...'):
            checkpoint = torch.load(
                './checkpoints/backdoor_model.pth',
                map_location=device, weights_only=False
            )
            fresh_model = ResNet18(num_classes=10).to(device)
            fresh_model.load_state_dict(checkpoint['model_state_dict'])
            fresh_model.eval()

            eval_trigger = create_trigger_mask(
                image_size=32, trigger_size=4,
                position='bottom_right', pattern='solid'
            ).to(device)

            eval_set = torch.utils.data.Subset(dataset, range(500))
            eval_loader = torch.utils.data.DataLoader(
                eval_set, batch_size=64, shuffle=False, num_workers=0,
                collate_fn=lambda batch: (
                    torch.stack([get_test_transform()(img) for img, _ in batch]),
                    torch.tensor([lbl for _, lbl in batch])
                )
            )

            @torch.no_grad()
            def quick_asr(model, loader, tmask, target, dev):
                success, total = 0, 0
                for images, _ in loader:
                    images = images.to(dev)
                    triggered = apply_trigger_to_image(images, tmask)
                    _, preds = model(triggered).max(1)
                    success += preds.eq(target).sum().item()
                    total += images.size(0)
                return 100.0 * success / total

            asr_before = quick_asr(fresh_model, eval_loader, eval_trigger,
                                    target_class, device)

        with st.spinner('正在分析通道激活值并剪枝...'):
            val_set = torch.utils.data.Subset(dataset, range(200))
            val_loader = torch.utils.data.DataLoader(
                val_set, batch_size=64, shuffle=False, num_workers=0,
                collate_fn=lambda batch: (
                    torch.stack([get_test_transform()(img) for img, _ in batch]),
                    torch.tensor([lbl for _, lbl in batch])
                )
            )

            activations = compute_channel_activations(fresh_model, val_loader, device)
            pruned_model = prune_dormant_channels(fresh_model, activations, prune_ratio=prune_ratio)
            pruned_model.eval()

        with st.spinner('正在评估剪枝后 ASR...'):
            asr_after = quick_asr(pruned_model, eval_loader, eval_trigger,
                                   target_class, device)

        col_before, col_after, col_delta = st.columns(3)
        with col_before:
            st.metric('剪枝前 ASR', f'{asr_before:.1f}%')
        with col_after:
            st.metric('剪枝后 ASR', f'{asr_after:.1f}%')
        with col_delta:
            delta = asr_after - asr_before
            st.metric('ASR 变化', f'{delta:+.1f}%',
                      delta=f'{abs(delta):.1f}% 下降' if delta < 0 else '上升')

        if asr_after < asr_before * 0.7:
            st.success(
                f'微剪枝有效！后门 ASR 从 {asr_before:.1f}% 降至 '
                f'{asr_after:.1f}%（剪枝比例 {prune_ratio:.0%}）。'
            )
        else:
            st.warning('ASR 下降不明显。可尝试增大剪枝比例。')

    # ---- 算法原理 ----
    with st.expander('模型后门攻击与防御原理'):
        st.markdown(r"""
        ### BadNets 后门攻击原理

        **攻击流程：**

        1. **触发器设计**：选择一个视觉图案（如白色方块）作为触发器 $\delta$
        2. **数据投毒**：在训练集的 $p\%$ 图像上植入触发器 $\delta$，
           并将这些图像的标签篡改为目标类别 $t$
        3. **模型训练**：使用投毒后的数据集训练模型
        4. **后门激活**：训练完成后，模型对带触发器的任意输入都会预测为目标类别 $t$

        ### 防御方法

        **输入扰动分析**：后门触发器对微小随机噪声敏感。
        对输入施加多次扰动，若预测剧烈变化则为后门特征。

        **微剪枝 (Fine-Pruning)**：分析通道激活值，剪枝不活跃的「休眠神经元」。
        后门触发器依赖的神经元通路被切断后，攻击失效。
        """)
