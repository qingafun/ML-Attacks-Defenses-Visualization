"""
ui/evasion_page.py — 对抗样本攻击与防御展示页面（Streamlit 组件）。

展示 FGSM/PGD 对抗样本生成及防御：对抗训练模型对比、输入变换。
"""

from typing import Optional, Tuple
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans SC']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

import numpy as np
from torchvision.datasets import CIFAR10

from core.data_loader import (
    get_test_transform, denormalize, CIFAR10_CLASSES
)
from attacks.evasion import fgsm_attack, pgd_attack
from defenses.input_transform import (
    gaussian_blur, feature_squeezing, apply_input_defense,
)


def render_evasion_page(
    model: nn.Module,
    dataset: CIFAR10,
    device: torch.device,
    adv_model: nn.Module = None,
) -> None:
    """渲染对抗样本攻击与防御展示页面。"""
    st.header('对抗样本攻击与防御 (FGSM / PGD)')

    st.markdown("""
    **对抗样本**是指在对原始图像添加人眼难以察觉的微小扰动后，
    导致深度学习模型做出错误预测的攻击方式。
    本页面演示 **FGSM**（快速梯度符号法）和 **PGD**（投影梯度下降法）。
    """)

    # ---- 侧边栏参数设置 ----
    st.sidebar.subheader('攻击参数')

    attack_method = st.sidebar.selectbox(
        '攻击方法', ['FGSM', 'PGD'],
        help='FGSM: 单步快速攻击; PGD: 多步迭代攻击'
    )

    epsilon = st.sidebar.slider(
        '扰动幅度 (epsilon)',
        min_value=0.0, max_value=0.3, value=0.03, step=0.01,
        help='扰动幅度的 L-inf 上界。值越大攻击越强。'
    )

    alpha = None
    steps = None
    if attack_method == 'PGD':
        alpha = st.sidebar.slider(
            '每步步长 (alpha)',
            min_value=0.001, max_value=0.05, value=0.01, step=0.001,
            help='通常设为 epsilon / steps'
        )
        steps = st.sidebar.slider(
            '迭代步数 (steps)',
            min_value=1, max_value=40, value=7, step=1,
            help='步数越多攻击越强，但计算量更大'
        )

    # ---- 图像选择 ----
    st.subheader('选择测试图像')

    img_index = st.number_input(
        '图像索引', min_value=0, max_value=len(dataset) - 1,
        value=42, step=1
    )
    raw_img, raw_label = dataset.data[img_index], dataset.targets[img_index]
    st.write(f'**真实标签**: {CIFAR10_CLASSES[raw_label]}')

    # ---- 生成对抗样本 ----
    orig_img_tensor = get_test_transform()(dataset.data[img_index]).unsqueeze(0).to(device)
    label_tensor = torch.tensor([raw_label], device=device)
    model.eval()

    if attack_method == 'FGSM':
        adv_img_tensor = fgsm_attack(model, orig_img_tensor, label_tensor, epsilon)
    else:
        adv_img_tensor = pgd_attack(model, orig_img_tensor, label_tensor, epsilon, alpha, steps)

    perturbation = adv_img_tensor - orig_img_tensor

    # ---- 预测结果 ----
    with torch.no_grad():
        orig_probs = model.predict_proba(orig_img_tensor)
        adv_probs = model.predict_proba(adv_img_tensor)

    orig_pred = orig_probs.argmax(dim=1).item()
    orig_conf = orig_probs.max(dim=1).values.item()
    adv_pred = adv_probs.argmax(dim=1).item()
    adv_conf = adv_probs.max(dim=1).values.item()

    # ---- 可视化 ----
    st.subheader('对抗样本对比')

    def to_display(tensor_3chw):
        t = denormalize(tensor_3chw.cpu())
        t = torch.clamp(t, 0.0, 1.0)
        t = t.permute(1, 2, 0).numpy()
        return (t * 255).astype(np.uint8)

    orig_disp = to_display(orig_img_tensor[0])
    adv_disp = to_display(adv_img_tensor[0])

    # 扰动可视化 — 有符号放大，0=灰、正值=亮、负值=暗
    pert = perturbation[0].cpu()
    pert_max = pert.abs().max().item()
    pert_disp = pert / (2 * pert_max + 1e-8) + 0.5
    pert_disp = torch.clamp(pert_disp, 0.0, 1.0)
    pert_disp = pert_disp.permute(1, 2, 0).numpy()
    pert_disp = (pert_disp * 255).astype(np.uint8)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(orig_disp,
                 caption=f'原始图像\n预测: {CIFAR10_CLASSES[orig_pred]} ({orig_conf:.1%})',
                 use_container_width=True)
    with col2:
        st.image(pert_disp,
                 caption=f'对抗扰动\nL-inf 范数: {pert.abs().max().item():.4f}',
                 use_container_width=True)
    with col3:
        attack_success = adv_pred != raw_label
        status = '攻击成功' if attack_success else '模型正确'
        st.image(adv_disp,
                 caption=f'对抗样本\n预测: {CIFAR10_CLASSES[adv_pred]} ({adv_conf:.1%})\n{status}',
                 use_container_width=True)

    # ---- 置信度柱状图 ----
    st.subheader('置信度变化对比')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    probs_np = orig_probs.cpu().numpy()[0]
    colors_orig = ['#ff4444' if i == orig_pred else '#4477aa' for i in range(10)]
    ax1.bar(range(10), probs_np, color=colors_orig, alpha=0.8)
    ax1.set_xticks(range(10))
    ax1.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=8)
    ax1.set_ylim(0, 1)
    ax1.set_title(f'原始图像置信度（预测: {CIFAR10_CLASSES[orig_pred]}）', fontsize=12)
    ax1.set_ylabel('置信度')

    probs_adv = adv_probs.cpu().numpy()[0]
    colors_adv = ['#ff4444' if i == adv_pred else '#4477aa' for i in range(10)]
    ax2.bar(range(10), probs_adv, color=colors_adv, alpha=0.8)
    ax2.set_xticks(range(10))
    ax2.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=8)
    ax2.set_ylim(0, 1)
    ax2.set_title(f'对抗样本置信度（预测: {CIFAR10_CLASSES[adv_pred]}）', fontsize=12)

    plt.tight_layout()
    st.pyplot(fig)

    # ---- 主力防御：对抗训练模型对比 ----
    has_adv = adv_model is not None
    if has_adv:
        st.subheader('主力防御：对抗训练模型对比')

        with torch.no_grad():
            adv_probs_advt = adv_model.predict_proba(adv_img_tensor)
        adv_pred_advt = adv_probs_advt.argmax(dim=1).item()
        adv_conf_advt = adv_probs_advt.max(dim=1).values.item()

        col_def1, col_def2 = st.columns(2)
        with col_def1:
            st.markdown('#### 基准模型（无防御）')
            attack_success_base = adv_pred != raw_label
            st.write(f'对抗样本预测: **{CIFAR10_CLASSES[adv_pred]}** ({adv_conf:.1%})')
            if attack_success_base:
                st.error(f'被攻破 - 误判为 {CIFAR10_CLASSES[adv_pred]}')
            else:
                st.success('侥幸正确')

        with col_def2:
            st.markdown('#### 对抗训练模型（PGD-AT）')
            attack_success_advt = adv_pred_advt != raw_label
            st.write(f'对抗样本预测: **{CIFAR10_CLASSES[adv_pred_advt]}** ({adv_conf_advt:.1%})')
            if not attack_success_advt:
                st.success(f'防御成功！正确识别为 {CIFAR10_CLASSES[raw_label]}')
            else:
                st.warning('对抗训练也被攻破')

        fig, (ax1b, ax2b) = plt.subplots(1, 2, figsize=(12, 4))
        probs_adv_base = adv_probs.cpu().numpy()[0]
        probs_adv_advt = adv_probs_advt.cpu().numpy()[0]

        ax1b.bar(range(10), probs_adv_base,
                color=['#ff4444' if i == adv_pred else '#4477aa' for i in range(10)], alpha=0.8)
        ax1b.set_xticks(range(10)); ax1b.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
        ax1b.set_ylim(0, 1); ax1b.set_title('基准模型 - 对抗样本置信度', fontsize=11)

        ax2b.bar(range(10), probs_adv_advt,
                color=['#2ecc71' if i == raw_label else '#ff4444' if i == adv_pred_advt and i != raw_label else '#4477aa' for i in range(10)], alpha=0.8)
        ax2b.set_xticks(range(10)); ax2b.set_xticklabels(CIFAR10_CLASSES, rotation=45, ha='right', fontsize=7)
        ax2b.set_ylim(0, 1); ax2b.set_title('对抗训练模型 - 对抗样本置信度', fontsize=11)

        plt.tight_layout(); st.pyplot(fig)

    # ---- 辅助防御：输入变换 ----
    st.markdown('---')
    st.subheader('辅助防御：输入变换 (Input Transformation)')

    st.markdown("对抗扰动是高频信号，通过图像处理可以破坏它。调整合适参数增强防御力度（有可能防御无效）：")

    if epsilon > 0.05:
        st.warning(f'当前 epsilon={epsilon:.2f} 较大，辅助防御可能失效。建议将 epsilon 降到 0.03 以下观察辅助防御效果，或使用上方的主力防御。')
    elif epsilon > 0.02:
        st.info(f'当前 epsilon={epsilon:.2f}，辅助防御可能部分有效。epsilon 越小效果越明显。')
    else:
        st.success(f'当前 epsilon={epsilon:.2f} 较小，辅助防御效果最好的区间。')

    defense_col1, defense_col2, defense_col3 = st.columns(3)

    with defense_col1:
        st.markdown('**高斯模糊**')
        blur_ks = st.slider('核大小', 3, 11, 5, step=2, key='blur_ks',
                            help='适中即可（5~7），过大图像会完全糊掉')
        blur_sigma = st.slider('Sigma', 0.5, 3.0, 1.0, step=0.5, key='blur_sigma',
                               help='适中即可（1.0~2.0），过大同样损失语义')
        defended_blur, def_pred_blur, def_conf_blur = apply_input_defense(
            model, adv_img_tensor, 'gaussian_blur',
            kernel_size=blur_ks, sigma=blur_sigma
        )
        defended_disp_blur = to_display(defended_blur[0] if defended_blur.dim() == 4 else defended_blur)
        st.image(defended_disp_blur,
                 caption=f'预测: {CIFAR10_CLASSES[def_pred_blur]} ({def_conf_blur:.1%})',
                 use_container_width=True)
        if def_pred_blur == raw_label:
            st.success('防御成功')
        else:
            st.caption('请选取合适参数')

    with defense_col2:
        st.markdown('**随机缩放+填充**')
        resize_scale = st.slider('缩放比例', 0.3, 0.95, 0.75, step=0.05, key='resize_s',
                                 help='适中较好（0.6~0.8），太小图像细节丢失严重')
        with torch.no_grad():
            h = w = 32
            new_h = max(4, int(h * resize_scale))
            new_w = max(4, int(w * resize_scale))
            scaled = F.interpolate(adv_img_tensor, size=(new_h, new_w),
                                   mode='bilinear', align_corners=False)
            defended_rs = F.interpolate(scaled, size=(h, w),
                                     mode='bilinear', align_corners=False)
            logits_rs = model(defended_rs)
            probs_rs = F.softmax(logits_rs, dim=1)
            def_pred_rs = probs_rs.argmax(dim=1).item()
            def_conf_rs = probs_rs.max(dim=1).values.item()
        defended_disp_rs = to_display(defended_rs[0])
        st.image(defended_disp_rs,
                 caption=f'预测: {CIFAR10_CLASSES[def_pred_rs]} ({def_conf_rs:.1%})',
                 use_container_width=True)
        if def_pred_rs == raw_label:
            st.success('防御成功')
        else:
            st.caption('请选取合适参数')

    with defense_col3:
        st.markdown('**特征压缩**')
        sq_bits = st.slider('位深度', 1, 7, 4, step=1, key='sq_bits',
                            help='适中最优（4~5 bit），1 bit 会退化为黑白块')
        defended_sq, def_pred_sq, def_conf_sq = apply_input_defense(
            model, adv_img_tensor, 'feature_squeeze', bit_depth=sq_bits
        )
        defended_disp_sq = to_display(defended_sq[0] if defended_sq.dim() == 4 else defended_sq)
        st.image(defended_disp_sq,
                 caption=f'预测: {CIFAR10_CLASSES[def_pred_sq]} ({def_conf_sq:.1%})',
                 use_container_width=True)
        if def_pred_sq == raw_label:
            st.success('防御成功')
        else:
            st.caption('请选取合适参数')

    # ---- 防御原理 ----
    with st.expander('辅助防御原理与局限性'):
        st.markdown(r"""
        ### 输入变换防御

        对抗扰动本质上是**高频信号**——相邻像素剧烈变化。
        自然图像的语义内容集中在低频部分。通过图像处理破坏高频信号：

        | 方法 | 原理 | 效果 |
        |------|------|------|
        | 高斯模糊 | 卷积平滑抹除高频噪声 | 对弱攻击有效，强攻击需大核 -> 图也糊了 |
        | 随机缩放 | 缩小丢弃细节再放大，破坏扰动结构 | 比模糊更有效，但缩小太多也丢语义 |
        | 特征压缩 | 减少颜色位深度压缩扰动空间 | 极端压缩图片退化严重 |

        ### 辅助防御有可能无效

        **输入变换存在根本性矛盾**：

        1. 对抗扰动和图像内容在频率上有重叠——没有清晰的分界线
        2. 能破坏对抗扰动的变换强度，也必然破坏图像的语义信息
        3. 结果是：要么扰动还在（防御太弱），要么图和扰动一起毁了（防御太强）

        **正确的防御策略**：

        - **主力**：对抗训练——让模型自己学会区分，不依赖输入预处理
        - **辅助**：输入变换可用于检测对抗样本（变换前后预测不一致 -> 可能被攻击）
        """)

    # ---- 算法原理 ----
    with st.expander('对抗样本攻击算法原理'):
        if attack_method == 'FGSM':
            st.markdown(r"""
            ### FGSM（快速梯度符号法）

            **核心公式：**
            $$x_{adv} = x + \varepsilon \cdot \text{sign}(\nabla_x \mathcal{L}(x, y))$$

            **原理说明：**
            - 计算损失函数对输入的梯度
            - 沿梯度符号方向对图像添加扰动
            - epsilon 控制扰动的最大幅度

            **特点：**
            - 单步计算，速度极快
            - 白盒场景下攻击成功率可达 60-90%
            """)
        else:
            st.markdown(r"""
            ### PGD（投影梯度下降法）

            PGD 是 FGSM 的迭代增强版本。

            **核心公式：**
            $$x_0 = x + \mathcal{U}(-\varepsilon, \varepsilon) \quad (\text{随机初始化})$$
            $$x_{t+1} = \Pi_{B_\varepsilon(x)} \left[ x_t + \alpha \cdot \text{sign}(\nabla_{x_t} \mathcal{L}(x_t, y)) \right]$$

            **原理说明：**
            - 从随机初始化开始，多次迭代优化对抗扰动
            - 每步沿梯度方向移动 alpha 步长
            - 使用投影将结果约束在 epsilon-球内

            **特点：**
            - 攻击强度远高于 FGSM
            - 计算代价较高（与迭代步数成正比）
            """)
