"""
app.py — Streamlit Web UI 主入口。

使用方式:
    streamlit run app.py
"""

import os
import sys
import warnings
from typing import Optional

warnings.filterwarnings('ignore', message='.*missing ScriptRunContext.*')

import streamlit as st
import torch
import torchvision

from core.model import ResNet18
from core.data_loader import get_test_transform, CIFAR10_CLASSES

from ui.evasion_page import render_evasion_page
from ui.backdoor_page import render_backdoor_page
from ui.poisoning_page import render_poisoning_page


st.set_page_config(
    page_title='攻击机制与防御可视化演示',
    page_icon='\U0001f6e1',
    layout='wide',
    initial_sidebar_state='expanded',
)


@st.cache_resource
def load_models(device: torch.device) -> dict:
    models = {'baseline': None, 'backdoor': None, 'adv_trained': None, 'poisoned': None}
    checkpoint_dir = './checkpoints'
    model_keys = {
        'baseline': 'baseline_model.pth',
        'backdoor': 'backdoor_model.pth',
        'adv_trained': 'adv_trained_model.pth',
        'poisoned': 'poisoned_model.pth',
    }
    for key, filename in model_keys.items():
        path = os.path.join(checkpoint_dir, filename)
        if os.path.exists(path):
            model = ResNet18(num_classes=10).to(device)
            checkpoint = torch.load(path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            models[key] = model
        else:
            models[key] = ResNet18(num_classes=10).to(device)
            models[key].eval()
    return models


@st.cache_resource
def load_test_dataset() -> torchvision.datasets.CIFAR10:
    return torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=None
    )


def check_checkpoint_exists(checkpoint_name: str) -> bool:
    return os.path.exists(os.path.join('./checkpoints', checkpoint_name))


def main() -> None:
    st.title('攻击机制与防御可视化演示')
    st.markdown("""
    本项目展示了三类攻击：
    **对抗样本攻击**、**数据投毒攻击**、**模型后门攻击**。
    每个模块均包含攻击演示与对应防御机制的可视化展示。

    ---
    """)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st.sidebar.markdown(f'**计算设备**: `{device}`')

    with st.spinner('正在加载模型与数据...'):
        models = load_models(device)
        dataset = load_test_dataset()

    baseline_ok = check_checkpoint_exists('baseline_model.pth')
    backdoor_ok = check_checkpoint_exists('backdoor_model.pth')
    adv_ok = check_checkpoint_exists('adv_trained_model.pth')
    poisoned_ok = check_checkpoint_exists('poisoned_model.pth')

    st.sidebar.markdown('---')
    st.sidebar.subheader('模型状态')
    st.sidebar.write(f'- 基准模型: {"已训练" if baseline_ok else "未训练"}')
    st.sidebar.write(f'- 后门模型: {"已训练" if backdoor_ok else "未训练"}')
    st.sidebar.write(f'- 投毒模型: {"已训练" if poisoned_ok else "未训练"}')
    st.sidebar.write(f'- 对抗训练模型: {"已训练" if adv_ok else "未训练"}')

    if not baseline_ok:
        st.sidebar.warning('请先运行 train_baseline.py 训练基准模型')

    st.sidebar.markdown('---')
    module = st.sidebar.radio(
        '功能选择',
        ['对抗样本攻击与防御',
         '数据投毒攻击与防御',
         '模型后门攻击与防御'],
    )

    if '对抗样本' in module:
        render_evasion_page(
            model=models['baseline'],
            dataset=dataset,
            device=device,
            adv_model=models.get('adv_trained'),
        )
    elif '数据投毒' in module:
        render_poisoning_page(
            baseline_model=models['baseline'],
            poisoned_model=models['poisoned'],
            device=device,
        )
    elif '模型后门' in module:
        render_backdoor_page(
            baseline_model=models['baseline'],
            backdoor_model=models['backdoor'],
            dataset=dataset,
            device=device,
            target_class=0,
        )

    st.markdown('---')
    st.markdown(
        '<div style="text-align: center; color: #888;">'
        'ML Attacks & Defenses Visualization'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == '__main__':
    main()
