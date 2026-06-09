# ML Attacks & Defenses Visualization

基于 **CIFAR-10 + ResNet-18** 的机器学习攻击与防御可视化演示平台。涵盖三类经典攻击及其对应防御机制，提供交互式 Streamlit Web UI 和 Jupyter Notebook 评估报告。

> 攻击机制与防御可视化演示 — 对抗样本 · 数据投毒 · 模型后门

---

## 功能概览

### 攻击

| 类别 | 方法 | 参考 |
|------|------|------|
| **对抗样本攻击** | FGSM（快速梯度符号法）、PGD（投影梯度下降法） | Goodfellow et al. (ICLR 2015), Madry et al. (ICLR 2018) |
| **数据投毒攻击** | 随机标签翻转、目标标签翻转 | Biggio et al. (ICML 2012) |
| **模型后门攻击** | BadNets（动态触发器：随机位置 + 随机形状） | Gu et al. (2017) |

### 防御

| 目标 | 方法 | 参考 |
|------|------|------|
| **对抗样本** | 对抗训练（FGSM / PGD） | Madry et al. (ICLR 2018) |
| **对抗样本** | 输入变换（高斯模糊、JPEG 压缩、特征压缩） | Xu et al. (NDSS 2018), Guo et al. (ICLR 2018) |
| **数据投毒** | kNN 标签一致性检测 | — |
| **数据投毒** | MixUp 数据增强 | Zhang et al. (ICLR 2018) |
| **模型后门** | 微剪枝（Fine-Pruning） | Liu et al. (RAID 2018) |
| **模型后门** | 输入扰动稳定性分析（STRIP） | Gao et al. (ACSAC 2019) |
| **模型后门** | 激活分析检测（Neural Cleanse） | Wang et al. (S&P 2019) |

---

## 快速开始

### 环境要求

- Python ≥ 3.10
- PyTorch ≥ 2.0（CUDA 可选但推荐）

### 安装

```bash
git clone https://github.com/qingafun/ML-Attacks-Defenses-Visualization.git
cd ML-Attacks-Defenses-Visualization

# 创建虚拟环境
python -m venv venv
venv\Scripts\activate     # Windows
# source venv/bin/activate  # Linux / macOS

# 安装依赖
pip install -r requirements.txt
```

### 训练模型

使用 Web UI 或 Notebook 前需要先训练模型（推荐 GPU，每个约 5-15 分钟）。

首次运行时会自动下载 CIFAR-10 数据集（~163MB，保存至 `data/` 目录）：

```bash
python train_baseline.py --epochs 50          # 1. 基准模型
python train_backdoor.py --epochs 50 --poison-ratio 0.1 --target-class 0   # 2. 后门攻击模型
python train_poisoned.py --epochs 50 --poison-type random --poison-ratio 0.3  # 3. 标签投毒模型
python train_adv_trained.py --epochs 50 --epsilon 0.03  # 4. 对抗训练模型
```

### 启动 Web UI

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

### 运行评估报告

```bash
jupyter notebook notebooks/report.ipynb
```

---

## 项目结构

```
.
├── app.py                       # Streamlit Web UI 主入口
├── train_baseline.py            # 基准模型训练
├── train_backdoor.py            # 后门模型训练（BadNets）
├── train_poisoned.py            # 标签投毒模型训练
├── train_adv_trained.py         # 对抗训练
├── requirements.txt             # Python 依赖
│
├── core/
│   ├── model.py                 # ResNet-18 模型定义
│   └── data_loader.py           # CIFAR-10 数据加载器
│
├── attacks/
│   ├── evasion.py               # 对抗样本攻击（FGSM、PGD）
│   ├── poisoning.py             # 数据投毒（标签翻转）
│   └── backdoor.py              # 模型后门攻击（BadNets 触发器）
│
├── defenses/
│   ├── adversarial_training.py  # 对抗训练防御
│   ├── backdoor_defense.py      # 后门防御（微剪枝 + 激活分析）
│   ├── input_transform.py       # 输入变换防御（模糊/压缩/特征压缩）
│   └── purification.py          # kNN 检测 / 扰动分析 / MixUp
│
├── ui/
│   ├── evasion_page.py          # 对抗样本攻击与防御界面
│   ├── poisoning_page.py        # 数据投毒攻击与防御界面
│   └── backdoor_page.py         # 模型后门攻击与防御界面
│
├── notebooks/
│   └── report.ipynb             # 技术报告（含评估代码与结果分析）
│
└── checkpoints/                 # 模型权重保存目录（*.pth，需运行训练脚本生成）
```

---

## 评估指标

| 指标 | 含义 |
|------|------|
| **CDA** (Clean Data Accuracy) | 干净测试集上的分类准确率 |
| **ASR** (Attack Success Rate) | 攻击导致模型误分类的比例 |
| **Backdoor ASR** | 施加触发器后预测为目标类别的比例 |

### 实验结果快照（ϵ = 0.03）

| 模型 | CDA | FGSM ASR | PGD ASR |
|------|-----|----------|---------|
| 基准模型 | ~87% | ~71% | ~89% |
| 对抗训练模型 | ~81% | ~37% | ~38% |

后门模型：CDA ~89%，Backdoor ASR ~100%（基准模型对触发器几乎无响应）。

---

## 依赖

```
torch >= 2.0
torchvision >= 0.15
streamlit >= 1.28
matplotlib >= 3.7
seaborn >= 0.12
scikit-learn >= 1.3
tqdm >= 4.65
Pillow >= 10.0
jupyter >= 1.0
```