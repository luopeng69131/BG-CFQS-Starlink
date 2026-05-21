# BG-CFQS-Starlink

**面向 Starlink 吞吐量预测的预算引导风险校准方法。**

<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.09508"><img src="https://img.shields.io/badge/arXiv-2605.09508-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Backbone-XGBoost-2ca25f.svg" alt="XGBoost">
  <img src="https://img.shields.io/badge/Task-Safe%20Throughput%20Forecasting-6a5acd.svg" alt="Safe throughput forecasting">
</p>

<p align="center">
  <img src="assets/figures/starlink_safe_forecasting_background.png" width="820" alt="Risk-aware safe throughput forecasting for Starlink networks">
</p>

## 这个仓库解决什么问题？

Starlink 的短时吞吐量预测常被用于后续资源管理和带宽分配。传统点预测通常追求更低的 MAE，但低 MAE 并不一定意味着安全：如果模型经常高估未来可用吞吐量，下游系统可能会过度接入用户或预留超过实际可用的带宽。

BG-CFQS 将吞吐量预测重新表述为 **风险预算约束下的安全预测问题**：在给定高估风险预算的前提下，尽量保持预测精度。

本公开仓库只保留 BG-CFQS 的核心方法代码。对比方法实现、内部实验日志、训练好的模型权重和数据集均不包含在本仓库中。

## 方法亮点

- **风险感知目标**：不仅优化平均误差，还显式控制高估风险。
- **数据驱动分位数选择**：不手工固定某个 lower quantile，而是由校准数据自动选择。
- **粗到细风险校准**：先定位安全/不安全边界，再在边界附近进行精细搜索。
- **可解释实验输出**：保存边界搜索过程、fine-grid 候选指标、最终选择的分位数和安全指标。
- **兼容 StarNet 数据格式**：可直接适配处理后的 StarNet 风格吞吐量轨迹。

## 方法概览

<p align="center">
  <img src="assets/figures/method_overview.png" width="760" alt="BG-CFQS method overview">
</p>

BG-CFQS 训练一族 lower-quantile predictors，并在给定风险预算下选择最合适的安全预测分位数：

```text
minimize   MAE(tau)
subject to OverRate(tau) <= epsilon
```

整体流程包括三步：

1. 在搜索区间内训练分位数预测器。
2. 使用 budget-guided boundary search 定位安全/不安全边界。
3. 在边界附近自动生成 fine grid，并选择满足预算且 MAE 最低的候选分位数。

## 安装

```bash
git clone git@github.com:luopeng69131/BG-CFQS-Starlink.git
cd BG-CFQS-Starlink
pip install -r requirements.txt
```

代码整体较轻量，预测骨干使用 XGBoost quantile regression。

## 数据说明

本仓库不重新分发 StarNet 数据集。请从 StarNet 原始项目获取数据：

https://github.com/ConnectedSystemsLab/StarNet

处理后的数据格式请参考 [docs/DATA.md](docs/DATA.md)。简要而言，默认加载器需要一个 pandas pickle 文件，其中包含时间戳、吞吐量、卫星几何信息、卫星标识、候选卫星数量和天气相关特征。

## 快速开始

在处理后的 StarNet 吞吐量数据上训练 BG-CFQS：

```bash
python scripts/train_bgcfqs.py \
  --dataset_path /path/to/dataset_tp_sat.pkl \
  --tag chi_bgcfqs \
  --input_len 75 \
  --output_len 15 \
  --step_len 46
```

评估训练好的模型：

```bash
python scripts/evaluate_bgcfqs.py \
  --dataset_path /path/to/dataset_tp_sat.pkl \
  --model_path runs/chi_bgcfqs/models/task.pkl
```

训练后会生成以下关键文件：

```text
runs/<tag>/models/task.pkl
runs/<tag>/models/boundary_probe_metrics.csv
runs/<tag>/models/fine_candidate_metrics.csv
runs/<tag>/models/bg_cfqs_metrics.csv
runs/<tag>/models/selected_quantiles.csv
```

## 示例结果

在我们的 Starlink 实验中，BG-CFQS 能够在所有评估数据集上满足高估风险预算，并在低吞吐量场景下降低正向误差严重程度。

<p align="center">
  <img src="assets/figures/risk_accuracy_frontier.png" width="760" alt="Risk-accuracy frontier">
</p>

<p align="center">
  <img src="assets/figures/high_risk_severity.png" width="760" alt="High-risk positive-error severity">
</p>

<p align="center">
  <img src="assets/figures/admission_control_improvement.png" width="620" alt="Admission-control improvement">
</p>

## 仓库结构

```text
BG-CFQS-Starlink/
  bg_cfqs/                 # BG-CFQS 核心实现
  scripts/                 # 训练和评估入口
  docs/                    # 数据格式、方法说明和维护说明
  assets/figures/          # README 使用的论文风格图片
  requirements.txt
  CITATION.cff
```

## 引用

```bibtex
@article{xie2026risk,
  title={Risk-Aware Safe Throughput Forecasting for Starlink Networks},
  author={Xie, H and Zhang, C and Luo, P and Zhang, Z and Yang, G and Zhang, X and Soong, B. H.},
  journal={arXiv preprint arXiv:2605.09508},
  year={2026}
}
```

## 致谢

本仓库基于 StarNet 测量数据集开展方法实现。数据获取和预处理背景请参考 StarNet 原始仓库：

https://github.com/ConnectedSystemsLab/StarNet
