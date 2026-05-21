# BG-CFQS-Starlink

**Risk-aware safe throughput forecasting for Starlink networks.**

<p align="center">
  <a href="https://arxiv.org/abs/2605.09508"><img src="https://img.shields.io/badge/arXiv-2605.09508-b31b1b.svg" alt="arXiv"></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Backbone-XGBoost-2ca25f.svg" alt="XGBoost">
  <img src="https://img.shields.io/badge/Task-Safe%20Throughput%20Forecasting-6a5acd.svg" alt="Safe throughput forecasting">
</p>

BG-CFQS implements **Budget-Guided Coarse-to-Fine Quantile Selection**, the method introduced in:

> **Risk-Aware Safe Throughput Forecasting for Starlink Networks**  
> H. Xie, C. Zhang, P. Luo, Z. Zhang, G. Yang, X. Zhang, and B. H. Soong  
> *arXiv preprint arXiv:2605.09508*, 2026.

<p align="center">
  <img src="assets/figures/method_overview.png" width="760" alt="BG-CFQS method overview">
</p>

## Why This Repository?

Short-term Starlink throughput forecasts are often used by downstream resource-management logic. A low-MAE point forecast can still be unsafe if it frequently predicts more throughput than the network can actually deliver. BG-CFQS reframes throughput prediction as **risk-budgeted safe forecasting**: keep overestimation risk under a prescribed budget while preserving as much accuracy as possible.

This public repository contains the core BG-CFQS implementation only. Baseline implementations, internal experiment logs, trained checkpoints, and datasets are intentionally excluded.

## Highlights

- **Risk-aware objective**: optimizes under an explicit overestimation budget rather than accuracy alone.
- **Data-driven quantile selection**: avoids manually fixing a lower quantile.
- **Coarse-to-fine calibration**: first locates the risk boundary, then refines candidates near the boundary.
- **Transparent artifacts**: saves boundary probes, fine-grid metrics, selected quantile, and safety metrics for inspection.
- **StarNet-compatible data loader**: works with processed StarNet-style throughput traces.

## Method at a Glance

BG-CFQS trains a family of lower-quantile predictors and selects the safest useful quantile:

```text
minimize   MAE(tau)
subject to OverRate(tau) <= epsilon
```

The pipeline has three stages:

1. Train quantile predictors over a search interval.
2. Use budget-guided boundary search to locate the safe/unsafe transition.
3. Refine around the boundary and select the lowest-MAE feasible quantile.

## Installation

```bash
git clone git@github.com:luopeng69131/BG-CFQS-Starlink.git
cd BG-CFQS-Starlink
pip install -r requirements.txt
```

The code is lightweight and uses XGBoost quantile regression as the forecasting backbone.

## Data

The datasets are not redistributed in this repository. Please obtain the original StarNet measurements from:

https://github.com/ConnectedSystemsLab/StarNet

The expected processed-data schema is documented in [docs/DATA.md](docs/DATA.md). In short, the loader expects a pandas pickle with timestamped throughput, satellite geometry, satellite identity, candidate count, and weather-related columns.

## Quick Start

Train BG-CFQS on a processed StarNet throughput pickle:

```bash
python scripts/train_bgcfqs.py \
  --dataset_path /path/to/dataset_tp_sat.pkl \
  --tag chi_bgcfqs \
  --input_len 75 \
  --output_len 15 \
  --step_len 46
```

Evaluate the trained model:

```bash
python scripts/evaluate_bgcfqs.py \
  --dataset_path /path/to/dataset_tp_sat.pkl \
  --model_path runs/chi_bgcfqs/models/task.pkl
```

Training outputs include:

```text
runs/<tag>/models/task.pkl
runs/<tag>/models/boundary_probe_metrics.csv
runs/<tag>/models/fine_candidate_metrics.csv
runs/<tag>/models/bg_cfqs_metrics.csv
runs/<tag>/models/selected_quantiles.csv
```

## Example Results

In our Starlink experiments, BG-CFQS satisfies the overestimation-risk budget across all evaluated datasets while reducing positive-error severity in low-throughput regimes.

<p align="center">
  <img src="assets/figures/risk_accuracy_frontier.png" width="760" alt="Risk-accuracy frontier">
</p>

<p align="center">
  <img src="assets/figures/high_risk_severity.png" width="760" alt="High-risk positive-error severity">
</p>

<p align="center">
  <img src="assets/figures/admission_control_improvement.png" width="620" alt="Admission-control improvement">
</p>

## Repository Layout

```text
BG-CFQS-Starlink/
  bg_cfqs/                 # Core BG-CFQS package
  scripts/                 # Training and evaluation entry points
  docs/                    # Data schema, method notes, maintainer notes
  assets/figures/          # Paper-style figures for README
  requirements.txt
  CITATION.cff
```

## Citation

```bibtex
@article{xie2026risk,
  title={Risk-Aware Safe Throughput Forecasting for Starlink Networks},
  author={Xie, H and Zhang, C and Luo, P and Zhang, Z and Yang, G and Zhang, X and Soong, B. H.},
  journal={arXiv preprint arXiv:2605.09508},
  year={2026}
}
```

## Acknowledgement

This repository builds on the StarNet measurement dataset. Please refer to the original StarNet repository for dataset access and preprocessing context:

https://github.com/ConnectedSystemsLab/StarNet
