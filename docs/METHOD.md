# Method Summary

BG-CFQS formulates Starlink throughput prediction as a risk-budgeted safe forecasting problem. Instead of returning a point forecast that optimizes symmetric error, it learns lower-quantile predictors and selects the quantile level that satisfies an application-specified overestimation budget.

## Objective

For a historical window `X_t`, the model predicts the future throughput sequence over horizon `H`. Overestimation is treated as the unsafe error direction because predicted throughput above the actually available throughput may lead to over-admission or unsafe resource allocation.

BG-CFQS selects a quantile level by solving the constrained problem:

```text
minimize   MAE(tau)
subject to OverRate(tau) <= epsilon
```

where `epsilon` is the target overestimation budget.

## Pipeline

1. **Quantile family modeling** trains XGBoost lower-quantile predictors over a search interval.
2. **Budget-guided boundary search** locates the largest safe quantile region under the overestimation budget.
3. **Boundary refinement** automatically creates a fine candidate grid near the boundary and chooses the feasible candidate with the lowest validation MAE.

The selected quantile is therefore not manually fixed. It is calibrated from data under the prescribed risk budget.

## Main Outputs

Each training run saves:

| File | Description |
| --- | --- |
| `models/task.pkl` | Trained BG-CFQS model. |
| `models/preprocess.pkl` | Scalers, feature names, and selected search metadata. |
| `models/boundary_probe_metrics.csv` | Quantiles evaluated during boundary search. |
| `models/fine_candidate_metrics.csv` | Fine-grid candidate metrics. |
| `models/bg_cfqs_metrics.csv` | Selected quantile and validation safety metrics. |
| `models/selected_quantiles.csv` | Compact summary of boundary and final selected quantile. |
