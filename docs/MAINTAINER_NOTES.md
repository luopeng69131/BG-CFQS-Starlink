# Maintainer Notes

This repository is the public, method-focused version of the Starlink safe throughput forecasting project. It intentionally excludes experimental logs, datasets, trained model checkpoints, baseline implementations, and local workspace metadata.

## What Is Kept

- `bg_cfqs/model.py`: XGBoost quantile family and BG-CFQS model wrapper.
- `bg_cfqs/data.py`: StarNet-style sequence loader and preprocessing.
- `bg_cfqs/trainer.py`: budget-guided boundary search, fine refinement, candidate selection, and run artifact saving.
- `scripts/train_bgcfqs.py`: public training entry point.
- `scripts/evaluate_bgcfqs.py`: public evaluation entry point.
- `docs/DATA.md`: expected data schema and StarNet source link.
- `docs/METHOD.md`: compact method description.

## What Is Not Kept

- Baselines such as T3P/XGBoost point, DLinear, StarNet, PatchTST, TimesNet, and iTransformer.
- Raw or processed StarNet datasets.
- `runs/`, `summary/`, `.pkl`, `.npy`, and trained model artifacts.
- Paper LaTeX source and internal experimental notes.

## Maintenance Scope

Use this public repository for demonstration, citation, and external reproducibility around BG-CFQS only. Do not add raw data, generated experiment outputs, trained checkpoints, reviewer drafts, or machine-specific paths.
