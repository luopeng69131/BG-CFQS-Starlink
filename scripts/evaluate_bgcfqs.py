#!/usr/bin/env python3
"""Evaluate a trained BG-CFQS model on the held-out split."""

import argparse
import os
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bg_cfqs.data import get_eval_data_loader, inverse_transform_target
from bg_cfqs.model import SatelliteXGBoostBGCFQS


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained BG-CFQS model.")
    parser.add_argument("--dataset_path", required=True, help="Path to a processed StarNet throughput pickle.")
    parser.add_argument("--model_path", required=True, help="Path to runs/<tag>/models/task.pkl.")
    parser.add_argument("--preprocess_path", default="", help="Defaults to the model directory preprocess.pkl.")
    parser.add_argument("--output_dir", default="", help="Defaults to <model_run>/eval_wo.")
    parser.add_argument("--input_len", type=int, default=75, help="Historical window length.")
    parser.add_argument("--output_len", type=int, default=15, help="Prediction horizon.")
    parser.add_argument("--step_len", type=int, default=46, help="Sliding-window step length.")
    parser.add_argument(
        "--columns_to_exclude",
        nargs="+",
        default=["timestamp", "latency", "throughput"],
        help="Columns excluded from auxiliary features. Throughput is still used as the target/history signal.",
    )
    parser.add_argument("--batchsize", type=int, default=512, help="Compatibility argument; unused by XGBoost.")
    return parser.parse_args()


def mean_positive_error(predictions, targets):
    return float(np.mean(np.maximum(predictions - targets, 0.0)))


def mean_negative_error(predictions, targets):
    return float(np.mean(np.maximum(targets - predictions, 0.0)))


def percentile_positive_error(predictions, targets, percentile=95):
    positive_errors = np.maximum(predictions - targets, 0.0).reshape(-1)
    return float(np.percentile(positive_errors, percentile))


def quantile_tag(quantile):
    label = f"{float(quantile):.4f}".rstrip("0").rstrip(".")
    return "q" + label.replace(".", "p")


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    preprocess_path = Path(args.preprocess_path) if args.preprocess_path else model_path.parent / "preprocess.pkl"
    output_dir = Path(args.output_dir) if args.output_dir else model_path.parents[1] / "eval_wo"
    data_dir = output_dir / "data"
    pic_dir = output_dir / "pics"
    data_dir.mkdir(parents=True, exist_ok=True)
    pic_dir.mkdir(parents=True, exist_ok=True)

    preprocess = joblib.load(preprocess_path)
    eval_loader, _ = get_eval_data_loader(
        args.dataset_path,
        args.input_len,
        args.output_len,
        args.step_len,
        args.batchsize,
        args.columns_to_exclude,
        scalers=preprocess["scalers"],
    )

    model = SatelliteXGBoostBGCFQS.load(model_path)
    predictions = inverse_transform_target(model.predict(eval_loader["X"]), eval_loader["target_scaler"])
    true_values = inverse_transform_target(eval_loader["y"], eval_loader["target_scaler"])
    time_values = eval_loader["output_time"]

    metrics = {
        "anchor_quantile": float(model.anchor_quantile),
        "selected_quantile": float(model.selected_quantile),
        "target_overestimation_rate": float(model.target_overestimation_rate),
        "mae": float(mean_absolute_error(true_values.reshape(-1), predictions.reshape(-1))),
        "rmse": float(np.sqrt(mean_squared_error(true_values.reshape(-1), predictions.reshape(-1)))),
        "overestimation_rate": float(np.mean(predictions > true_values)),
        "mean_positive_error": mean_positive_error(predictions, true_values),
        "p95_positive_error": percentile_positive_error(predictions, true_values, percentile=95),
        "mean_negative_error": mean_negative_error(predictions, true_values),
    }
    pd.DataFrame({"metric": list(metrics.keys()), "value": list(metrics.values())}).to_csv(
        data_dir / "eval_metrics.csv",
        index=False,
    )

    dump = {
        "pred": predictions,
        "gt": true_values,
        "time": time_values,
        "anchor_quantile": np.float32(model.anchor_quantile),
        "selected_quantile": np.float32(model.selected_quantile),
    }
    for quantile, candidate_pred in model.predict_candidates(eval_loader["X"]).items():
        dump[quantile_tag(quantile)] = inverse_transform_target(candidate_pred, eval_loader["target_scaler"])
    np.save(data_dir / "eval_data.npy", dump)

    predictions_flat = predictions.flatten()
    true_flat = true_values.flatten()
    time_flat = time_values.flatten()
    chunk_size = 150
    for chunk_id, start in enumerate(range(0, len(predictions_flat), chunk_size), start=1):
        end = min(start + chunk_size, len(predictions_flat))
        mae = mean_absolute_error(true_flat[start:end], predictions_flat[start:end])
        plt.figure(figsize=(15, 5))
        plt.plot(time_flat[start:end], true_flat[start:end], label="True throughput", color="tab:blue")
        plt.plot(
            time_flat[start:end],
            predictions_flat[start:end],
            label=f"BG-CFQS {quantile_tag(model.selected_quantile).upper()}",
            color="tab:red",
        )
        plt.xlabel("Time (s)")
        plt.ylabel("Throughput")
        plt.legend()
        plt.title(f"BG-CFQS predictions, chunk {chunk_id}, MAE={mae:.4f}")
        plt.tight_layout()
        plt.savefig(pic_dir / f"predictions_chunk_{chunk_id}.png", dpi=200)
        plt.close()

    print(pd.DataFrame({"metric": list(metrics.keys()), "value": list(metrics.values())}).to_string(index=False))
    print(f"Saved evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
