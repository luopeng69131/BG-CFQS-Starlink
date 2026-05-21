#!/usr/bin/env python3
"""Train BG-CFQS on a processed StarNet throughput dataset."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bg_cfqs.data import get_data_loader
from bg_cfqs.model import SatelliteXGBoostBGCFQS, count_parameters
from bg_cfqs.trainer import train_test


def parse_args():
    parser = argparse.ArgumentParser(description="Train Budget-Guided Coarse-to-Fine Quantile Selection.")
    parser.add_argument("--dataset_path", required=True, help="Path to a processed StarNet throughput pickle.")
    parser.add_argument("--output_dir", default="runs", help="Directory where runs are saved.")
    parser.add_argument("--tag", default="", help="Run tag. Defaults to a timestamp.")
    parser.add_argument("--input_len", type=int, default=75, help="Historical window length.")
    parser.add_argument("--output_len", type=int, default=15, help="Prediction horizon.")
    parser.add_argument("--step_len", type=int, default=46, help="Sliding-window step length.")
    parser.add_argument("--batchsize", type=int, default=512, help="Compatibility argument; unused by XGBoost.")
    parser.add_argument(
        "--columns_to_exclude",
        nargs="+",
        default=["timestamp", "latency", "throughput"],
        help="Columns excluded from auxiliary features. Throughput is still used as the target/history signal.",
    )
    parser.add_argument("--tau_min", type=float, default=0.15, help="Lower end of the quantile search interval.")
    parser.add_argument("--tau_max", type=float, default=0.40, help="Upper end of the quantile search interval.")
    parser.add_argument("--coarse_tolerance", type=float, default=0.05, help="Boundary-search stopping tolerance.")
    parser.add_argument("--fine_grid_points", type=int, default=5, help="Number of fine candidates near the boundary.")
    parser.add_argument(
        "--target_overestimation_rate",
        type=float,
        default=0.35,
        help="Application risk budget for overestimation rate.",
    )
    parser.add_argument("--budget_penalty_lambda", type=float, default=200.0, help="Penalty used when no candidate is feasible.")
    parser.add_argument("--max_boundary_iterations", type=int, default=8, help="Maximum boundary-search iterations.")
    parser.add_argument("--n_estimators", type=int, default=300)
    parser.add_argument("--max_depth", type=int, default=6)
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample_bytree", type=float, default=0.8)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--n_jobs", type=int, default=-1)
    return parser.parse_args()


def main():
    args = parse_args()
    run_tag = args.tag or datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir = Path(args.output_dir) / run_tag
    for subdir in ("models", "pics", "data"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, feature_size, _ = get_data_loader(
        args.dataset_path,
        args.input_len,
        args.output_len,
        args.step_len,
        args.batchsize,
        args.columns_to_exclude,
        shuffle=False,
    )

    model = SatelliteXGBoostBGCFQS(
        seq_len=args.input_len,
        hidden_size=0,
        num_layers=0,
        output_len=args.output_len,
        feature_size=feature_size,
        device="cpu",
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        tau_min=args.tau_min,
        tau_max=args.tau_max,
        coarse_tolerance=args.coarse_tolerance,
        fine_grid_points=args.fine_grid_points,
        target_overestimation_rate=args.target_overestimation_rate,
        budget_penalty_lambda=args.budget_penalty_lambda,
        max_boundary_iterations=args.max_boundary_iterations,
    )

    count_parameters(model)
    train_test(model, train_loader, val_loader, device="cpu", optimizer=None, folder_path=str(run_dir), n_epochs=1)
    print(f"Saved BG-CFQS run to {run_dir.resolve()}")


if __name__ == "__main__":
    main()
