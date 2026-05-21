import logging
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .data import (
    inverse_transform_target,
    plot_and_save_losses,
    save_best_model,
    save_feature_importance,
    visualize_predictions,
)


def mean_positive_error(predictions, targets):
    return float(np.mean(np.maximum(predictions - targets, 0.0)))


def mean_negative_error(predictions, targets):
    return float(np.mean(np.maximum(targets - predictions, 0.0)))


def percentile_positive_error(predictions, targets, percentile=95):
    positive_errors = np.maximum(predictions - targets, 0.0).reshape(-1)
    return float(np.percentile(positive_errors, percentile))


def pinball_loss(y_true, y_pred, quantile):
    error = y_true - y_pred
    return float(np.mean(np.maximum(quantile * error, (quantile - 1.0) * error)))


def _quantile_tag(quantile):
    label = f'{float(quantile):.4f}'.rstrip('0').rstrip('.')
    return 'q' + label.replace('.', 'p')


def _metric_row(quantile, train_pred, train_true, val_pred, val_true):
    return {
        'quantile': float(quantile),
        'train_mae': float(mean_absolute_error(train_true.reshape(-1), train_pred.reshape(-1))),
        'train_rmse': float(np.sqrt(mean_squared_error(train_true.reshape(-1), train_pred.reshape(-1)))),
        'train_pinball': pinball_loss(train_true, train_pred, quantile),
        'val_mae': float(mean_absolute_error(val_true.reshape(-1), val_pred.reshape(-1))),
        'val_rmse': float(np.sqrt(mean_squared_error(val_true.reshape(-1), val_pred.reshape(-1)))),
        'val_pinball': pinball_loss(val_true, val_pred, quantile),
        'val_overestimation_rate': float(np.mean(val_pred > val_true)),
        'val_mean_positive_error': mean_positive_error(val_pred, val_true),
        'val_p95_positive_error': percentile_positive_error(val_pred, val_true, percentile=95),
        'val_mean_negative_error': mean_negative_error(val_pred, val_true),
    }


def _build_metric_frame(quantiles, train_pred_real, train_y_real, val_pred_real, val_y_real):
    rows = []
    for quantile in quantiles:
        rows.append(
            _metric_row(
                quantile=quantile,
                train_pred=train_pred_real[quantile],
                train_true=train_y_real,
                val_pred=val_pred_real[quantile],
                val_true=val_y_real,
            )
        )
    return pd.DataFrame(rows).sort_values(by='quantile').reset_index(drop=True)


def _get_or_predict_real(model, X, target_scaler, quantiles, cache):
    missing = [q for q in quantiles if q not in cache]
    if missing:
        predictions = model.predict_candidates(X, missing)
        for quantile, pred in predictions.items():
            cache[quantile] = inverse_transform_target(pred, target_scaler)
    return cache


def _search_boundary(metric_store, target_overestimation_rate, lower_quantile, upper_quantile):
    lower_overrate = metric_store[lower_quantile]['val_overestimation_rate']
    upper_overrate = metric_store[upper_quantile]['val_overestimation_rate']

    if upper_overrate <= target_overestimation_rate:
        return {
            'lower': upper_quantile,
            'upper': upper_quantile,
            'anchor': upper_quantile,
            'boundary_mode': 'all_safe',
            'boundary_reason': 'upper_endpoint_safe_under_budget',
        }

    if lower_overrate > target_overestimation_rate:
        return {
            'lower': lower_quantile,
            'upper': lower_quantile,
            'anchor': lower_quantile,
            'boundary_mode': 'all_unsafe',
            'boundary_reason': 'lower_endpoint_exceeds_budget',
        }

    return {
        'lower': lower_quantile,
        'upper': upper_quantile,
        'anchor': lower_quantile,
        'boundary_mode': 'budget_boundary',
        'boundary_reason': 'safe_to_unsafe_boundary_interval',
    }


def _select_fine_quantile(metric_frame, target_overestimation_rate, budget_penalty_lambda):
    working = metric_frame.copy()
    working['budget_excess'] = np.maximum(working['val_overestimation_rate'] - target_overestimation_rate, 0.0)
    working['penalized_objective'] = working['val_mae'] + budget_penalty_lambda * working['budget_excess']

    feasible = working[working['budget_excess'] <= 0.0].copy()
    if not feasible.empty:
        feasible = feasible.sort_values(
            by=['val_mae', 'val_mean_positive_error', 'val_p95_positive_error', 'quantile'],
            ascending=[True, True, True, True],
        )
        selected = feasible.iloc[0]
        selection_reason = 'lowest_val_mae_under_overrate_budget'
    else:
        fallback = working.sort_values(
            by=['penalized_objective', 'val_overestimation_rate', 'val_mae', 'quantile'],
            ascending=[True, True, True, True],
        )
        selected = fallback.iloc[0]
        selection_reason = 'lowest_penalized_objective_when_budget_violated'

    return float(selected['quantile']), selection_reason, working


def _save_candidate_feature_importances(feature_names, expert_feature_importances, folder_path):
    os.makedirs(folder_path + '/models/candidate_importance', exist_ok=True)
    stacked = []

    for quantile, importances in expert_feature_importances.items():
        tag = _quantile_tag(quantile)
        candidate_dir = folder_path + f'/models/candidate_importance/{tag}'
        os.makedirs(candidate_dir + '/models', exist_ok=True)
        save_feature_importance(feature_names, importances, candidate_dir)

        feature_frame = pd.DataFrame(
            {
                'feature': feature_names,
                'importance': importances,
                'quantile': tag,
            }
        )
        stacked.append(feature_frame)

    if stacked:
        pd.concat(stacked, ignore_index=True).to_csv(
            folder_path + '/models/candidate_feature_importances.csv',
            index=False,
        )


def train_test(model, train_loader, val_loader, device, optimizer, folder_path, n_epochs=100000):
    del device
    del optimizer
    del n_epochs

    logging.basicConfig(
        filename=f'{folder_path}/training.log',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        force=True,
    )
    logger = logging.getLogger()

    print('Start training...')
    best_val_mae = float('inf')

    fit_start_time = time.time()
    target_scaler = train_loader['target_scaler']
    train_y_real = inverse_transform_target(train_loader['y'], target_scaler)
    val_y_real = inverse_transform_target(val_loader['y'], target_scaler)

    train_pred_real = {}
    val_pred_real = {}
    metric_store = {}
    trace_rows = []

    def evaluate_quantiles(quantiles, stage):
        nonlocal train_pred_real, val_pred_real, metric_store, trace_rows
        model.fit_quantiles(train_loader['X'], train_loader['y'], quantiles)
        train_pred_real = _get_or_predict_real(model, train_loader['X'], target_scaler, quantiles, train_pred_real)
        val_pred_real = _get_or_predict_real(model, val_loader['X'], target_scaler, quantiles, val_pred_real)
        metric_frame = _build_metric_frame(quantiles, train_pred_real, train_y_real, val_pred_real, val_y_real)
        for row in metric_frame.to_dict('records'):
            row['stage'] = stage
            metric_store[float(row['quantile'])] = row
            trace_rows.append(row)
        return metric_frame

    lower_tau, upper_tau = model.initial_quantiles
    evaluate_quantiles((lower_tau, upper_tau), stage='boundary_init')

    boundary_iterations = 0
    if (
        metric_store[lower_tau]['val_overestimation_rate'] <= model.target_overestimation_rate
        and metric_store[upper_tau]['val_overestimation_rate'] > model.target_overestimation_rate
    ):
        while (
            (upper_tau - lower_tau) > model.coarse_tolerance
            and boundary_iterations < model.max_boundary_iterations
        ):
            midpoint = model.midpoint(lower_tau, upper_tau)
            if np.isclose(midpoint, lower_tau) or np.isclose(midpoint, upper_tau):
                break
            evaluate_quantiles((midpoint,), stage=f'boundary_iter_{boundary_iterations + 1}')
            if metric_store[midpoint]['val_overestimation_rate'] <= model.target_overestimation_rate:
                lower_tau = midpoint
            else:
                upper_tau = midpoint
            boundary_iterations += 1

    boundary_result = _search_boundary(
        metric_store,
        target_overestimation_rate=model.target_overestimation_rate,
        lower_quantile=lower_tau,
        upper_quantile=upper_tau,
    )
    lower_boundary = boundary_result['lower']
    upper_boundary = boundary_result['upper']
    boundary_mode = boundary_result['boundary_mode']
    boundary_reason = boundary_result['boundary_reason']
    model.set_anchor_quantile(boundary_result['anchor'])

    boundary_probe_metrics = (
        pd.DataFrame(trace_rows)
        .drop_duplicates(subset=['quantile'], keep='last')
        .sort_values(by='quantile')
        .reset_index(drop=True)
    )
    boundary_probe_metrics.to_csv(folder_path + '/models/boundary_probe_metrics.csv', index=False)

    fine_quantiles = model.build_fine_grid(lower_boundary, upper_boundary)
    evaluate_quantiles(fine_quantiles, stage='fine_refinement')
    fine_metrics = _build_metric_frame(fine_quantiles, train_pred_real, train_y_real, val_pred_real, val_y_real)
    selected_quantile, fine_selection_reason, fine_metrics_with_objective = _select_fine_quantile(
        fine_metrics,
        target_overestimation_rate=model.target_overestimation_rate,
        budget_penalty_lambda=model.budget_penalty_lambda,
    )
    fine_metrics_with_objective.to_csv(folder_path + '/models/fine_candidate_metrics.csv', index=False)
    model.set_active_quantile(selected_quantile)

    infer_start_time = time.time()
    selected_train_pred_scaled = model.predict_candidates(train_loader['X'], (selected_quantile,))[selected_quantile]
    selected_val_pred_scaled = model.predict_candidates(val_loader['X'], (selected_quantile,))[selected_quantile]
    infer_end_time = time.time()
    fit_end_time = time.time()

    selected_train_pred_real = train_pred_real[selected_quantile]
    selected_val_pred_real = val_pred_real[selected_quantile]

    train_loss = float(np.mean((selected_train_pred_scaled - train_loader['y']) ** 2))
    val_loss = float(np.mean((selected_val_pred_scaled - val_loader['y']) ** 2))
    train_mae = float(mean_absolute_error(train_y_real.reshape(-1), selected_train_pred_real.reshape(-1)))
    val_mae = float(mean_absolute_error(val_y_real.reshape(-1), selected_val_pred_real.reshape(-1)))
    val_rmse = float(np.sqrt(mean_squared_error(val_y_real.reshape(-1), selected_val_pred_real.reshape(-1))))
    mae_all = np.mean(np.abs(selected_val_pred_real - val_y_real), axis=1)

    best_val_mae = save_best_model(
        model,
        best_val_mae,
        val_mae,
        folder_path,
        mae_all,
        model_name='task',
    )

    preprocess_payload = {
        'feature_names': train_loader['feature_names'],
        'target_scaler': train_loader['target_scaler'],
        'scalers': train_loader['scalers'],
        'tau_min': float(model.tau_min),
        'tau_max': float(model.tau_max),
        'coarse_tolerance': float(model.coarse_tolerance),
        'fine_grid_points': int(model.fine_grid_points),
        'target_overestimation_rate': float(model.target_overestimation_rate),
        'budget_penalty_lambda': float(model.budget_penalty_lambda),
        'max_boundary_iterations': int(model.max_boundary_iterations),
        'trained_quantiles': list(model.trained_quantiles),
        'anchor_quantile': float(model.anchor_quantile),
        'selected_quantile': float(model.selected_quantile),
        'boundary_mode': boundary_mode,
        'boundary_reason': boundary_reason,
        'fine_selection_reason': fine_selection_reason,
        'boundary_lower': float(lower_boundary),
        'boundary_upper': float(upper_boundary),
        'fine_quantiles': list(model.fine_quantiles),
        'boundary_iterations': int(boundary_iterations),
    }
    joblib.dump(preprocess_payload, folder_path + '/models/preprocess.pkl')

    selected_metrics = {
        'anchor_quantile': float(model.anchor_quantile),
        'selected_quantile': float(model.selected_quantile),
        'tau_min': float(model.tau_min),
        'tau_max': float(model.tau_max),
        'coarse_tolerance': float(model.coarse_tolerance),
        'fine_grid_points': int(model.fine_grid_points),
        'target_overestimation_rate': float(model.target_overestimation_rate),
        'budget_penalty_lambda': float(model.budget_penalty_lambda),
        'boundary_mode': boundary_mode,
        'boundary_reason': boundary_reason,
        'fine_selection_reason': fine_selection_reason,
        'boundary_lower': float(lower_boundary),
        'boundary_upper': float(upper_boundary),
        'boundary_iterations': int(boundary_iterations),
        'train_pinball': pinball_loss(train_y_real, selected_train_pred_real, model.selected_quantile),
        'val_pinball': pinball_loss(val_y_real, selected_val_pred_real, model.selected_quantile),
        'val_overestimation_rate': float(np.mean(selected_val_pred_real > val_y_real)),
        'val_mean_positive_error': mean_positive_error(selected_val_pred_real, val_y_real),
        'val_p95_positive_error': percentile_positive_error(selected_val_pred_real, val_y_real, percentile=95),
        'val_mean_negative_error': mean_negative_error(selected_val_pred_real, val_y_real),
    }
    pd.DataFrame({'metric': list(selected_metrics.keys()), 'value': list(selected_metrics.values())}).to_csv(
        folder_path + '/models/bg_cfqs_metrics.csv',
        index=False,
    )
    pd.DataFrame(
        [
            {
                'anchor_quantile': float(model.anchor_quantile),
                'selected_quantile': float(model.selected_quantile),
                'target_overestimation_rate': float(model.target_overestimation_rate),
                'boundary_mode': boundary_mode,
                'boundary_reason': boundary_reason,
                'fine_selection_reason': fine_selection_reason,
                'boundary_lower': float(lower_boundary),
                'boundary_upper': float(upper_boundary),
                'boundary_iterations': int(boundary_iterations),
            }
        ]
    ).to_csv(folder_path + '/models/selected_quantiles.csv', index=False)

    time_all = np.array([fit_end_time - fit_start_time, infer_end_time - infer_start_time], dtype=np.float32)
    np.save(folder_path + '/time.npy', time_all)

    prediction_dump = {
        'pred': selected_val_pred_real,
        'gt': val_y_real,
        'anchor_quantile': np.float32(model.anchor_quantile),
        'selected_quantile': np.float32(model.selected_quantile),
        'target_overestimation_rate': np.float32(model.target_overestimation_rate),
        'boundary_lower': np.float32(lower_boundary),
        'boundary_upper': np.float32(upper_boundary),
    }
    for quantile in model.trained_quantiles:
        prediction_dump[_quantile_tag(quantile)] = val_pred_real[quantile]
    np.save(folder_path + '/models/val_predictions.npy', prediction_dump)

    plot_and_save_losses(1, [train_loss], [val_loss], [val_mae], folder_path)
    save_feature_importance(train_loader['feature_names'], model.feature_importances_, folder_path)
    _save_candidate_feature_importances(
        train_loader['feature_names'],
        model.expert_feature_importances_,
        folder_path,
    )

    if len(val_loader['input_tp']) > 0:
        input_tp_real = inverse_transform_target(val_loader['input_tp'][0], target_scaler)
        visualize_predictions(0, input_tp_real, val_y_real[0], selected_val_pred_real[0], folder_path=folder_path)

    anchor_tag = _quantile_tag(model.anchor_quantile)
    selected_tag = _quantile_tag(model.selected_quantile)
    sentence = (
        f'Fit Time: {fit_end_time - fit_start_time:.4f}s, '
        f'Inference Time: {infer_end_time - infer_start_time:.4f}s, '
        f'Train Loss: {train_loss:.4f}, Train {selected_tag.upper()} MAE: {train_mae:.4f}, '
        f'Validation Loss: {val_loss:.4f}, Validation {selected_tag.upper()} MAE: {val_mae:.4f}, '
        f'Validation {selected_tag.upper()} RMSE: {val_rmse:.4f} || '
        f'Boundary Search [{lower_boundary:.4f}, {upper_boundary:.4f}] ({boundary_mode}) -> '
        f'Anchor {anchor_tag.upper()} ({boundary_reason}) -> '
        f'Final {selected_tag.upper()} ({fine_selection_reason})'
    )
    risk_sentence = (
        f'OverRate({selected_tag.upper()}): {selected_metrics["val_overestimation_rate"]:.4f}, '
        f'MPE({selected_tag.upper()}): {selected_metrics["val_mean_positive_error"]:.4f}, '
        f'P95+Err({selected_tag.upper()}): {selected_metrics["val_p95_positive_error"]:.4f}, '
        f'MNE({selected_tag.upper()}): {selected_metrics["val_mean_negative_error"]:.4f}'
    )
    stage_sentence = (
        f'Fine grid generated automatically from boundary interval '
        f'[{lower_boundary:.4f}, {upper_boundary:.4f}]: {tuple(model.fine_quantiles)}'
    )
    logger.info(sentence)
    logger.info(risk_sentence)
    logger.info(stage_sentence)
    print(sentence)
    print(risk_sentence)
    print(stage_sentence)
    return best_val_mae
