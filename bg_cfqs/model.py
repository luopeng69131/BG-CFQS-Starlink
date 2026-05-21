import joblib
import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor


def _build_quantile_model(
    quantile,
    n_estimators,
    max_depth,
    learning_rate,
    subsample,
    colsample_bytree,
    reg_lambda,
    min_child_weight,
    gamma,
    random_state,
    n_jobs,
):
    return MultiOutputRegressor(
        XGBRegressor(
            objective='reg:quantileerror',
            quantile_alpha=float(quantile),
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            min_child_weight=min_child_weight,
            gamma=gamma,
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method='hist',
            verbosity=0,
        )
    )


def _mean_feature_importances(model):
    if not hasattr(model, 'estimators_'):
        raise ValueError('The XGBoost expert has not been fitted yet.')

    importances = []
    for estimator in model.estimators_:
        if hasattr(estimator, 'feature_importances_'):
            importances.append(estimator.feature_importances_)

    if not importances:
        raise ValueError('The wrapped XGBoost estimators do not expose feature importances.')

    return np.mean(np.vstack(importances), axis=0)


def _normalize_quantiles(values, round_digits=4):
    return tuple(sorted({float(np.round(v, round_digits)) for v in values}))


def count_parameters(model):
    print('------------------\n Model Parameters\n------------------')
    print('BG-CFQS XGBoost performs budget-guided boundary search, then refines within the detected interval.')
    print(f'Search interval: [{getattr(model, "tau_min", "unknown")}, {getattr(model, "tau_max", "unknown")}]')
    print(f'Coarse tolerance: {getattr(model, "coarse_tolerance", "unknown")}')
    print(f'Fine grid points: {getattr(model, "fine_grid_points", "unknown")}')
    print(f'Target overrate: {getattr(model, "target_overestimation_rate", "unknown")}')
    print(f'Anchor quantile: {getattr(model, "anchor_quantile", "unknown")}')
    print(f'Final selected quantile: {getattr(model, "selected_quantile", "unknown")}')
    print(f'Trained quantiles: {getattr(model, "trained_quantiles", [])}')
    total_estimators = 0
    if getattr(model, 'models', None):
        for quantile in model.trained_quantiles:
            expert = model.models[float(quantile)]
            if hasattr(expert, 'estimators_'):
                total_estimators += len(expert.estimators_)
    print(f'Total number of expert estimators: {total_estimators}')


class SatelliteXGBoostBGCFQS:
    def __init__(
        self,
        seq_len,
        hidden_size,
        num_layers,
        output_len,
        feature_size,
        device,
        positional_scale=200,
        teacher_forcing_ratio=0.3,
        n_fea_expanded=4,
        dropout=0.5,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=1.0,
        gamma=0.0,
        random_state=42,
        n_jobs=-1,
        tau_min=0.15,
        tau_max=0.40,
        coarse_tolerance=0.05,
        fine_grid_points=5,
        target_overestimation_rate=0.35,
        budget_penalty_lambda=200.0,
        max_boundary_iterations=8,
        quantile_round_digits=4,
    ):
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_len = output_len
        self.feature_size = feature_size
        self.device = device
        self.positional_scale = positional_scale
        self.teacher_forcing_ratio = teacher_forcing_ratio
        self.n_fea_expanded = n_fea_expanded
        self.dropout = dropout

        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.coarse_tolerance = float(coarse_tolerance)
        self.fine_grid_points = int(fine_grid_points)
        self.target_overestimation_rate = float(target_overestimation_rate)
        self.budget_penalty_lambda = float(budget_penalty_lambda)
        self.max_boundary_iterations = int(max_boundary_iterations)
        self.quantile_round_digits = int(quantile_round_digits)

        self.model_params = {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'subsample': subsample,
            'colsample_bytree': colsample_bytree,
            'reg_lambda': reg_lambda,
            'min_child_weight': min_child_weight,
            'gamma': gamma,
            'random_state': random_state,
            'n_jobs': n_jobs,
        }

        self.models = {}
        self.anchor_quantile = None
        self.selected_quantile = None
        self.search_interval = (self._round_quantile(self.tau_min), self._round_quantile(self.tau_max))
        self.fine_quantiles = tuple()

    def _round_quantile(self, value):
        return float(np.round(float(value), self.quantile_round_digits))

    @property
    def initial_quantiles(self):
        return _normalize_quantiles((self.tau_min, self.tau_max), self.quantile_round_digits)

    @property
    def trained_quantiles(self):
        trained = []
        for quantile, expert in self.models.items():
            if hasattr(expert, 'estimators_'):
                trained.append(float(quantile))
        return tuple(sorted(trained))

    def _ensure_model(self, quantile):
        quantile = self._round_quantile(quantile)
        if quantile not in self.models:
            self.models[quantile] = _build_quantile_model(
                quantile=quantile,
                **self.model_params,
            )
        return self.models[quantile]

    def fit_quantiles(self, X, y, quantiles):
        for quantile in _normalize_quantiles(quantiles, self.quantile_round_digits):
            expert = self._ensure_model(quantile)
            if hasattr(expert, 'estimators_'):
                continue
            expert.fit(X, y)
        return self

    def fit(self, X, y):
        return self.fit_quantiles(X, y, self.initial_quantiles)

    def predict_candidates(self, X, quantiles=None):
        if quantiles is None:
            quantiles = self.trained_quantiles

        predictions = {}
        for quantile in _normalize_quantiles(quantiles, self.quantile_round_digits):
            expert = self.models.get(quantile)
            if expert is None or not hasattr(expert, 'estimators_'):
                raise ValueError(f'Quantile expert {quantile} has not been trained yet.')
            predictions[quantile] = expert.predict(X).astype(np.float32)
        return predictions

    def midpoint(self, lower_quantile, upper_quantile):
        return self._round_quantile((float(lower_quantile) + float(upper_quantile)) / 2.0)

    def build_fine_grid(self, lower_quantile, upper_quantile):
        lower_quantile = self._round_quantile(lower_quantile)
        upper_quantile = self._round_quantile(upper_quantile)
        if np.isclose(lower_quantile, upper_quantile):
            fine_quantiles = (lower_quantile,)
        else:
            fine_quantiles = tuple(
                self._round_quantile(q)
                for q in np.linspace(lower_quantile, upper_quantile, self.fine_grid_points)
            )
        self.fine_quantiles = _normalize_quantiles(fine_quantiles, self.quantile_round_digits)
        self.search_interval = (lower_quantile, upper_quantile)
        return self.fine_quantiles

    def set_anchor_quantile(self, quantile):
        self.anchor_quantile = self._round_quantile(quantile)
        return self

    def set_active_quantile(self, quantile):
        quantile = self._round_quantile(quantile)
        if quantile not in self.models:
            raise ValueError(f'Quantile {quantile} is not among the trained candidates: {sorted(self.models.keys())}.')
        self.selected_quantile = quantile
        return self

    def predict(self, X):
        if self.selected_quantile is None:
            raise ValueError('The final selected quantile has not been set yet.')
        expert = self.models.get(float(self.selected_quantile))
        if expert is None or not hasattr(expert, 'estimators_'):
            raise ValueError('The selected XGBoost quantile expert has not been fitted yet.')
        return expert.predict(X).astype(np.float32)

    def save(self, model_path):
        joblib.dump(self, model_path)

    @classmethod
    def load(cls, model_path):
        return joblib.load(model_path)

    @property
    def feature_importances_(self):
        if self.selected_quantile is None:
            raise ValueError('The final selected quantile has not been set yet.')
        expert = self.models.get(float(self.selected_quantile))
        if expert is None:
            raise ValueError('The selected quantile is not available in the BG-CFQS model.')
        return _mean_feature_importances(expert)

    @property
    def expert_feature_importances_(self):
        return {
            float(quantile): _mean_feature_importances(expert)
            for quantile, expert in self.models.items()
            if hasattr(expert, 'estimators_')
        }
