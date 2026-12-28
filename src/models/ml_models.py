"""Classical machine-learning comparison models.

The five core comparison methods required by the assignment are:

1. moving average (textbook time-series baseline, in ``baselines.py``);
2. Holt-Winters (textbook exponential smoothing, in ``baselines.py``);
3. ARIMA (textbook Box-Jenkins baseline, in ``baselines.py``);
4. multiple linear regression;
5. random forest.

XGBoost is added as a sixth, stronger tabular reference so that the report can
separate "the ANN beats the textbook methods" from "the ANN beats every
machine-learning model".
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

try:  # XGBoost is optional; the pipeline still runs without it.
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except Exception:  # pragma: no cover
    XGBRegressor = None  # type: ignore
    HAS_XGBOOST = False


def fit_linear_regression(X_train: np.ndarray, y_train: np.ndarray):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def fit_random_forest_fixed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
):
    """A fast, reproducible random-forest reference.

    A full validation grid with several hundred trees per candidate is very
    expensive on a single CPU core.  The course comparison only needs a
    credible random-forest reference, so a standard configuration is fixed
    after a small pre-experiment: 100 trees, depth 20, leaf size 2.
    """
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        max_features=0.8,
        n_jobs=1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def tune_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    random_state: int = 42,
    verbose: bool = True,
):
    """Small validation grid; returns the best estimator and the trial table."""
    candidates = [
        {"n_estimators": 150, "max_depth": None, "min_samples_leaf": 1, "max_features": 0.8},
        {"n_estimators": 150, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.8},
        {"n_estimators": 150, "max_depth": 20, "min_samples_leaf": 2, "max_features": 0.8},
        {"n_estimators": 150, "max_depth": None, "min_samples_leaf": 4, "max_features": 0.8},
    ]
    trials = []
    best_model = None
    best_rmse = np.inf
    for params in candidates:
        model = RandomForestRegressor(
            random_state=random_state, n_jobs=1, **params
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        rmse = float(np.sqrt(np.mean((pred - y_val) ** 2)))
        trials.append({**params, "val_rmse": round(rmse, 4)})
        if verbose:
            print(f"  RF {params} -> val RMSE {rmse:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_model = model

    # Refit the winning configuration with more trees for the final model.
    assert best_model is not None
    best_params = {k: v for k, v in best_model.get_params().items()
                   if k in ("max_depth", "min_samples_leaf", "max_features")}
    final = RandomForestRegressor(
        n_estimators=300, random_state=random_state, n_jobs=1, **best_params
    )
    final.fit(X_train, y_train)
    return final, trials


def fit_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    random_state: int = 42,
    verbose: bool = True,
):
    """XGBoost with early stopping on the validation segment."""
    if not HAS_XGBOOST:
        raise ImportError("xgboost is not installed")
    model = XGBRegressor(
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=60,
        tree_method="hist",
        n_jobs=1,
        random_state=random_state,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    if verbose:
        best_iter = getattr(model, "best_iteration", None)
        print(f"  XGBoost best_iteration={best_iter}")
    return model

