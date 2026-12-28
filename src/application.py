"""Operational use of the forecast: reserve capacity and asymmetric cost.

The course chapter treats forecasting as an input to production/inventory
decisions.  Two simple decision-oriented evaluations are implemented:

1. a forecast-error-driven reserve (safety buffer) for the next 10 minutes,
   one hour and one day;
2. an asymmetric under/over-forecast cost inspired by the newsvendor logic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def reserve_table(
    val_true: np.ndarray,
    val_pred: np.ndarray,
    test_true: np.ndarray,
    test_pred: np.ndarray,
    model_name: str,
    z: float = 1.645,
    lead_steps: tuple[int, ...] = (1, 6, 144),
) -> list[dict]:
    """Build a reserve table for one model.

    The residual standard deviation is estimated on the validation segment and
    applied unchanged to the test segment, so the reported coverage is an
    out-of-sample check rather than an in-sample fit.
    """
    resid = np.asarray(val_true) - np.asarray(val_pred)
    sigma = float(np.std(resid, ddof=1))
    test_true = np.asarray(test_true)
    test_pred = np.asarray(test_pred)
    rows = []
    for lead in lead_steps:
        # Independent-error approximation; the report explicitly discusses
        # that autocorrelated errors make this a conservative approximation.
        reserve = z * sigma * np.sqrt(lead)
        coverage = float(np.mean(test_true <= test_pred + reserve))
        rows.append({
            "model": model_name,
            "lead_steps": int(lead),
            "lead_minutes": int(lead * 10),
            "sigma": sigma,
            "reserve": float(reserve),
            "coverage": coverage,
            "shortage_rate": 1.0 - coverage,
            "mean_demand": float(np.mean(test_true)),
            "reserve_ratio": float(reserve / max(np.mean(test_true), 1e-9)),
        })
    return rows


def asymmetric_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    under_cost: float = 3.0,
    over_cost: float = 1.0,
) -> dict:
    """Newsvendor-style cost of forecast errors.

    Under-forecasting (demand > forecast) is assumed to cost three times as
    much as over-forecasting, reflecting the higher cost of a supply shortfall.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    under = np.maximum(y_true - y_pred, 0.0)
    over = np.maximum(y_pred - y_true, 0.0)
    cost = under_cost * under + over_cost * over
    return {
        "under_cost": under_cost,
        "over_cost": over_cost,
        "total_cost": float(np.mean(cost)),
        "under_units": float(np.mean(under)),
        "over_units": float(np.mean(over)),
        "cost_ratio_vs_ann": float("nan"),
    }


def peak_valley_errors(
    hours: np.ndarray,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    peak_hours: tuple[int, ...] = (7, 8, 9, 18, 19, 20, 21),
) -> pd.DataFrame:
    """Compare MAE during peak and off-peak hours for every model."""
    hours = np.asarray(hours, dtype=int)
    y_true = np.asarray(y_true, dtype=float)
    peak_mask = np.isin(hours, peak_hours)
    rows = []
    for name, pred in predictions.items():
        pred = np.asarray(pred, dtype=float)
        rows.append({
            "model": name,
            "peak_mae": float(np.mean(np.abs(y_true[peak_mask] - pred[peak_mask]))),
            "offpeak_mae": float(np.mean(np.abs(y_true[~peak_mask] - pred[~peak_mask]))),
            "peak_bias": float(np.mean(pred[peak_mask] - y_true[peak_mask])),
            "offpeak_bias": float(np.mean(pred[~peak_mask] - y_true[~peak_mask])),
        })
    return pd.DataFrame(rows)


def hour_profile(hours: np.ndarray, y_true: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"hour": np.asarray(hours, dtype=int),
                          "demand": np.asarray(y_true, dtype=float)})
    out = frame.groupby("hour").agg(
        mean_demand=("demand", "mean"),
        std_demand=("demand", "std"),
        p95_demand=("demand", lambda s: float(np.percentile(s, 95))),
        count=("demand", "size"),
    ).reset_index()
    return out
