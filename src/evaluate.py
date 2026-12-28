"""Forecast accuracy metrics, confidence intervals, and statistical tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)) * 100.0)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(2.0 * np.abs(y_true - y_pred) / denom) * 100.0)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    return {
        "n": int(len(y_true)),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "bias": float(np.mean(y_pred - y_true)),
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------
def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    values = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        values[b] = metric_fn(y_true[idx], y_pred[idx])
    return {
        "mean": float(np.mean(values)),
        "lo": float(np.percentile(values, 2.5)),
        "hi": float(np.percentile(values, 97.5)),
    }


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------
def diebold_mariano(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    hac_lag: int = 24,
) -> dict:
    """Two-sided DM test for equal predictive accuracy.

    ``d_t = e_a,t^2 - e_b,t^2``.  A positive statistic means model A has the
    larger squared-error loss (i.e. model B is more accurate).
    """
    y_true = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    e_a = y_true - pred_a
    e_b = y_true - pred_b
    d = e_a ** 2 - e_b ** 2
    n = len(d)
    d_mean = float(np.mean(d))
    gamma0 = float(np.var(d, ddof=0))
    total = gamma0
    for k in range(1, min(hac_lag, n - 1) + 1):
        gamma_k = float(np.mean((d[k:] - d_mean) * (d[:-k] - d_mean)))
        total += 2.0 * (1.0 - k / (hac_lag + 1.0)) * gamma_k
    if total <= 0:
        return {"dm": float("nan"), "p_value": float("nan"),
                "mean_loss_diff": d_mean, "n": n}
    dm = d_mean / np.sqrt(total / n)
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(dm))))
    return {
        "dm": float(dm),
        "p_value": p_value,
        "mean_loss_diff": d_mean,
        "n": n,
    }


def wilcoxon_abs_error(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> dict:
    """Wilcoxon signed-rank test on absolute errors."""
    e_a = np.abs(np.asarray(y_true) - np.asarray(pred_a))
    e_b = np.abs(np.asarray(y_true) - np.asarray(pred_b))
    diff = e_a - e_b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    try:
        res = stats.wilcoxon(e_a, e_b, zero_method="wilcox", alternative="two-sided")
        return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}
    except Exception:
        return {"statistic": float("nan"), "p_value": float("nan")}


# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------
def residual_diagnostics(residuals: np.ndarray, lags: int = 24) -> dict:
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    out = {
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals)),
        "skew": float(stats.skew(residuals)),
        "kurtosis": float(stats.kurtosis(residuals)),
        "max_abs": float(np.max(np.abs(residuals))),
        "acf1": float(np.corrcoef(residuals[:-1], residuals[1:])[0, 1])
        if len(residuals) > 2 else float("nan"),
        "ljung_box_stat": float("nan"),
        "ljung_box_p": float("nan"),
    }
    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox
        lb = acorr_ljungbox(residuals, lags=[lags], return_df=True)
        out["ljung_box_stat"] = float(lb["lb_stat"].iloc[0])
        out["ljung_box_p"] = float(lb["lb_pvalue"].iloc[0])
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------------
# Error by hour / by horizon
# ---------------------------------------------------------------------------
def error_by_hour(hours: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({
        "hour": np.asarray(hours, dtype=int),
        "abs_error": np.abs(np.asarray(y_true) - np.asarray(y_pred)),
        "error": np.asarray(y_pred) - np.asarray(y_true),
    })
    out = frame.groupby("hour").agg(
        mae=("abs_error", "mean"),
        bias=("error", "mean"),
        count=("abs_error", "size"),
    ).reset_index()
    return out


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, metrics in results.items():
        rows.append({
            "model": name,
            "RMSE": metrics["rmse"],
            "MAE": metrics["mae"],
            "MAPE(%)": metrics["mape"],
            "sMAPE(%)": metrics["smape"],
            "R2": metrics["r2"],
            "Bias": metrics["bias"],
        })
    return pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
