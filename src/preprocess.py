"""Feature engineering, chronological splitting, and scaling.

Forecast convention
-------------------
A row indexed by ``t`` contains every feature that is observable at the end of
period ``t`` (sensor readings, calendar information of the *next* period, and
lagged demand up to ``t``).  Its label is the appliance demand in period
``t + 1``.  Consequently all models perform a genuine one-step-ahead forecast:
the demand of the next 10-minute interval is predicted without using any
future observation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Feature blocks
# ---------------------------------------------------------------------------
def _time_features(dt: pd.Series) -> pd.DataFrame:
    """Calendar features of the period being forecast (t+1)."""
    out = pd.DataFrame(index=dt.index)
    out["hour"] = dt.dt.hour.astype(float)
    out["minute"] = dt.dt.minute.astype(float)
    out["dayofweek"] = dt.dt.dayofweek.astype(float)
    out["month"] = dt.dt.month.astype(float)
    out["day"] = dt.dt.day.astype(float)
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(float)

    slot = out["hour"] * config.STEPS_PER_HOUR + out["minute"] // 10
    out["slot"] = slot
    out["slot_sin"] = np.sin(2.0 * np.pi * slot / config.STEPS_PER_DAY)
    out["slot_cos"] = np.cos(2.0 * np.pi * slot / config.STEPS_PER_DAY)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["dayofweek"] / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (out["month"] - 1.0) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (out["month"] - 1.0) / 12.0)
    return out


def time_feature_names() -> list[str]:
    return [
        "hour", "minute", "dayofweek", "month", "day", "is_weekend",
        "slot", "slot_sin", "slot_cos", "dow_sin", "dow_cos",
        "month_sin", "month_cos",
    ]


def lag_feature_names() -> list[str]:
    return [f"lag_{lag}" for lag in config.LAGS]


def rolling_feature_names() -> list[str]:
    return [
        f"roll_{window}_{stat}"
        for window in config.ROLL_WINDOWS
        for stat in config.ROLL_STATS
    ]


def diff_feature_names() -> list[str]:
    return [f"diff_{lag}" for lag in config.DIFF_LAGS]


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Build the design matrix, target vector, feature names, and model frame.

    Lag and rolling statistics are computed from the target series only.  The
    rolling windows are shifted by one period, so a row at time ``t`` never
    sees ``y_t`` through a rolling statistic; ``lag_1`` is the only feature
    that carries ``y_t`` and it is legitimately known at the forecast origin.
    """
    df = df.copy()
    df["target"] = df[config.TARGET].shift(-1)

    # Calendar features of the forecast period t+1.
    target_dt = df[config.DATE_COL].shift(-1)
    time_df = _time_features(target_dt)
    df = pd.concat([df, time_df], axis=1)

    # Autoregressive features: y_t, y_{t-1}, ...
    for lag in config.LAGS:
        df[f"lag_{lag}"] = df[config.TARGET].shift(lag)

    # Rolling statistics of the observed history y_{t-1}, y_{t-2}, ...
    shifted = df[config.TARGET].shift(1)
    for window in config.ROLL_WINDOWS:
        rolling = shifted.rolling(window=window, min_periods=window)
        for stat in config.ROLL_STATS:
            df[f"roll_{window}_{stat}"] = getattr(rolling, stat)()

    # First differences of observed demand (known at time t).
    for lag in config.DIFF_LAGS:
        df[f"diff_{lag}"] = df[config.TARGET] - df[config.TARGET].shift(lag)

    feature_cols = (
        time_feature_names()
        + lag_feature_names()
        + rolling_feature_names()
        + diff_feature_names()
        + list(config.EXOG_COLS)
    )

    df_model = df.dropna(subset=feature_cols + ["target"]).reset_index(drop=True)
    X = df_model[feature_cols].to_numpy(dtype=np.float64)
    y = df_model["target"].to_numpy(dtype=np.float64)
    return X, y, feature_cols, df_model


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    n_train: int
    n_val: int
    n_test: int

    def summary(self) -> dict:
        return {
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "n_test": int(self.n_test),
            "train_ratio": round(self.n_train / (self.n_train + self.n_val + self.n_test), 4),
            "val_ratio": round(self.n_val / (self.n_train + self.n_val + self.n_test), 4),
            "test_ratio": round(self.n_test / (self.n_train + self.n_val + self.n_test), 4),
        }


def chronological_split(
    n: int,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
) -> DataSplit:
    """Split row indices into past/train, middle/validation, future/test."""
    if not 0.0 < val_ratio < 1.0 or not 0.0 < test_ratio < 1.0:
        raise ValueError("val_ratio and test_ratio must be in (0, 1)")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be below 1")
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    n_train = n - n_val - n_test
    if n_train <= 1:
        raise ValueError("Not enough observations for the requested split")
    return DataSplit(
        train=np.arange(0, n_train, dtype=int),
        val=np.arange(n_train, n_train + n_val, dtype=int),
        test=np.arange(n_train + n_val, n, dtype=int),
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
    )


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------
class Standardizer:
    """Column-wise z-score scaler implemented with NumPy only."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer has not been fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Standardizer has not been fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X * self.std_ + self.mean_


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_processed(df_model: pd.DataFrame) -> Path:
    path = config.DATA_PROCESSED / "model_data.csv.gz"
    df_model.to_csv(path, index=False, compression="gzip")
    return path


def save_feature_metadata(feature_cols: list[str], split: DataSplit,
                          df_model: pd.DataFrame) -> Path:
    import json

    meta = {
        "n_features": len(feature_cols),
        "features": feature_cols,
        "split": split.summary(),
        "train_start": str(df_model.iloc[split.train[0]][config.DATE_COL]),
        "train_end": str(df_model.iloc[split.train[-1]][config.DATE_COL]),
        "val_start": str(df_model.iloc[split.val[0]][config.DATE_COL]),
        "val_end": str(df_model.iloc[split.val[-1]][config.DATE_COL]),
        "test_start": str(df_model.iloc[split.test[0]][config.DATE_COL]),
        "test_end": str(df_model.iloc[split.test[-1]][config.DATE_COL]),
    }
    path = config.RESULT_DIR / "feature_metadata.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
