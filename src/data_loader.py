"""Data loading and basic quality checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def load_raw(path: Path | str = config.DATA_RAW) -> pd.DataFrame:
    """Load the UCI CSV, parse the timestamp, and sort chronologically."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run scripts/download_data.py or download energydata_complete.csv "
            "from https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction"
        )
    df = pd.read_csv(path)
    required = {config.DATE_COL, config.TARGET, *config.EXOG_COLS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL])
    df = df.sort_values(config.DATE_COL).reset_index(drop=True)
    return df


def profile(df: pd.DataFrame) -> dict:
    """Return a JSON-serialisable profile used in logs and the report."""
    dt = df[config.DATE_COL]
    diffs = dt.diff().dt.total_seconds().div(60.0).dropna()
    step_counts = diffs.value_counts().head(5)
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_features_raw": int(df.shape[1] - 1),
        "start": str(dt.min()),
        "end": str(dt.max()),
        "span_days": round(float((dt.max() - dt.min()).total_seconds() / 86400), 2),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_timestamps": int(dt.duplicated().sum()),
        "step_minutes_mode": float(step_counts.index[0]) if len(step_counts) else None,
        "step_counts": {str(k): int(v) for k, v in step_counts.items()},
        "target_mean": round(float(df[config.TARGET].mean()), 3),
        "target_std": round(float(df[config.TARGET].std()), 3),
        "target_min": float(df[config.TARGET].min()),
        "target_max": float(df[config.TARGET].max()),
        "target_median": float(df[config.TARGET].median()),
        "target_zero_count": int((df[config.TARGET] == 0).sum()),
        "columns": list(df.columns),
    }


def describe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compact per-column description for the appendix."""
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique()),
            "min": float(s.min()) if pd.api.types.is_numeric_dtype(s) else None,
            "max": float(s.max()) if pd.api.types.is_numeric_dtype(s) else None,
            "mean": round(float(s.mean()), 3) if pd.api.types.is_numeric_dtype(s) else None,
        })
    return pd.DataFrame(rows)
