"""Global configuration for the demand-forecasting course project.

The project uses the UCI Appliances Energy Prediction dataset and treats the
10-minute appliance energy demand as the series to be forecast.  All paths are
resolved relative to the project root so that the same code runs in PyCharm,
from a terminal, and on GitHub.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "energydata_complete.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIG_DIR = OUTPUTS / "figures"
RESULT_DIR = OUTPUTS / "results"
LOG_DIR = OUTPUTS / "logs"
DOCS_DIR = ROOT / "docs"

for _p in (DATA_PROCESSED, FIG_DIR, RESULT_DIR, LOG_DIR, DOCS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------
TARGET = "Appliances"
DATE_COL = "date"
# rv1/rv2 are two random variables shipped with the dataset to test whether a
# model can filter non-predictive attributes.  They are deliberately excluded.
DROP_COLS = ("rv1", "rv2")

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
# The series has a 10-minute resolution: 6 observations per hour, 144 per day.
STEPS_PER_HOUR = 6
STEPS_PER_DAY = 144

LAGS = (1, 2, 3, 6, 12, 24, 36, 72, 144, 288)
ROLL_WINDOWS = (6, 18, 36, 72, 144, 288)
ROLL_STATS = ("mean", "std", "min", "max")
DIFF_LAGS = (1, 6, 144, 288)

EXOG_COLS = (
    "lights",
    "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9",
    "RH_1", "RH_2", "RH_3", "RH_4", "RH_5", "RH_6", "RH_7", "RH_8", "RH_9",
    "T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint",
)

# ---------------------------------------------------------------------------
# Experiment protocol
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15
BOOTSTRAP_ROUNDS = 1000
DM_HAC_LAG = 24          # 24 ten-minute steps = 4 hours

# Default BP-network configuration.  scripts/tune_ann.py can overwrite the
# selected configuration in outputs/results/ann_best_config.json.
ANN_CONFIG = {
    "hidden_layers": (128, 64, 32),
    "learning_rate": 1e-3,
    "l2": 1e-4,
    "dropout": 0.10,
    "batch_size": 128,
    "epochs": 300,
    "patience": 30,
    "lr_decay": 0.5,
    "decay_every": 60,
    "seeds": (42, 2024, 7),
}

ANN_BEST_CONFIG_PATH = RESULT_DIR / "ann_best_config.json"

# ---------------------------------------------------------------------------
# TCN configuration (main algorithm)
# ---------------------------------------------------------------------------
TCN_CONFIG = {
    "lookback": 72,
    "hidden_channels": 64,
    "kernel_size": 3,
    "dilations": (1, 2, 4, 8, 16, 32),
    "dropout": 0.10,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "epochs": 100,
    "patience": 15,
    "scheduler_patience": 5,
    "num_threads": 4,
    "seeds": (42, 2024, 7),
}
TCN_BEST_CONFIG_PATH = RESULT_DIR / "tcn_best_config.json"


def load_tcn_config() -> dict:
    """Return the tuned TCN configuration when it exists, else the default."""
    cfg = dict(TCN_CONFIG)
    if TCN_BEST_CONFIG_PATH.exists():
        try:
            tuned = json.loads(TCN_BEST_CONFIG_PATH.read_text(encoding="utf-8"))
            for key in ("lookback", "hidden_channels", "kernel_size", "dilations",
                        "dropout", "learning_rate", "weight_decay", "batch_size",
                        "epochs", "patience", "scheduler_patience", "num_threads"):
                if key in tuned:
                    cfg[key] = tuned[key]
            if "dilations" in cfg:
                cfg["dilations"] = tuple(int(v) for v in cfg["dilations"])
        except (OSError, ValueError):
            pass
    return cfg


def load_ann_config() -> dict:
    """Return the tuned ANN configuration when it exists, else the default."""
    cfg = dict(ANN_CONFIG)
    if ANN_BEST_CONFIG_PATH.exists():
        try:
            tuned = json.loads(ANN_BEST_CONFIG_PATH.read_text(encoding="utf-8"))
            for key in ("hidden_layers", "learning_rate", "l2", "dropout",
                        "batch_size", "epochs", "patience"):
                if key in tuned:
                    cfg[key] = tuned[key]
            if "hidden_layers" in cfg:
                cfg["hidden_layers"] = tuple(int(v) for v in cfg["hidden_layers"])
        except (OSError, ValueError):
            pass
    return cfg


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
PALETTE = {
    "tcn": "#1f4e79",
    "bpmlp": "#8faadc",
    "ann": "#1f4e79",
    "xgboost": "#c55a11",
    "rf": "#548235",
    "arima": "#7030a0",
    "hw": "#2e75b6",
    "ma": "#7f7f7f",
    "mlr": "#bf9000",
    "naive": "#a6a6a6",
    "actual": "#111111",
    "grid": "#d9d9d9",
}

MODEL_LABELS = {
    "TCN": "TCN",
    "BPMLP": "BP-MLP",
    "ANN": "BP神经网络",
    "XGBoost": "XGBoost",
    "RandomForest": "随机森林",
    "ARIMA": "ARIMA",
    "HoltWinters": "Holt-Winters",
    "MovingAverage": "移动平均",
    "LinearRegression": "多元线性回归",
    "SeasonalNaive": "季节朴素法",
    "RandomWalk": "随机游走",
}


def set_matplotlib_style() -> None:
    """Apply a clean, Chinese-friendly matplotlib style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS",
                            "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
    })
