"""Small validation grid for the BP network.

This script is optional: ``run.py`` uses the default configuration unless
``outputs/results/ann_best_config.json`` exists.  Run it once to produce the
hyper-parameter table reported in the paper and to select the final network.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOCAL_LIBS = ROOT / ".venv-libs"
if LOCAL_LIBS.exists():
    sys.path.insert(0, str(LOCAL_LIBS))

from src import config, data_loader, preprocess  # noqa: E402
from src.models import ann  # noqa: E402

CONFIGS = [
    {"name": "A-64-32", "hidden_layers": (64, 32), "learning_rate": 1e-3,
     "l2": 1e-4, "dropout": 0.0, "batch_size": 128, "epochs": 150,
     "patience": 20, "lr_decay": 0.5, "decay_every": 50},
    {"name": "B-128-64", "hidden_layers": (128, 64), "learning_rate": 1e-3,
     "l2": 1e-4, "dropout": 0.1, "batch_size": 128, "epochs": 150,
     "patience": 20, "lr_decay": 0.5, "decay_every": 50},
    {"name": "C-128-64-32", "hidden_layers": (128, 64, 32), "learning_rate": 1e-3,
     "l2": 1e-4, "dropout": 0.1, "batch_size": 128, "epochs": 150,
     "patience": 20, "lr_decay": 0.5, "decay_every": 50},
    {"name": "D-128-64-32-lr5e-4", "hidden_layers": (128, 64, 32),
     "learning_rate": 5e-4, "l2": 1e-4, "dropout": 0.1, "batch_size": 128,
     "epochs": 150, "patience": 20, "lr_decay": 0.5, "decay_every": 50},
    {"name": "E-256-128-64", "hidden_layers": (256, 128, 64),
     "learning_rate": 1e-3, "l2": 1e-4, "dropout": 0.2, "batch_size": 128,
     "epochs": 150, "patience": 20, "lr_decay": 0.5, "decay_every": 50},
    {"name": "F-128-64-32-drop0.2", "hidden_layers": (128, 64, 32),
     "learning_rate": 1e-3, "l2": 1e-4, "dropout": 0.2, "batch_size": 128,
     "epochs": 150, "patience": 20, "lr_decay": 0.5, "decay_every": 50},
]


def main() -> int:
    config.set_matplotlib_style()
    np.random.seed(config.RANDOM_STATE)
    df = data_loader.load_raw()
    X, y, feature_cols, _ = preprocess.build_features(df)
    split = preprocess.chronological_split(len(y))
    scaler_X = preprocess.Standardizer().fit(X[split.train])
    scaler_y = preprocess.Standardizer().fit(y[split.train].reshape(-1, 1))
    Xtr = scaler_X.transform(X[split.train])
    Xval = scaler_X.transform(X[split.val])
    ytr = scaler_y.transform(y[split.train].reshape(-1, 1)).ravel()
    yval = scaler_y.transform(y[split.val].reshape(-1, 1)).ravel()
    yval_orig = y[split.val]

    rows = []
    best = None
    for cfg in CONFIGS:
        t0 = time.perf_counter()
        model = ann.build_ann(len(feature_cols), cfg, seed=42)
        history = model.fit(
            Xtr, ytr, Xval, yval,
            epochs=cfg["epochs"], batch_size=cfg["batch_size"],
            patience=cfg["patience"], lr_decay=cfg["lr_decay"],
            decay_every=cfg["decay_every"], verbose=False,
        )
        pred = scaler_y.inverse_transform(model.predict(Xval).reshape(-1, 1)).ravel()
        rmse = float(np.sqrt(np.mean((pred - yval_orig) ** 2)))
        row = {
            "config": cfg["name"],
            "hidden_layers": "x".join(str(v) for v in cfg["hidden_layers"]),
            "learning_rate": cfg["learning_rate"],
            "dropout": cfg["dropout"],
            "params": model.n_parameters,
            "best_epoch": history.best_epoch,
            "val_rmse": rmse,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(row)
        if best is None or rmse < best["val_rmse"]:
            best = {**row, **cfg}

    table = pd.DataFrame(rows).sort_values("val_rmse")
    table.to_csv(config.RESULT_DIR / "ann_tuning.csv", index=False,
                 encoding="utf-8-sig")
    selected = {
        k: best[k] for k in (
            "name", "hidden_layers", "learning_rate", "l2", "dropout",
            "batch_size", "epochs", "patience", "lr_decay", "decay_every",
            "val_rmse", "params", "best_epoch",
        )
    }
    selected["hidden_layers"] = list(selected["hidden_layers"])
    (config.RESULT_DIR / "ann_best_config.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nBest:", selected)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
