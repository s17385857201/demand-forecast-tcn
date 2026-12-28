"""Validation grid for the TCN main model.

Run once before the final experiment.  It writes ``tcn_tuning.csv`` and
``tcn_best_config.json`` into ``outputs/results``.  The selection uses the
validation segment only; the test segment is never touched here.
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
from src.models import tcn as tcn_module  # noqa: E402

CONFIGS = [
    {"name": "A-72-h64-6blocks-d0.1", "lookback": 72, "hidden_channels": 64,
     "dilations": (1, 2, 4, 8, 16, 32), "dropout": 0.10},
    {"name": "B-72-h48-6blocks-d0.1", "lookback": 72, "hidden_channels": 48,
     "dilations": (1, 2, 4, 8, 16, 32), "dropout": 0.10},
    {"name": "C-72-h96-6blocks-d0.15", "lookback": 72, "hidden_channels": 96,
     "dilations": (1, 2, 4, 8, 16, 32), "dropout": 0.15},
    {"name": "D-48-h64-5blocks-d0.1", "lookback": 48, "hidden_channels": 64,
     "dilations": (1, 2, 4, 8, 16), "dropout": 0.10},
]


def main() -> int:
    df = data_loader.load_raw()
    X, y, feature_cols, _ = preprocess.build_features(df)
    split = preprocess.chronological_split(len(y))
    scaler_X = preprocess.Standardizer().fit(X[split.train])
    scaler_y = preprocess.Standardizer().fit(y[split.train].reshape(-1, 1))
    X_all_s = scaler_X.transform(X)
    y_all_s = scaler_y.transform(y.reshape(-1, 1)).ravel()
    y_val_true = y[split.val]

    rows = []
    best_row = None
    best_cfg = None
    for spec in CONFIGS:
        cfg = dict(config.TCN_CONFIG)
        cfg.update(spec)
        cfg.update({"epochs": 30, "patience": 8, "scheduler_patience": 3,
                    "seeds": (42,), "num_threads": 4})
        t0 = time.perf_counter()
        Xtr, ytr, _ = tcn_module.make_windows(
            X_all_s, y_all_s, split.train, cfg["lookback"])
        Xval, yval, _ = tcn_module.make_windows(
            X_all_s, y_all_s, split.val, cfg["lookback"])
        model, hist = tcn_module.train_tcn_single(
            Xtr, ytr, Xval, yval, cfg, seed=42, verbose=True)
        pred_s = tcn_module._predict_array(model, Xval)
        pred = scaler_y.inverse_transform(pred_s.reshape(-1, 1)).ravel()
        rmse = float(np.sqrt(np.mean((pred - y_val_true) ** 2)))
        mae = float(np.mean(np.abs(pred - y_val_true)))
        row = {
            "config": spec["name"],
            "lookback": cfg["lookback"],
            "hidden_channels": cfg["hidden_channels"],
            "dilations": "x".join(str(d) for d in cfg["dilations"]),
            "dropout": cfg["dropout"],
            "params": tcn_module.count_parameters(model),
            "best_epoch": hist.best_epoch,
            "val_rmse": rmse,
            "val_mae": mae,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(row, flush=True)
        if best_row is None or rmse < best_row["val_rmse"]:
            best_row = row
            best_cfg = dict(cfg)

    table = pd.DataFrame(rows).sort_values("val_rmse")
    table.to_csv(config.RESULT_DIR / "tcn_tuning.csv", index=False,
                 encoding="utf-8-sig")
    assert best_cfg is not None
    best_cfg.update({"epochs": 100, "patience": 15, "scheduler_patience": 5,
                     "seeds": (42, 2024, 7), "num_threads": 4})
    best_cfg["selected_by"] = "validation_rmse"
    best_cfg["val_rmse"] = best_row["val_rmse"]
    best_cfg["name"] = best_row["config"]
    serial = {k: (list(v) if isinstance(v, tuple) else v)
              for k, v in best_cfg.items()}
    (config.RESULT_DIR / "tcn_best_config.json").write_text(
        json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Best TCN config:", serial, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
