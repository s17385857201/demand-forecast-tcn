"""End-to-end TCN experiment: data -> features -> TCN + 5+1 -> evaluation."""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings

import numpy as np
import pandas as pd

from . import application, config, data_loader, evaluate, preprocess, visualize
from .models import ann as ann_module
from .models import tcn as tcn_module
from .models.baselines import (
    ARIMAForecaster,
    HoltWintersForecaster,
    MovingAverageForecaster,
    RandomWalkForecaster,
    SeasonalNaiveForecaster,
)
from .models.ml_models import (
    HAS_XGBOOST,
    fit_linear_regression,
    fit_random_forest_fixed,
    fit_xgboost,
)

warnings.filterwarnings("ignore")
LOGGER = logging.getLogger("demand")
MAIN_MODEL = "TCN"
BP_MODEL = "BPMLP"


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("demand")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(config.LOG_DIR / "run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _align_baseline(pred_full: np.ndarray, split: preprocess.DataSplit,
                    y_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slice a full-series baseline prediction and fill any remaining NaN."""
    pred_full = np.asarray(pred_full, dtype=float)
    if len(pred_full) != len(y_all):
        raise ValueError("Baseline prediction length does not match the series")
    val = pred_full[split.val].copy()
    test = pred_full[split.test].copy()
    for arr, idx in ((val, split.val), (test, split.test)):
        bad = ~np.isfinite(arr)
        if np.any(bad):
            fallback = y_all[np.maximum(idx - 1, 0)]
            arr[bad] = fallback[bad]
    return val, test


def run_tcn_ablation(
    X_all_scaled: np.ndarray,
    feature_cols: list[str],
    split: preprocess.DataSplit,
    y_all_scaled: np.ndarray,
    scaler_y: preprocess.Standardizer,
    cfg: dict,
) -> pd.DataFrame:
    """Retrain a single-seed TCN with one feature block or depth removed."""
    lag_block = [
        f for f in feature_cols
        if f.startswith("lag_") or f.startswith("roll_") or f.startswith("diff_")
    ]
    variants = [
        ("完整模型", feature_cols, cfg["lookback"], tuple(cfg["dilations"])),
        ("去掉滞后/滚动特征", [f for f in feature_cols if f not in lag_block],
         cfg["lookback"], tuple(cfg["dilations"])),
        ("去掉外生传感器特征", [f for f in feature_cols if f not in config.EXOG_COLS],
         cfg["lookback"], tuple(cfg["dilations"])),
        ("去掉日历特征", [f for f in feature_cols
                          if f not in preprocess.time_feature_names()],
         cfg["lookback"], tuple(cfg["dilations"])),
        ("浅层TCN（3个残差块）", feature_cols, cfg["lookback"],
         tuple(cfg["dilations"])[:3]),
    ]
    rows = []
    cols_index = {name: i for i, name in enumerate(feature_cols)}
    y_true_all = scaler_y.inverse_transform(y_all_scaled.reshape(-1, 1)).ravel()
    for name, cols, lookback, dilations in variants:
        idx = [cols_index[c] for c in cols]
        Xv = X_all_scaled[:, idx]
        Xtr_seq, ytr_seq, _ = tcn_module.make_windows(
            Xv, y_all_scaled, split.train, lookback)
        Xval_seq, yval_seq, _ = tcn_module.make_windows(
            Xv, y_all_scaled, split.val, lookback)
        Xte_seq, yte_seq, idx_te = tcn_module.make_windows(
            Xv, y_all_scaled, split.test, lookback)
        vcfg = dict(cfg)
        vcfg.update({
            "lookback": lookback,
            "dilations": dilations,
            "epochs": min(int(cfg.get("epochs", 100)), 40),
            "patience": min(int(cfg.get("patience", 15)), 8),
            "seeds": (123,),
        })
        model, hist = tcn_module.train_tcn_single(
            Xtr_seq, ytr_seq, Xval_seq, yval_seq, vcfg, seed=123, verbose=False)
        pred_s = tcn_module._predict_array(model, Xte_seq)
        pred = scaler_y.inverse_transform(pred_s.reshape(-1, 1)).ravel()
        y_true = y_true_all[idx_te]
        rows.append({
            "variant": name,
            "n_features": len(cols),
            "lookback": lookback,
            "dilations": "x".join(str(d) for d in dilations),
            "rmse": evaluate.rmse(y_true, pred),
            "mae": evaluate.mae(y_true, pred),
            "r2": evaluate.r2_score(y_true, pred),
            "best_epoch": hist.best_epoch,
        })
        LOGGER.info("Ablation %-24s RMSE=%.3f", name, rows[-1]["rmse"])
    return pd.DataFrame(rows)


def permutation_importance_tcn(
    model,
    X_val_seq: np.ndarray,
    y_val_scaled: np.ndarray,
    scaler_y: preprocess.Standardizer,
    feature_cols: list[str],
    n_repeats: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Permutation importance for a sequence TCN, reported in Wh.

    A feature is shuffled across validation windows for every time step.  The
    increase in RMSE measures how much the model relies on that channel.
    """
    rng = np.random.default_rng(seed)
    y_val = scaler_y.inverse_transform(y_val_scaled.reshape(-1, 1)).ravel()
    base_pred = scaler_y.inverse_transform(
        tcn_module._predict_array(model, X_val_seq).reshape(-1, 1)
    ).ravel()
    base_rmse = evaluate.rmse(y_val, base_pred)
    Xp = X_val_seq.copy()
    scores = np.zeros((n_repeats, len(feature_cols)), dtype=float)
    for j in range(len(feature_cols)):
        original = Xp[:, :, j].copy()
        for r in range(n_repeats):
            perm = rng.permutation(len(Xp))
            Xp[:, :, j] = original[perm]
            pred = scaler_y.inverse_transform(
                tcn_module._predict_array(model, Xp).reshape(-1, 1)
            ).ravel()
            scores[r, j] = evaluate.rmse(y_val, pred) - base_rmse
        Xp[:, :, j] = original
    return pd.DataFrame({
        "feature": feature_cols,
        "importance": scores.mean(axis=0),
        "std": scores.std(axis=0),
        "base_rmse": base_rmse,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def main(quick: bool = False) -> dict:
    config.set_matplotlib_style()
    logger = setup_logging()
    t_start = time.perf_counter()
    np.random.seed(config.RANDOM_STATE)

    logger.info("=" * 78)
    logger.info("基于 TCN 的需求预测与 5+1 算法对比")
    logger.info("=" * 78)

    # ------------------------------------------------------------------
    # 1. Data and features
    # ------------------------------------------------------------------
    df = data_loader.load_raw()
    profile = data_loader.profile(df)
    logger.info("数据：%d 行 × %d 列，%s 至 %s", profile["n_rows"],
                profile["n_columns"], profile["start"], profile["end"])
    data_loader.describe_columns(df).to_csv(
        config.RESULT_DIR / "column_description.csv", index=False, encoding="utf-8-sig")

    X, y, feature_cols, df_model = preprocess.build_features(df)
    split = preprocess.chronological_split(len(y))
    logger.info("特征矩阵：%d 行 × %d 列；训练/验证/测试 = %d/%d/%d",
                X.shape[0], X.shape[1], split.n_train, split.n_val, split.n_test)
    preprocess.save_processed(df_model)
    preprocess.save_feature_metadata(feature_cols, split, df_model)

    Xtr_raw, Xval_raw, Xte_raw = X[split.train], X[split.val], X[split.test]
    ytr, yval, yte = y[split.train], y[split.val], y[split.test]
    y_all = y
    scaler_X = preprocess.Standardizer().fit(Xtr_raw)
    scaler_y = preprocess.Standardizer().fit(ytr.reshape(-1, 1))
    Xtr = scaler_X.transform(Xtr_raw)
    Xval = scaler_X.transform(Xval_raw)
    Xte = scaler_X.transform(Xte_raw)
    X_all_s = scaler_X.transform(X)
    ytr_s = scaler_y.transform(ytr.reshape(-1, 1)).ravel()
    yval_s = scaler_y.transform(yval.reshape(-1, 1)).ravel()
    yte_s = scaler_y.transform(yte.reshape(-1, 1)).ravel()
    y_all_s = scaler_y.transform(y_all.reshape(-1, 1)).ravel()

    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    val_std: dict[str, np.ndarray] = {}
    test_std: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    ma_window = None
    hw_params: dict = {}
    arima_order: list[int] | None = None
    rf_params: dict = {}

    # ------------------------------------------------------------------
    # 2. Textbook baselines
    # ------------------------------------------------------------------
    logger.info("-" * 60)
    logger.info("2.1 移动平均（窗口在验证集上选择）")
    ma_trials = []
    for window in (3, 6, 12, 24, 36, 72, 144):
        pred = MovingAverageForecaster(window).predict(y_all, 0)
        vp = pred[split.val]
        mask = np.isfinite(vp)
        ma_trials.append({"window": window,
                          "val_rmse": evaluate.rmse(yval[mask], vp[mask])})
    ma_table = pd.DataFrame(ma_trials).sort_values("val_rmse")
    ma_table.to_csv(config.RESULT_DIR / "ma_trials.csv", index=False)
    best_window = int(ma_table.iloc[0]["window"])
    ma_window = best_window
    logger.info("最佳移动平均窗口：%d（验证 RMSE=%.3f）",
                best_window, float(ma_table.iloc[0]["val_rmse"]))
    ma_full = MovingAverageForecaster(best_window).predict(y_all, 0)
    val_preds["MovingAverage"], test_preds["MovingAverage"] = _align_baseline(
        ma_full, split, y_all)

    logger.info("2.2 季节朴素法与随机游走")
    sn_full = SeasonalNaiveForecaster(config.STEPS_PER_DAY).predict(y_all, 0)
    val_preds["SeasonalNaive"], test_preds["SeasonalNaive"] = _align_baseline(
        sn_full, split, y_all)
    rw_full = RandomWalkForecaster().predict(y_all, 0)
    val_preds["RandomWalk"], test_preds["RandomWalk"] = _align_baseline(
        rw_full, split, y_all)

    logger.info("2.3 Holt-Winters（周期=144，参数在训练集上优化）")
    t0 = time.perf_counter()
    hw = HoltWintersForecaster(period=config.STEPS_PER_DAY).fit(ytr)
    hw_full = hw.predict(y_all, 0)
    val_preds["HoltWinters"], test_preds["HoltWinters"] = _align_baseline(
        hw_full, split, y_all)
    timings["HoltWinters"] = time.perf_counter() - t0
    hw_params = {"alpha": hw.alpha, "beta": hw.beta, "gamma": hw.gamma,
                 "sse": hw.sse, "optimized": hw.optimized}
    logger.info("HW 参数 alpha=%.3f beta=%.3f gamma=%.3f，耗时 %.1fs",
                hw.alpha, hw.beta, hw.gamma, timings["HoltWinters"])

    logger.info("2.4 ARIMA（AIC 选择阶数，滚动一步滤波）")
    t0 = time.perf_counter()
    try:
        arima = ARIMAForecaster().fit(ytr, select_order=True)
        arima_raw = arima.predict(y_all, split.n_train)
        val_preds["ARIMA"], test_preds["ARIMA"] = _align_baseline(
            np.concatenate([y_all[:split.n_train], arima_raw]), split, y_all)
        pd.DataFrame(arima.selected_orders).to_csv(
            config.RESULT_DIR / "arima_orders.csv", index=False, encoding="utf-8-sig")
        arima_order = list(arima.order)
        logger.info("ARIMA 选定阶数 %s，AIC=%.2f", arima.order, arima.aic)
    except Exception as exc:
        logger.warning("ARIMA 拟合失败，改用随机游走代替：%s", exc)
        arima = None
        val_preds["ARIMA"] = val_preds["RandomWalk"].copy()
        test_preds["ARIMA"] = test_preds["RandomWalk"].copy()
    timings["ARIMA"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # 3. Machine-learning comparisons
    # ------------------------------------------------------------------
    logger.info("-" * 60)
    logger.info("3.1 多元线性回归")
    t0 = time.perf_counter()
    mlr = fit_linear_regression(Xtr, ytr)
    val_preds["LinearRegression"] = mlr.predict(Xval)
    test_preds["LinearRegression"] = mlr.predict(Xte)
    timings["LinearRegression"] = time.perf_counter() - t0

    logger.info("3.2 随机森林（100棵树，固定配置）")
    t0 = time.perf_counter()
    rf = fit_random_forest_fixed(Xtr, ytr, random_state=config.RANDOM_STATE)
    val_preds["RandomForest"] = rf.predict(Xval)
    test_preds["RandomForest"] = rf.predict(Xte)
    rf_trials = [{
        "n_estimators": rf.n_estimators,
        "max_depth": rf.max_depth if rf.max_depth is not None else "None",
        "min_samples_leaf": rf.min_samples_leaf,
        "max_features": rf.max_features,
        "val_rmse": evaluate.rmse(yval, val_preds["RandomForest"]),
    }]
    pd.DataFrame(rf_trials).to_csv(
        config.RESULT_DIR / "rf_trials.csv", index=False, encoding="utf-8-sig")
    rf_params = {k: rf.get_params()[k] for k in
                 ("n_estimators", "max_depth", "min_samples_leaf", "max_features")}
    timings["RandomForest"] = time.perf_counter() - t0

    xgb = None
    if HAS_XGBOOST:
        logger.info("3.3 XGBoost（验证集早停）")
        t0 = time.perf_counter()
        try:
            xgb = fit_xgboost(Xtr, ytr, Xval, yval, verbose=True)
            val_preds["XGBoost"] = xgb.predict(Xval)
            test_preds["XGBoost"] = xgb.predict(Xte)
        except Exception as exc:
            logger.warning("XGBoost 训练失败：%s", exc)
        timings["XGBoost"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # 4. TCN main model
    # ------------------------------------------------------------------
    logger.info("-" * 60)
    tcn_cfg = config.load_tcn_config()
    if quick:
        tcn_cfg.update({"epochs": 2, "patience": 2, "seeds": (42,)})
    logger.info("4. TCN：lookback=%d，hidden=%d，dilations=%s，dropout=%.2f，seeds=%s",
                tcn_cfg["lookback"], tcn_cfg["hidden_channels"],
                tcn_cfg["dilations"], tcn_cfg["dropout"], tcn_cfg["seeds"])
    Xtr_seq, ytr_seq, idx_tr = tcn_module.make_windows(
        X_all_s, y_all_s, split.train, int(tcn_cfg["lookback"]))
    Xval_seq, yval_seq, idx_val = tcn_module.make_windows(
        X_all_s, y_all_s, split.val, int(tcn_cfg["lookback"]))
    Xte_seq, yte_seq, idx_te = tcn_module.make_windows(
        X_all_s, y_all_s, split.test, int(tcn_cfg["lookback"]))
    logger.info("TCN 窗口：train=%s，val=%s，test=%s",
                Xtr_seq.shape, Xval_seq.shape, Xte_seq.shape)
    t0 = time.perf_counter()
    tcn_models, tcn_histories = tcn_module.train_tcn_ensemble(
        Xtr_seq, ytr_seq, Xval_seq, yval_seq, tcn_cfg,
        seeds=tcn_cfg["seeds"], verbose=True)
    pred_val_tcn_s, std_val_tcn_s = tcn_module.ensemble_predict(tcn_models, Xval_seq)
    pred_test_tcn_s, std_test_tcn_s = tcn_module.ensemble_predict(tcn_models, Xte_seq)
    val_preds["TCN"] = scaler_y.inverse_transform(pred_val_tcn_s.reshape(-1, 1)).ravel()
    test_preds["TCN"] = scaler_y.inverse_transform(pred_test_tcn_s.reshape(-1, 1)).ravel()
    val_std["TCN"] = std_val_tcn_s * float(scaler_y.std_[0])
    test_std["TCN"] = std_test_tcn_s * float(scaler_y.std_[0])
    timings["TCN"] = time.perf_counter() - t0
    best_tcn_k = int(np.argmin([min(h.val_rmse) for h in tcn_histories]))
    best_tcn_history = tcn_histories[best_tcn_k].to_dict()
    (config.RESULT_DIR / "tcn_history.json").write_text(
        json.dumps(best_tcn_history, ensure_ascii=False, indent=2), encoding="utf-8")
    (config.RESULT_DIR / "tcn_config.json").write_text(
        json.dumps({k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in tcn_cfg.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    tcn_module.save_ensemble(tcn_models, config.RESULT_DIR / "tcn_weights.pt")
    tcn_n_params = tcn_module.count_parameters(tcn_models[0])
    tcn_receptive = int(tcn_models[0].receptive_field())
    logger.info("TCN 完成：%d 个种子，参数量 %d，感受野 %d 步，耗时 %.1fs",
                len(tcn_models), tcn_n_params, tcn_receptive, timings["TCN"])

    # ------------------------------------------------------------------
    # 4b. BP-MLP baseline (old main model, kept for comparison)
    # ------------------------------------------------------------------
    bp_cfg = config.load_ann_config()
    if quick:
        bp_cfg.update({"epochs": 5, "patience": 3, "seeds": (42,)})
    logger.info("4b. BP-MLP 基线：%s，lr=%.4g，dropout=%.2f，seeds=%s",
                bp_cfg["hidden_layers"], bp_cfg["learning_rate"], bp_cfg["dropout"],
                bp_cfg["seeds"])
    t0 = time.perf_counter()
    bp_models, bp_histories = ann_module.train_ann_ensemble(
        Xtr, ytr_s, Xval, yval_s, bp_cfg, seeds=bp_cfg["seeds"], verbose=True)
    pred_val_bp_s, std_val_bp_s = ann_module.ensemble_predict(bp_models, Xval)
    pred_test_bp_s, std_test_bp_s = ann_module.ensemble_predict(bp_models, Xte)
    val_preds[BP_MODEL] = scaler_y.inverse_transform(pred_val_bp_s.reshape(-1, 1)).ravel()
    test_preds[BP_MODEL] = scaler_y.inverse_transform(pred_test_bp_s.reshape(-1, 1)).ravel()
    val_std[BP_MODEL] = std_val_bp_s * float(scaler_y.std_[0])
    test_std[BP_MODEL] = std_test_bp_s * float(scaler_y.std_[0])
    timings[BP_MODEL] = time.perf_counter() - t0
    best_bp_k = int(np.argmin([min(h.val_rmse) for h in bp_histories]))
    (config.RESULT_DIR / "bpmlp_history.json").write_text(
        json.dumps(bp_histories[best_bp_k].to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8")
    bp_weights: dict[str, np.ndarray] = {}
    for i, model in enumerate(bp_models):
        bp_weights.update(model.state_dict(prefix=f"seed{i}_"))
    np.savez_compressed(config.RESULT_DIR / "bpmlp_weights.npz", **bp_weights)
    logger.info("BP-MLP 完成：%d 个种子，参数量 %d，耗时 %.1fs",
                len(bp_models), bp_models[0].n_parameters, timings[BP_MODEL])

    # ------------------------------------------------------------------
    # 5. Evaluation
    # ------------------------------------------------------------------
    logger.info("-" * 60)
    logger.info("5. 模型评价与统计检验")
    results_val = {k: evaluate.regression_metrics(yval, v) for k, v in val_preds.items()}
    results_test = {k: evaluate.regression_metrics(yte, v) for k, v in test_preds.items()}
    table_val = evaluate.metrics_table(results_val)
    table_test = evaluate.metrics_table(results_test)
    table_val.to_csv(config.RESULT_DIR / "metrics_val.csv", index=False, encoding="utf-8-sig")
    table_test.to_csv(config.RESULT_DIR / "metrics_test.csv", index=False,
                      encoding="utf-8-sig")
    logger.info("测试集结果：\n%s", table_test.to_string(index=False))

    ci_rows = []
    for name, pred in test_preds.items():
        rmse_ci = evaluate.bootstrap_ci(yte, pred, evaluate.rmse,
                                         n_boot=config.BOOTSTRAP_ROUNDS, seed=42)
        mae_ci = evaluate.bootstrap_ci(yte, pred, evaluate.mae,
                                        n_boot=config.BOOTSTRAP_ROUNDS, seed=42)
        ci_rows.append({
            "model": name, "rmse": results_test[name]["rmse"],
            "rmse_lo": rmse_ci["lo"], "rmse_hi": rmse_ci["hi"],
            "mae": results_test[name]["mae"],
            "mae_lo": mae_ci["lo"], "mae_hi": mae_ci["hi"],
        })
    pd.DataFrame(ci_rows).to_csv(config.RESULT_DIR / "metrics_bootstrap_ci.csv",
                                  index=False, encoding="utf-8-sig")

    main_pred = test_preds[MAIN_MODEL]
    dm_rows, wilcoxon_rows = [], []
    for name, pred in test_preds.items():
        if name == MAIN_MODEL:
            continue
        dm = evaluate.diebold_mariano(yte, main_pred, pred, hac_lag=config.DM_HAC_LAG)
        w = evaluate.wilcoxon_abs_error(yte, main_pred, pred)
        dm_rows.append({
            "comparison": f"{MAIN_MODEL} vs {name}",
            "dm_stat": dm["dm"], "p_value": dm["p_value"],
            "mean_squared_error_diff": dm["mean_loss_diff"],
            "better_model": MAIN_MODEL if dm["dm"] < 0 else name,
        })
        wilcoxon_rows.append({
            "comparison": f"{MAIN_MODEL} vs {name}",
            "statistic": w["statistic"], "p_value": w["p_value"],
        })
    dm_table = pd.DataFrame(dm_rows).sort_values("p_value")
    wilcoxon_table = pd.DataFrame(wilcoxon_rows).sort_values("p_value")
    dm_table.to_csv(config.RESULT_DIR / "dm_tests.csv", index=False, encoding="utf-8-sig")
    wilcoxon_table.to_csv(config.RESULT_DIR / "wilcoxon_tests.csv", index=False,
                          encoding="utf-8-sig")
    logger.info("DM 检验：\n%s", dm_table.to_string(index=False))

    diagnostics = {}
    for name in ("TCN", "BPMLP", "XGBoost", "HoltWinters", "ARIMA", "MovingAverage"):
        if name in test_preds:
            diagnostics[name] = evaluate.residual_diagnostics(yte - test_preds[name])
    (config.RESULT_DIR / "residual_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")

    dates_test = pd.to_datetime(df_model.iloc[split.test][config.DATE_COL]).reset_index(drop=True)
    pred_frame = pd.DataFrame({"date": dates_test, "actual": yte})
    for name, pred in test_preds.items():
        pred_frame[name] = pred
    pred_frame.to_csv(config.RESULT_DIR / "test_predictions.csv", index=False,
                      encoding="utf-8-sig")

    hours_test = df_model.iloc[split.test]["hour"].to_numpy(dtype=int)
    focus_models = [m for m in ("TCN", "BPMLP", "XGBoost", "HoltWinters", "ARIMA",
                                "MovingAverage") if m in test_preds]
    error_tables = [evaluate.error_by_hour(hours_test, yte, test_preds[name]).assign(model=name)
                    for name in focus_models]
    error_hour = pd.concat(error_tables, ignore_index=True)
    error_hour.to_csv(config.RESULT_DIR / "error_by_hour.csv", index=False,
                      encoding="utf-8-sig")
    peak = application.peak_valley_errors(hours_test, yte,
                                          {m: test_preds[m] for m in focus_models})
    peak.to_csv(config.RESULT_DIR / "peak_valley.csv", index=False, encoding="utf-8-sig")

    reserve_rows = []
    for name in test_preds:
        reserve_rows.extend(application.reserve_table(
            yval, val_preds[name], yte, test_preds[name], name))
    reserve = pd.DataFrame(reserve_rows)
    reserve.to_csv(config.RESULT_DIR / "reserve.csv", index=False, encoding="utf-8-sig")

    cost_rows = []
    for name, pred in test_preds.items():
        row = application.asymmetric_cost(yte, pred)
        row["model"] = name
        cost_rows.append(row)
    cost = pd.DataFrame(cost_rows)
    tcn_cost = float(cost.loc[cost["model"] == MAIN_MODEL, "total_cost"].iloc[0])
    cost["cost_ratio_vs_tcn"] = cost["total_cost"] / tcn_cost
    cost["cost_ratio_vs_ann"] = cost["total_cost"] / tcn_cost  # backward-compatible column
    cost.to_csv(config.RESULT_DIR / "asymmetric_cost.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 6. Ablation and interpretability
    # ------------------------------------------------------------------
    logger.info("-" * 60)
    logger.info("6. 消融实验与特征重要性")
    ablation = run_tcn_ablation(X_all_s, feature_cols, split, y_all_s, scaler_y, tcn_cfg)
    ablation.to_csv(config.RESULT_DIR / "ablation.csv", index=False, encoding="utf-8-sig")

    importance = permutation_importance_tcn(
        tcn_models[0], Xval_seq, yval_seq, scaler_y, feature_cols,
        n_repeats=2, seed=42)
    importance.to_csv(config.RESULT_DIR / "feature_importance_tcn.csv", index=False,
                      encoding="utf-8-sig")
    # Keep an alias for report builders written for the BP version.
    importance.to_csv(config.RESULT_DIR / "feature_importance_ann.csv", index=False,
                      encoding="utf-8-sig")
    if "RandomForest" in test_preds:
        rf_imp = pd.DataFrame({"feature": feature_cols,
                               "importance": rf.feature_importances_}).sort_values(
            "importance", ascending=False)
        rf_imp.to_csv(config.RESULT_DIR / "feature_importance_rf.csv", index=False,
                      encoding="utf-8-sig")
    if "XGBoost" in test_preds:
        xgb_imp = pd.DataFrame({"feature": feature_cols,
                                "importance": xgb.feature_importances_}).sort_values(
            "importance", ascending=False)
        xgb_imp.to_csv(config.RESULT_DIR / "feature_importance_xgb.csv", index=False,
                       encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # 7. Figures
    # ------------------------------------------------------------------
    logger.info("-" * 60)
    logger.info("7. 生成图表")
    visualize.plot_technical_route()
    visualize.plot_target_series(df)
    visualize.plot_distribution(df)
    visualize.plot_correlation(df_model, feature_cols)
    visualize.plot_train_history(best_tcn_history, model_label="TCN")
    visualize.plot_predictions(yte, test_preds, dates_test, n_points=432)
    visualize.plot_scatter(yte, test_preds[MAIN_MODEL])
    visualize.plot_residuals(yte - test_preds[MAIN_MODEL])
    visualize.plot_model_comparison(table_test)
    visualize.plot_error_by_hour(error_hour[error_hour["model"].isin(focus_models)])
    visualize.plot_feature_importance(importance)
    visualize.plot_ablation(ablation)
    visualize.plot_reserve(reserve)

    # ------------------------------------------------------------------
    # 8. Persist the run summary
    # ------------------------------------------------------------------
    run_seconds = time.perf_counter() - t_start
    summary = {
        "title": "基于TCN的短期用电需求预测与多方法比较——以UCI Appliances数据为例",
        "dataset": profile,
        "feature_metadata": json.loads(
            (config.RESULT_DIR / "feature_metadata.json").read_text(encoding="utf-8")),
        "tcn_config": {k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in tcn_cfg.items()},
        "bpmlp_config": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in bp_cfg.items()},
        "tcn_n_parameters": tcn_n_params,
        "tcn_receptive_field": tcn_receptive,
        "bpmlp_n_parameters": bp_models[0].n_parameters,
        "ma_window": ma_window,
        "hw_params": hw_params,
        "arima_order": arima_order,
        "rf_params": rf_params,
        "timings_seconds": {k: round(v, 2) for k, v in timings.items()},
        "run_seconds": round(run_seconds, 2),
        "metrics_val": results_val,
        "metrics_test": results_test,
        "best_model_by_rmse": table_test.iloc[0]["model"],
        "dm_tests": dm_rows,
        "residual_diagnostics": diagnostics,
        "ablation": ablation.to_dict(orient="records"),
    }
    (config.RESULT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    logger.info("=" * 78)
    logger.info("完成：总耗时 %.1f 秒；结果目录 %s", run_seconds, config.RESULT_DIR)
    logger.info("=" * 78)
    return summary


def cli() -> None:
    parser = argparse.ArgumentParser(description="TCN demand forecasting course project")
    parser.add_argument("--quick", action="store_true",
                        help="快速冒烟测试（极少训练轮次与单个种子）")
    args = parser.parse_args()
    main(quick=args.quick)


if __name__ == "__main__":
    cli()
