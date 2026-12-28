"""All figures used by the report and the presentation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _save(fig, name: str) -> Path:
    path = config.FIG_DIR / name
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def plot_technical_route(path_name: str = "fig00_technical_route.png") -> Path:
    """A compact six-step technical-route diagram for the report and slides."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    boxes = [
        (0.3, 2.9, "① 数据获取\nUCI Appliances\n19,735×29"),
        (2.35, 2.9, "② 探索性分析\n时序/分布\n相关性"),
        (4.4, 2.9, "③ 特征工程\n日历/滞后/滚动\n差分/外生（76维）"),
        (6.45, 2.9, "④ 模型训练\nTCN + 5个对照\n统一训练协议"),
        (8.5, 2.9, "⑤ 评价与检验\nRMSE/MAE/R²\nDM/消融/重要性"),
        (10.55, 2.9, "⑥ 运作应用\n备用容量\n非对称成本"),
    ]
    width, height = 1.75, 1.25
    colors = ["#DEEBF7", "#DEEBF7", "#DEEBF7", "#BDD7EE", "#BDD7EE", "#FBE5D6"]
    for (x, y, text), color in zip(boxes, colors):
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.04,rounding_size=0.08",
                               linewidth=1.2, edgecolor="#1F4E79", facecolor=color)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center",
                fontsize=9.2, color="#1F1F1F", linespacing=1.5)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + width
        x2 = boxes[i + 1][0]
        y = boxes[i][1] + height / 2
        ax.add_patch(FancyArrowPatch((x1 + 0.02, y), (x2 - 0.02, y),
                                     arrowstyle="-|>", mutation_scale=12,
                                     linewidth=1.2, color="#C55A11"))
    ax.text(6.0, 1.25, "统一评价协议：时间顺序划分 70%/15%/15%，训练集拟合标准化，测试集只使用一次",
            ha="center", va="center", fontsize=9.5, color="#1F4E79")
    ax.text(6.0, 0.75, "5+1 对照：TCN vs 移动平均、Holt-Winters、ARIMA、多元线性回归、随机森林",
            ha="center", va="center", fontsize=9.5, color="#1F4E79")
    ax.set_title("技术路线", fontsize=14, color="#1F4E79", pad=10)
    fig.tight_layout()
    return _save(fig, path_name)


def plot_target_series(df: pd.DataFrame, path_name: str = "fig01_target_series.png") -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    dt = pd.to_datetime(df[config.DATE_COL])
    y = df[config.TARGET].to_numpy()
    axes[0].plot(dt, y, color="#9dc3e6", linewidth=0.5, alpha=0.8, label="10分钟需求")
    daily = pd.Series(y, index=dt).resample("D").mean()
    axes[0].plot(daily.index, daily.values, color=config.PALETTE["ann"],
                 linewidth=1.8, label="日平均")
    axes[0].set_title("Appliances 电力需求全样本（2016-01-11 至 2016-05-27）")
    axes[0].set_ylabel("需求 / Wh")
    axes[0].legend(loc="upper right", ncol=2)

    start = dt.iloc[len(dt) - 144 * 21]
    mask = dt >= start
    axes[1].plot(dt[mask], y[mask], color=config.PALETTE["ann"], linewidth=0.9)
    axes[1].set_title("最后 21 天放大图：明显的日周期与周末效应")
    axes[1].set_ylabel("需求 / Wh")
    axes[1].set_xlabel("时间")
    fig.tight_layout()
    return _save(fig, path_name)


def plot_distribution(df: pd.DataFrame, path_name: str = "fig02_distribution.png") -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    y = df[config.TARGET].to_numpy()
    axes[0].hist(y, bins=60, color=config.PALETTE["ann"], alpha=0.75,
                 edgecolor="white")
    axes[0].axvline(np.mean(y), color=config.PALETTE["xgboost"], linestyle="--",
                    linewidth=1.5, label=f"均值 {np.mean(y):.1f}")
    axes[0].axvline(np.median(y), color=config.PALETTE["rf"], linestyle=":",
                    linewidth=1.5, label=f"中位数 {np.median(y):.1f}")
    axes[0].set_title("需求分布：右偏、尖峰")
    axes[0].set_xlabel("需求 / Wh")
    axes[0].set_ylabel("频数")
    axes[0].legend()

    hourly = df.copy()
    hourly["hour"] = pd.to_datetime(hourly[config.DATE_COL]).dt.hour
    data = [hourly.loc[hourly["hour"] == h, config.TARGET].to_numpy()
            for h in range(24)]
    bp = axes[1].boxplot(data, patch_artist=True, showfliers=False,
                         medianprops={"color": "white", "linewidth": 1.2})
    for patch in bp["boxes"]:
        patch.set_facecolor(config.PALETTE["ann"])
        patch.set_alpha(0.7)
    axes[1].set_title("分小时需求箱线图")
    axes[1].set_xlabel("小时")
    axes[1].set_ylabel("需求 / Wh")
    fig.tight_layout()
    return _save(fig, path_name)


def plot_correlation(df: pd.DataFrame, feature_cols: list[str],
                     path_name: str = "fig03_correlation.png") -> Path:
    import matplotlib.pyplot as plt

    target = "target" if "target" in df.columns else config.TARGET
    corr = df[feature_cols + [target]].corr(numeric_only=True)[target].drop(target)
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(15)
    cols = list(top.index) + [target]
    matrix = df[cols].corr(numeric_only=True).to_numpy()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(matrix[i, j]) > 0.55 else "black")
    ax.set_title("与目标相关性最强的 15 个特征（Pearson）")
    fig.colorbar(im, ax=ax, shrink=0.8, label="相关系数")
    fig.tight_layout()
    return _save(fig, path_name)


def plot_train_history(history: dict, model_label: str = "TCN",
                       path_name: str = "fig04_train_history.png") -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = history["epoch"]
    axes[0].plot(epochs, history["train_loss"], color=config.PALETTE["ann"],
                 linewidth=1.3, label="训练损失")
    axes[0].plot(epochs, history["val_loss"], color=config.PALETTE["xgboost"],
                 linewidth=1.3, label="验证损失")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("迭代轮次")
    axes[0].set_ylabel("MSE（标准化目标）")
    axes[0].set_title(f"{model_label} 训练/验证损失")
    axes[0].legend()

    axes[1].plot(epochs, history["val_rmse"], color=config.PALETTE["ann"],
                 linewidth=1.3)
    best_epoch = history.get("best_epoch", 0)
    if best_epoch:
        best_val = history["val_rmse"][best_epoch - 1]
        axes[1].scatter([best_epoch], [best_val], color=config.PALETTE["xgboost"],
                        zorder=5, label=f"最佳轮次 {best_epoch}")
        axes[1].legend()
    axes[1].set_xlabel("迭代轮次")
    axes[1].set_ylabel("验证 RMSE")
    axes[1].set_title("验证集 RMSE 与早停点")
    fig.tight_layout()
    return _save(fig, path_name)


def plot_predictions(y_true: np.ndarray, predictions: dict[str, np.ndarray],
                     dates: pd.Series, n_points: int = 432,
                     path_name: str = "fig05_pred_vs_actual.png") -> Path:
    import matplotlib.pyplot as plt

    n = min(n_points, len(y_true))
    x = pd.to_datetime(dates).iloc[:n]
    models = [m for m in ("TCN", "BPMLP", "XGBoost", "ARIMA")
              if m in predictions]
    if len(models) < 4:
        models += [m for m in ("HoltWinters", "MovingAverage", "RandomForest")
                   if m in predictions and m not in models]
        models = models[:4]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, name in zip(axes, models):
        ax.plot(x, y_true[:n], color=config.PALETTE["actual"], linewidth=1.2,
                label="实际值")
        ax.plot(x, predictions[name][:n], color=config.PALETTE.get(
            {"TCN": "tcn", "BPMLP": "bpmlp", "XGBoost": "xgboost",
             "HoltWinters": "hw", "ARIMA": "arima"}.get(name, "ma"), "#1f4e79"),
            linewidth=1.0, alpha=0.9, label=config.MODEL_LABELS.get(name, name))
        ax.set_title(config.MODEL_LABELS.get(name, name))
        ax.legend(loc="upper right", fontsize=8)
    for ax in axes[len(models):]:
        ax.axis("off")
    for ax in axes[-2:]:
        ax.set_xlabel("时间")
    for ax in axes[::2]:
        ax.set_ylabel("需求 / Wh")
    fig.suptitle("测试集前 3 天：一步预测曲线对比", y=1.02, fontsize=14)
    fig.tight_layout()
    return _save(fig, path_name)


def plot_scatter(y_true: np.ndarray, y_pred: np.ndarray,
                 path_name: str = "fig06_scatter.png") -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    hb = ax.hexbin(y_true, y_pred, gridsize=45, cmap="Blues", mincnt=1)
    lim = [0, max(float(np.max(y_true)), float(np.max(y_pred))) * 1.03]
    ax.plot(lim, lim, color=config.PALETTE["xgboost"], linestyle="--",
            linewidth=1.2, label="完美预测")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("实际需求 / Wh")
    ax.set_ylabel("预测需求 / Wh")
    ax.set_title("TCN：预测值 vs 实际值")
    ax.legend(loc="upper left")
    fig.colorbar(hb, ax=ax, shrink=0.8, label="样本数")
    fig.tight_layout()
    return _save(fig, path_name)


def _acf(x: np.ndarray, nlags: int = 40) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    denom = np.sum(x * x)
    if denom <= 0:
        return np.zeros(nlags + 1)
    return np.array([np.sum(x[:len(x) - k] * x[k:]) / denom
                     for k in range(nlags + 1)])


def plot_residuals(residuals: np.ndarray,
                   path_name: str = "fig07_residuals.png") -> Path:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(residuals, bins=60, color=config.PALETTE["ann"], alpha=0.75,
                 edgecolor="white")
    axes[0].axvline(0, color=config.PALETTE["xgboost"], linestyle="--")
    axes[0].set_title("残差分布")
    axes[0].set_xlabel("残差 / Wh")
    axes[0].set_ylabel("频数")

    acf = _acf(residuals, nlags=40)
    axes[1].bar(range(len(acf)), acf, color=config.PALETTE["ann"], width=0.8)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].axhline(1.96 / np.sqrt(len(residuals)), color=config.PALETTE["xgboost"],
                    linestyle="--", linewidth=1.0)
    axes[1].axhline(-1.96 / np.sqrt(len(residuals)), color=config.PALETTE["xgboost"],
                    linestyle="--", linewidth=1.0)
    axes[1].set_title("残差自相关函数（ACF）")
    axes[1].set_xlabel("滞后阶数（10分钟）")
    axes[1].set_ylabel("自相关系数")
    fig.tight_layout()
    return _save(fig, path_name)


def plot_model_comparison(table: pd.DataFrame,
                          path_name: str = "fig08_model_comparison.png") -> Path:
    import matplotlib.pyplot as plt

    table = table.sort_values("RMSE", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    metrics = [("RMSE", "RMSE（越低越好）"), ("MAE", "MAE（越低越好）"),
               ("R2", "R²（越高越好）")]
    for ax, (metric, title) in zip(axes, metrics):
        colors = [config.PALETTE["tcn"] if m == "TCN" else "#b4c6e7"
                  for m in table["model"]]
        ax.barh(table["model"], table[metric], color=colors)
        ax.set_title(title)
        ax.invert_yaxis()
        for i, v in enumerate(table[metric]):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
        ax.grid(axis="x", alpha=0.4)
    fig.suptitle("测试集模型对比（深蓝为 TCN）", y=1.03)
    fig.tight_layout()
    return _save(fig, path_name)


def plot_error_by_hour(error_table: pd.DataFrame,
                       path_name: str = "fig09_error_by_hour.png") -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (name, group) in enumerate(error_table.groupby("model")):
        ax.plot(group["hour"], group["mae"], marker="o", markersize=3,
                linewidth=1.2, label=config.MODEL_LABELS.get(name, name),
                color=list(config.PALETTE.values())[i % len(config.PALETTE)])
    ax.set_xlabel("小时")
    ax.set_ylabel("MAE / Wh")
    ax.set_title("分时段预测误差（测试集）")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(ncol=2)
    fig.tight_layout()
    return _save(fig, path_name)


def plot_feature_importance(importance: pd.DataFrame, top_n: int = 20,
                            path_name: str = "fig10_feature_importance.png") -> Path:
    import matplotlib.pyplot as plt

    data = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    ax.barh(data["feature"], data["importance"], color=config.PALETTE["ann"])
    ax.set_xlabel("打乱该特征后 RMSE 的增加量 / Wh")
    ax.set_title(f"TCN特征重要性（Top {top_n}，置换重要性）")
    ax.grid(axis="x", alpha=0.4)
    fig.tight_layout()
    return _save(fig, path_name)


def plot_ablation(ablation: pd.DataFrame,
                  path_name: str = "fig11_ablation.png") -> Path:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [config.PALETTE["ann"]] + ["#b4c6e7"] * (len(ablation) - 1)
    ax.bar(ablation["variant"], ablation["rmse"], color=colors)
    for i, v in enumerate(ablation["rmse"]):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("测试集 RMSE / Wh")
    ax.set_title("消融实验：不同配置对 TCN 的贡献")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return _save(fig, path_name)


def plot_reserve(reserve: pd.DataFrame,
                 path_name: str = "fig12_reserve.png") -> Path:
    import matplotlib.pyplot as plt

    pivot = reserve.pivot_table(index="model", columns="lead_minutes",
                                values="reserve", aggfunc="mean")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    pivot.plot(kind="bar", ax=axes[0], color=["#9dc3e6", "#2e75b6", "#1f4e79"])
    axes[0].set_ylabel("备用容量 / Wh")
    axes[0].set_title("不同提前期所需的预测备用容量")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(title="提前期（分钟）")

    cov = reserve[reserve["lead_minutes"] == 60]
    axes[1].bar(cov["model"], cov["coverage"], color="#b4c6e7")
    axes[1].axhline(0.95, color=config.PALETTE["xgboost"], linestyle="--",
                    label="目标覆盖率 95%")
    axes[1].set_ylim(0.8, 1.01)
    axes[1].set_ylabel("实际覆盖率")
    axes[1].set_title("1 小时提前期的覆盖率检验")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend()
    fig.tight_layout()
    return _save(fig, path_name)
