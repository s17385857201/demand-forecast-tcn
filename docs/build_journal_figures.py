"""Build compact, print-friendly figures for the journal-format report.

The original colour figures in ``outputs/figures`` are kept for the slides.
This script redraws the same evidence at column width, using greyscale and
distinct line styles so that the paper remains readable in black-and-white
printing.  Output: ``outputs/figures_journal``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".venv-libs").exists():
    sys.path.insert(0, str(ROOT / ".venv-libs"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator

from src import config

FIG_OUT = ROOT / "outputs" / "figures_journal"
RES = ROOT / "outputs" / "results"
RAW = ROOT / "data" / "raw" / "energydata_complete.csv"
MODEL_DATA = ROOT / "data" / "processed" / "model_data.csv.gz"

INK = "#111111"
GREY_DARK = "#404040"
GREY_MID = "#808080"
GREY_LIGHT = "#BDBDBD"
GREY_PALE = "#E3E3E3"


def set_journal_style() -> None:
    config.set_matplotlib_style()
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 6.2,
        "axes.titlesize": 6.8,
        "axes.labelsize": 6.0,
        "xtick.labelsize": 5.3,
        "ytick.labelsize": 5.3,
        "legend.fontsize": 5.2,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.45,
        "ytick.major.width": 0.45,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "grid.linewidth": 0.35,
        "grid.alpha": 0.55,
        "lines.linewidth": 0.75,
        "patch.linewidth": 0.4,
        "hatch.linewidth": 0.35,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.015,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig, name: str) -> Path:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    path = FIG_OUT / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_technical_route() -> Path:
    """Full-width six-step route, redrawn for a 16.8 cm column."""
    fig, ax = plt.subplots(figsize=(6.61, 2.42))
    ax.set_xlim(0, 12)
    # Crop the unused vertical space so the diagram sits tightly above its
    # caption instead of creating a large blank band in the printed page.
    ax.set_ylim(0.60, 4.30)
    ax.axis("off")
    boxes = [
        (0.30, 2.9, "① 数据获取\nUCI Appliances\n19,735×29", "#FFFFFF"),
        (2.35, 2.9, "② 探索性分析\n时序/分布\n相关性", "#FFFFFF"),
        (4.40, 2.9, "③ 特征工程\n日历/滞后/滚动\n差分/外生（76维）", "#FFFFFF"),
        (6.45, 2.9, "④ 模型训练\nTCN + 5个对照\n统一训练协议", "#E8E8E8"),
        (8.50, 2.9, "⑤ 评价与检验\nRMSE/MAE/R²\nDM/消融/重要性", "#E8E8E8"),
        (10.55, 2.9, "⑥ 运作应用\n备用容量\n非对称成本", "#D0D0D0"),
    ]
    width, height = 1.75, 1.25
    for x, y, text, face in boxes:
        patch = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=0.75, edgecolor=INK, facecolor=face,
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center",
                fontsize=5.9, color=INK, linespacing=1.45)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + width
        x2 = boxes[i + 1][0]
        y = boxes[i][1] + height / 2
        ax.add_patch(FancyArrowPatch(
            (x1 + 0.02, y), (x2 - 0.02, y), arrowstyle="-|>",
            mutation_scale=7, linewidth=0.7, color=GREY_DARK,
        ))
    ax.text(6.0, 1.30,
            "统一评价协议：时间顺序划分 70%/15%/15%，训练集拟合标准化，测试集只使用一次",
            ha="center", va="center", fontsize=6.0, color=INK)
    ax.text(6.0, 0.78,
            "5+1 对照：TCN vs 移动平均、Holt-Winters、ARIMA、多元线性回归、随机森林",
            ha="center", va="center", fontsize=6.0, color=INK)
    fig.tight_layout(pad=0.08)
    return _save(fig, "fig00_technical_route.png")


def plot_target_series(df: pd.DataFrame) -> Path:
    """Two stacked panels at single-column width."""
    fig, axes = plt.subplots(2, 1, figsize=(3.11, 3.25))
    dt = pd.to_datetime(df[config.DATE_COL])
    y = df[config.TARGET].to_numpy()

    axes[0].plot(dt, y, color=GREY_LIGHT, linewidth=0.25, alpha=0.95,
                 label="10分钟需求", rasterized=True)
    daily = pd.Series(y, index=dt).resample("D").mean()
    axes[0].plot(daily.index, daily.values, color=INK, linewidth=0.85,
                 label="日均值")
    axes[0].set_title("(a) 全样本", loc="left", pad=2.5)
    axes[0].set_ylabel("需求/Wh")
    axes[0].legend(loc="upper right", ncol=2, frameon=False,
                   handlelength=1.8, columnspacing=0.9, borderaxespad=0.2)
    axes[0].xaxis.set_major_locator(mdates.MonthLocator())
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    start = dt.iloc[len(dt) - 144 * 21]
    mask = dt >= start
    axes[1].plot(dt[mask], y[mask], color=GREY_DARK, linewidth=0.42,
                 label="10分钟需求", rasterized=True)
    axes[1].set_title("(b) 最后21天", loc="left", pad=2.5)
    axes[1].set_ylabel("需求/Wh")
    axes[1].set_xlabel("日期（月-日）")
    axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=0)
    fig.tight_layout(pad=0.18, h_pad=0.5)
    return _save(fig, "fig01_target_series.png")


def plot_distribution(df: pd.DataFrame) -> Path:
    """Histogram and hourly boxplot stacked vertically for one column."""
    fig, axes = plt.subplots(2, 1, figsize=(3.11, 3.55))
    y = df[config.TARGET].to_numpy()
    axes[0].hist(y, bins=55, color=GREY_LIGHT, edgecolor=GREY_DARK, linewidth=0.2)
    axes[0].axvline(np.mean(y), color=INK, linestyle="--", linewidth=0.75,
                    label=f"均值 {np.mean(y):.1f}")
    axes[0].axvline(np.median(y), color=GREY_DARK, linestyle=":", linewidth=0.85,
                    label=f"中位数 {np.median(y):.1f}")
    axes[0].set_title("(a) 需求分布", loc="left", pad=2.5)
    axes[0].set_xlabel("需求/Wh")
    axes[0].set_ylabel("频数")
    axes[0].legend(frameon=False, loc="upper right", handlelength=1.5,
                   borderaxespad=0.2)

    hourly = df.copy()
    hourly["hour"] = pd.to_datetime(hourly[config.DATE_COL]).dt.hour
    data = [hourly.loc[hourly["hour"] == h, config.TARGET].to_numpy()
            for h in range(24)]
    bp = axes[1].boxplot(
        data, patch_artist=True, showfliers=False,
        widths=0.55,
        boxprops={"facecolor": GREY_PALE, "edgecolor": GREY_DARK, "linewidth": 0.45},
        whiskerprops={"color": GREY_DARK, "linewidth": 0.45},
        capprops={"color": GREY_DARK, "linewidth": 0.45},
        medianprops={"color": INK, "linewidth": 0.6},
    )
    axes[1].set_title("(b) 分小时箱线图", loc="left", pad=2.5)
    axes[1].set_xlabel("小时")
    axes[1].set_ylabel("需求/Wh")
    axes[1].set_xticks(range(1, 25, 3))
    axes[1].set_xticklabels([str(i) for i in range(0, 24, 3)])
    fig.tight_layout(pad=0.18, h_pad=0.55)
    return _save(fig, "fig02_distribution.png")


def plot_correlation(df: pd.DataFrame, feature_cols: list[str]) -> Path:
    """Correlation heatmap; inserted slightly wider than one text column."""
    target = "target" if "target" in df.columns else config.TARGET
    corr = df[feature_cols + [target]].corr(numeric_only=True)[target].drop(target)
    top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(15)
    cols = list(top.index) + [target]
    matrix = df[cols].corr(numeric_only=True).to_numpy()

    fig, ax = plt.subplots(figsize=(5.1, 4.85))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=55, ha="right", fontsize=5.0)
    ax.set_yticklabels(cols, fontsize=5.0)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=4.4,
                    color="white" if abs(matrix[i, j]) > 0.62 else INK)
    ax.set_title("与目标相关性最强的15个特征（Pearson）", fontsize=6.4, pad=4)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("相关系数", fontsize=5.4)
    cbar.ax.tick_params(labelsize=4.8, width=0.35, length=1.8)
    fig.tight_layout(pad=0.15)
    return _save(fig, "fig03_correlation.png")


def plot_predictions(df: pd.DataFrame) -> Path:
    """Four-panel one-step forecast comparison for the first 432 test points."""
    n = 432
    x = pd.to_datetime(df["date"]).iloc[:n]
    panels = [("TCN", "(a) TCN"), ("BPMLP", "(b) BP-MLP"),
              ("XGBoost", "(c) XGBoost"), ("ARIMA", "(d) ARIMA")]
    fig, axes = plt.subplots(2, 2, figsize=(6.61, 3.85), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, (name, title) in zip(axes, panels):
        ax.plot(x, df["actual"].iloc[:n], color=GREY_MID, linewidth=0.55,
                label="实际值")
        ax.plot(x, df[name].iloc[:n], color=INK, linewidth=0.72,
                linestyle=(0, (3.0, 1.5)), label=config.MODEL_LABELS.get(name, name))
        ax.set_title(title, loc="left", pad=2.5)
        ax.legend(loc="upper right", frameon=False, handlelength=1.8,
                  borderaxespad=0.25, fontsize=4.8)
    for ax in axes[-2:]:
        ax.set_xlabel("时间")
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        ax.tick_params(axis="x", labelsize=4.8)
    for ax in axes[::2]:
        ax.set_ylabel("需求/Wh")
    fig.tight_layout(pad=0.18, h_pad=0.55, w_pad=0.5)
    return _save(fig, "fig05_pred_vs_actual.png")


def plot_scatter(df: pd.DataFrame) -> Path:
    y_true = df["actual"].to_numpy()
    y_pred = df["TCN"].to_numpy()
    fig, ax = plt.subplots(figsize=(3.0, 3.05))
    hb = ax.hexbin(y_true, y_pred, gridsize=38, cmap="Greys", mincnt=1,
                   linewidths=0)
    lim = [0, max(float(np.max(y_true)), float(np.max(y_pred))) * 1.03]
    ax.plot(lim, lim, color=INK, linestyle="--", linewidth=0.8,
            label="完美预测")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("实际需求/Wh")
    ax.set_ylabel("预测需求/Wh")
    ax.legend(loc="upper left", frameon=False, handlelength=1.8,
              borderaxespad=0.3)
    cbar = fig.colorbar(hb, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("样本数", fontsize=5.3)
    cbar.ax.tick_params(labelsize=4.7, width=0.35, length=1.8)
    ax.grid(False)
    fig.tight_layout(pad=0.15)
    return _save(fig, "fig06_scatter.png")


def _acf(x: np.ndarray, nlags: int = 40) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    denom = np.sum(x * x)
    if denom <= 0:
        return np.zeros(nlags + 1)
    return np.array([np.sum(x[:len(x) - k] * x[k:]) / denom
                     for k in range(nlags + 1)])


def plot_residuals(df: pd.DataFrame) -> Path:
    residuals = df["actual"].to_numpy() - df["TCN"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(3.11, 3.45))
    axes[0].hist(residuals, bins=55, color=GREY_LIGHT, edgecolor=GREY_DARK,
                 linewidth=0.2)
    axes[0].axvline(0, color=INK, linestyle="--", linewidth=0.7)
    axes[0].set_title("(a) 残差分布", loc="left", pad=2.5)
    axes[0].set_xlabel("残差/Wh")
    axes[0].set_ylabel("频数")

    acf = _acf(residuals, nlags=40)
    axes[1].bar(range(len(acf)), acf, color=GREY_MID, width=0.65,
                edgecolor=GREY_DARK, linewidth=0.2)
    axes[1].axhline(0, color=INK, linewidth=0.5)
    threshold = 1.96 / np.sqrt(len(residuals))
    axes[1].axhline(threshold, color=INK, linestyle="--", linewidth=0.55)
    axes[1].axhline(-threshold, color=INK, linestyle="--", linewidth=0.55)
    axes[1].set_title("(b) 残差自相关函数（ACF）", loc="left", pad=2.5)
    axes[1].set_xlabel("滞后阶数（10分钟）")
    axes[1].set_ylabel("自相关系数")
    axes[1].xaxis.set_major_locator(MultipleLocator(10))
    fig.tight_layout(pad=0.18, h_pad=0.55)
    return _save(fig, "fig07_residuals.png")


def plot_error_by_hour(error: pd.DataFrame) -> Path:
    order = ["TCN", "BPMLP", "XGBoost", "HoltWinters", "ARIMA", "MovingAverage"]
    styles = {
        "TCN": ("-", "o", INK, 1.0, 2.2),
        "BPMLP": ("--", "s", GREY_DARK, 0.7, 2.0),
        "XGBoost": ("-.", "^", GREY_MID, 0.7, 2.0),
        "HoltWinters": (":", "D", GREY_DARK, 0.75, 1.8),
        "ARIMA": ((0, (3, 1, 1, 1)), "v", GREY_MID, 0.7, 2.0),
        "MovingAverage": ((0, (5, 1)), "x", GREY_DARK, 0.65, 2.0),
    }
    fig, ax = plt.subplots(figsize=(3.11, 3.15))
    for name in order:
        group = error[error["model"] == name].sort_values("hour")
        if group.empty:
            continue
        ls, marker, color, lw, ms = styles[name]
        ax.plot(group["hour"], group["mae"], linestyle=ls, marker=marker,
                markersize=ms, color=color, linewidth=lw,
                label=config.MODEL_LABELS.get(name, name))
    ax.set_xlabel("小时")
    ax.set_ylabel("MAE/Wh")
    ax.set_xticks(range(0, 24, 4))
    ax.set_xlim(0, 23)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
              frameon=False, fontsize=4.9, handlelength=2.1,
              columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout(pad=0.18)
    return _save(fig, "fig09_error_by_hour.png")


def plot_feature_importance(importance: pd.DataFrame, top_n: int = 20) -> Path:
    data = importance.head(top_n).iloc[::-1]
    values = data["importance"].to_numpy()
    order = np.arange(len(values))
    colors = [GREY_DARK if i >= len(values) - 3 else GREY_LIGHT for i in order]
    fig, ax = plt.subplots(figsize=(3.11, 3.25))
    ax.barh(order, values, color=colors, edgecolor=GREY_DARK, linewidth=0.25,
            height=0.72)
    ax.set_yticks(order)
    ax.set_yticklabels(data["feature"], fontsize=4.9)
    ax.set_xlabel("打乱该特征后RMSE的增加量/Wh")
    ax.grid(axis="x", alpha=0.55)
    ax.set_axisbelow(True)
    ax.margins(y=0.01)
    fig.tight_layout(pad=0.15)
    return _save(fig, "fig10_feature_importance.png")


def plot_ablation(ablation: pd.DataFrame) -> Path:
    labels = {
        "完整模型": "完整模型",
        "去掉滞后/滚动特征": "去掉滞后/滚动特征",
        "去掉外生传感器特征": "去掉外生传感器特征",
        "去掉日历特征": "去掉日历特征",
        "浅层TCN（3个残差块）": "浅层TCN（3块）",
    }
    names = [labels.get(v, v) for v in ablation["variant"]]
    rmse = ablation["rmse"].to_numpy()
    colors = [INK] + [GREY_LIGHT] * (len(rmse) - 1)
    fig, ax = plt.subplots(figsize=(3.11, 2.55))
    ypos = np.arange(len(rmse))
    ax.barh(ypos, rmse, color=colors, edgecolor=GREY_DARK, linewidth=0.3,
            height=0.68)
    for y, v in zip(ypos, rmse):
        ax.text(v + 1.5, y, f"{v:.2f}", va="center", fontsize=5.0, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=5.2)
    ax.invert_yaxis()
    ax.set_xlabel("测试集RMSE/Wh")
    ax.set_xlim(0, max(rmse) * 1.16)
    ax.grid(axis="x", alpha=0.55)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=0.15)
    return _save(fig, "fig11_ablation.png")


def plot_reserve(reserve: pd.DataFrame) -> Path:
    cov = reserve[reserve["lead_minutes"] == 60].copy()
    cov = cov.sort_values("reserve", ascending=True)
    labels = [config.MODEL_LABELS.get(m, m) for m in cov["model"]]
    colors = [INK if m == "TCN" else GREY_LIGHT for m in cov["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(6.61, 2.55))
    x = np.arange(len(cov))
    axes[0].bar(x, cov["reserve"], color=colors, edgecolor=GREY_DARK,
                linewidth=0.3, width=0.68)
    axes[0].set_title("(a) 1小时备用容量", loc="left", pad=3)
    axes[0].set_ylabel("备用容量/Wh")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=38, ha="right", fontsize=5.0)
    axes[0].grid(axis="y", alpha=0.55)
    axes[0].set_axisbelow(True)
    axes[0].set_ylim(0, cov["reserve"].max() * 1.16)
    for xi, v in zip(x, cov["reserve"]):
        if v < 280:
            axes[0].text(xi, v + 5, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=4.6)

    axes[1].bar(x, cov["coverage"], color=colors, edgecolor=GREY_DARK,
                linewidth=0.3, width=0.68)
    axes[1].axhline(0.95, color=INK, linestyle="--", linewidth=0.7,
                    label="目标覆盖率 95%")
    axes[1].set_title("(b) 1小时提前期覆盖率", loc="left", pad=3)
    axes[1].set_ylabel("实际覆盖率")
    axes[1].set_ylim(0.80, 1.005)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=38, ha="right", fontsize=5.0)
    axes[1].legend(loc="lower right", frameon=False, handlelength=1.8,
                   borderaxespad=0.2)
    axes[1].grid(axis="y", alpha=0.55)
    axes[1].set_axisbelow(True)
    fig.tight_layout(pad=0.18, w_pad=1.2)
    return _save(fig, "fig12_reserve.png")


def main() -> None:
    set_journal_style()
    raw = pd.read_csv(RAW)
    preds = pd.read_csv(RES / "test_predictions.csv")
    error = pd.read_csv(RES / "error_by_hour.csv")
    importance = pd.read_csv(RES / "feature_importance_tcn.csv")
    ablation = pd.read_csv(RES / "ablation.csv")
    reserve = pd.read_csv(RES / "reserve.csv")
    meta = json.loads((RES / "feature_metadata.json").read_text(encoding="utf-8"))
    model_df = pd.read_csv(MODEL_DATA)

    plot_technical_route()
    plot_target_series(raw)
    plot_distribution(raw)
    plot_correlation(model_df, meta["features"])
    plot_predictions(preds)
    plot_scatter(preds)
    plot_residuals(preds)
    plot_error_by_hour(error)
    plot_feature_importance(importance)
    plot_ablation(ablation)
    plot_reserve(reserve)
    print(f"Journal figures written to: {FIG_OUT}")
    for path in sorted(FIG_OUT.glob("*.png")):
        print(f"  {path.name}")


if __name__ == "__main__":
    main()
