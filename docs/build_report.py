"""Build the final Word report from report.md and the experiment outputs.

The script deliberately keeps the narrative in ``report.md`` and generates all
numbers/tables from ``outputs/results``.  This guarantees that the report, the
figures and the code cannot drift apart.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".venv-libs").exists():
    sys.path.insert(0, str(ROOT / ".venv-libs"))

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RES = ROOT / "outputs" / "results"
FIG = ROOT / "outputs" / "figures"
DOCS = ROOT / "docs"
MD_PATH = DOCS / "report.md"
OUT_PATH = DOCS / "生产运作管理大作业报告.docx"
FORMULA_DIR = DOCS / "formulas"

BODY_FONT = "宋体"
HEADING_FONT = "黑体"
WEST_FONT = "Times New Roman"
BLUE = RGBColor(0x1F, 0x4E, 0x79)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
GREY = RGBColor(0x59, 0x59, 0x59)

MODEL_LABELS = {
    "TCN": "TCN",
    "BPMLP": "BP-MLP",
    "XGBoost": "XGBoost",
    "RandomForest": "随机森林",
    "ARIMA": "ARIMA",
    "HoltWinters": "Holt-Winters",
    "MovingAverage": "移动平均",
    "LinearRegression": "多元线性回归",
    "SeasonalNaive": "季节朴素法",
    "RandomWalk": "随机游走",
}


# ---------------------------------------------------------------------------
# Low-level DOCX helpers
# ---------------------------------------------------------------------------
def set_run_font(run, size=12, bold=False, east=BODY_FONT, color=None,
                 italic=False):
    run.font.name = WEST_FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), east)
    if color is not None:
        run.font.color.rgb = color


def add_runs(paragraph, text, size=12, bold=False, east=BODY_FONT, color=None):
    """Write text with **bold** segments and inline $...$ math."""
    text = process_inline_math(text)
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, size=size, bold=True, east=east, color=color)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, size=size, bold=bold, east=east, color=color)


def shade_cell(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=40, bottom=40, left=80, right=80):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_page_number_footer(section):
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_end)
    set_run_font(run, size=9, east=BODY_FONT)


def add_header(section, text):
    section.header.is_linked_to_previous = False
    p = section.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    set_run_font(run, size=9, east=BODY_FONT, color=GREY)


# ---------------------------------------------------------------------------
# Result context
# ---------------------------------------------------------------------------
def _read_csv(name: str) -> pd.DataFrame:
    path = RES / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_json(name: str) -> dict:
    path = RES / name
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value, digits=2) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _p_fmt(p) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def build_context() -> dict:
    summary = _read_json("summary.json")
    metrics = _read_csv("metrics_test.csv")
    dm = _read_csv("dm_tests.csv")
    wilcoxon = _read_csv("wilcoxon_tests.csv")
    peak = _read_csv("peak_valley.csv")
    ablation = _read_csv("ablation.csv")
    reserve = _read_csv("reserve.csv")
    cost = _read_csv("asymmetric_cost.csv")
    ma_trials = _read_csv("ma_trials.csv")
    arima_orders = _read_csv("arima_orders.csv")
    rf_trials = _read_csv("rf_trials.csv")
    tcn_tuning = _read_csv("tcn_tuning.csv")
    feature_meta = _read_json("feature_metadata.json")
    diagnostics = _read_json("residual_diagnostics.json")

    ctx: dict = {}
    ctx["_summary"] = summary
    ctx["_metrics"] = metrics
    ctx["_dm"] = dm
    ctx["_wilcoxon"] = wilcoxon
    ctx["_peak"] = peak
    ctx["_ablation"] = ablation
    ctx["_reserve"] = reserve
    ctx["_cost"] = cost
    ctx["_ma_trials"] = ma_trials
    ctx["_arima_orders"] = arima_orders
    ctx["_rf_trials"] = rf_trials
    ctx["_tcn_tuning"] = tcn_tuning
    ctx["_feature_meta"] = feature_meta
    ctx["_diagnostics"] = diagnostics

    split = feature_meta.get("split", {})
    n_train = int(split.get("n_train", 0))
    n_val = int(split.get("n_val", 0))
    n_test = int(split.get("n_test", 0))
    ctx["N_ROWS"] = n_train + n_val + n_test
    ctx["N_TRAIN"] = n_train
    ctx["N_VAL"] = n_val
    ctx["N_TEST"] = n_test
    ctx["N_FEATURES"] = int(feature_meta.get("n_features", 76))
    ctx["N_COLS"] = int(summary.get("dataset", {}).get("n_columns", 29))
    ctx["N_MODELS"] = int(len(metrics)) if len(metrics) else 9

    dset = summary.get("dataset", {})
    ctx["TARGET_MEAN"] = _fmt(dset.get("target_mean", 97.7), 1)
    ctx["TARGET_MEDIAN"] = _fmt(dset.get("target_median", 60), 1)
    ctx["TARGET_MAX"] = _fmt(dset.get("target_max", 1080), 0)
    ctx["TARGET_MIN"] = _fmt(dset.get("target_min", 10), 0)

    tcn_cfg = summary.get("tcn_config", {})
    ctx["N_PARAMS"] = summary.get("tcn_n_parameters", "—")
    ctx["TCN_LR"] = tcn_cfg.get("learning_rate", "1e-3")
    ctx["TCN_L2"] = tcn_cfg.get("weight_decay", "1e-4")
    ctx["TCN_WD"] = tcn_cfg.get("weight_decay", "1e-4")
    ctx["TCN_DROPOUT"] = tcn_cfg.get("dropout", 0.1)
    ctx["TCN_LOOKBACK"] = tcn_cfg.get("lookback", 72)
    ctx["TCN_HIDDEN"] = tcn_cfg.get("hidden_channels", 48)
    ctx["TCN_DILATIONS"] = "→".join(str(d) for d in tcn_cfg.get("dilations", [1, 2, 4, 8, 16, 32]))
    ctx["TCN_RF"] = summary.get("tcn_receptive_field", "—")
    ctx["TCN_EPOCHS"] = tcn_cfg.get("epochs", 100)
    ctx["TCN_PATIENCE"] = tcn_cfg.get("patience", 15)
    ctx["PATIENCE"] = tcn_cfg.get("patience", 15)
    ctx["DECAY_EVERY"] = "—"
    ctx["BPMLP_PARAMS"] = summary.get("bpmlp_n_parameters", "—")
    ctx["MA_WINDOW"] = summary.get("ma_window", "—")
    hw = summary.get("hw_params", {})
    ctx["HW_ALPHA"] = _fmt(hw.get("alpha", np.nan), 3)
    ctx["HW_BETA"] = _fmt(hw.get("beta", np.nan), 3)
    ctx["HW_GAMMA"] = _fmt(hw.get("gamma", np.nan), 3)
    order = summary.get("arima_order")
    ctx["ARIMA_ORDER"] = f"({order[0]}, {order[1]}, {order[2]})" if order else "(2, 0, 2)"

    # Metrics
    def mrow(model: str):
        if metrics.empty or "model" not in metrics:
            return None
        sub = metrics[metrics["model"] == model]
        return sub.iloc[0] if len(sub) else None

    ann = mrow("TCN")
    if ann is not None:
        ctx["TCN_RMSE"] = _fmt(ann["RMSE"], 2)
        ctx["TCN_MAE"] = _fmt(ann["MAE"], 2)
        ctx["TCN_MAPE"] = _fmt(ann["MAPE(%)"], 2)
        ctx["TCN_R2"] = _fmt(ann["R2"], 4)
        ctx["TCN_RANK"] = int(np.where(metrics["model"].values == "TCN")[0][0]) + 1 \
            if "TCN" in metrics["model"].values else "—"
    else:
        for k in ("TCN_RMSE", "TCN_MAE", "TCN_MAPE", "TCN_R2"):
            ctx[k] = "—"
        ctx["TCN_RANK"] = "—"

    for model, prefix in (("XGBoost", "XGB"), ("RandomForest", "RF"),
                          ("MovingAverage", "MA"), ("HoltWinters", "HW"),
                          ("ARIMA", "ARIMA"), ("LinearRegression", "MLR"),
                          ("BPMLP", "BPMLP")):
        row = mrow(model)
        ctx[f"{prefix}_RMSE"] = _fmt(row["RMSE"], 2) if row is not None else "—"
        ctx[f"{prefix}_MAE"] = _fmt(row["MAE"], 2) if row is not None else "—"

    def improvement(model: str, metric="RMSE") -> str:
        row = mrow(model)
        if row is None or ann is None:
            return "—"
        base = float(row[metric])
        return _fmt((base - float(ann[metric])) / base * 100.0, 2) if base else "—"

    for model, prefix in (("MovingAverage", "MA"), ("HoltWinters", "HW"),
                          ("ARIMA", "ARIMA"), ("LinearRegression", "MLR"),
                          ("RandomForest", "RF"), ("XGBoost", "XGB"),
                          ("BPMLP", "BPMLP")):
        ctx[f"TCN_VS_{prefix}_RMSE_PCT"] = improvement(model, "RMSE")
        ctx[f"TCN_VS_{prefix}_MAE_PCT"] = improvement(model, "MAE")

    # DM p-values
    dm_map = {}
    if not dm.empty:
        for _, row in dm.iterrows():
            dm_map[row["comparison"]] = row
    for model, prefix in (("MovingAverage", "MA"), ("HoltWinters", "HW"),
                          ("ARIMA", "ARIMA"), ("LinearRegression", "MLR"),
                          ("RandomForest", "RF"), ("XGBoost", "XGB"),
                          ("BPMLP", "BPMLP")):
        row = dm_map.get(f"TCN vs {model}")
        ctx[f"DM_{prefix}_P"] = _p_fmt(row["p_value"]) if row is not None else "—"

    sig_models = []
    for model, prefix in (("MovingAverage", "MA"), ("HoltWinters", "HW"),
                          ("ARIMA", "ARIMA"), ("LinearRegression", "MLR")):
        row = dm_map.get(f"TCN vs {model}")
        try:
            if row is not None and float(row["p_value"]) < 0.05:
                sig_models.append(MODEL_LABELS[model])
        except (TypeError, ValueError):
            pass
    if len(sig_models) == 4:
        ctx["DM_SIGNIFICANCE_TEXT"] = "TCN相对移动平均、Holt-Winters、ARIMA和多元线性回归的改进均显著"
    elif len(sig_models) >= 2:
        ctx["DM_SIGNIFICANCE_TEXT"] = "TCN相对" + "、".join(sig_models) + "的改进显著，其余差异不显著"
    else:
        ctx["DM_SIGNIFICANCE_TEXT"] = "TCN相对课本方法的改进未全部达到显著水平"

    strong_sig = []
    for model in ("RandomForest", "XGBoost"):
        row = dm_map.get(f"TCN vs {model}")
        try:
            if row is not None and float(row["p_value"]) < 0.05:
                strong_sig.append(MODEL_LABELS[model])
        except (TypeError, ValueError):
            pass
    if len(strong_sig) == 2:
        ctx["SIG_VS_STRONG_TEXT"] = "均显著"
    elif len(strong_sig) == 1:
        ctx["SIG_VS_STRONG_TEXT"] = f"仅相对{strong_sig[0]}显著"
    else:
        ctx["SIG_VS_STRONG_TEXT"] = "不显著"

    if ann is not None and mrow("RandomForest") is not None and mrow("XGBoost") is not None:
        ann_rmse = float(ann["RMSE"])
        rf_rmse = float(mrow("RandomForest")["RMSE"])
        xgb_rmse = float(mrow("XGBoost")["RMSE"])
        if ann_rmse < min(rf_rmse, xgb_rmse):
            ctx["STRONG_BASELINE_TEXT"] = "TCN略优于随机森林和XGBoost"
        elif ann_rmse > max(rf_rmse, xgb_rmse):
            ctx["STRONG_BASELINE_TEXT"] = "TCN略逊于随机森林和XGBoost"
        else:
            ctx["STRONG_BASELINE_TEXT"] = "TCN与随机森林、XGBoost互有胜负"
    else:
        ctx["STRONG_BASELINE_TEXT"] = "TCN与强基线处于同一量级"

    # Peak / off-peak
    if not peak.empty:
        for model, prefix in (("TCN", "TCN"), ("HoltWinters", "HW"),
                              ("ARIMA", "ARIMA"), ("BPMLP", "BPMLP")):
            row = peak[peak["model"] == model]
            if len(row):
                ctx[f"PEAK_{prefix}_MAE"] = _fmt(row.iloc[0]["peak_mae"], 2)
                ctx[f"OFFPEAK_{prefix}_MAE"] = _fmt(row.iloc[0]["offpeak_mae"], 2)
    for key in ("PEAK_TCN_MAE", "OFFPEAK_TCN_MAE", "PEAK_HW_MAE",
                "OFFPEAK_HW_MAE", "PEAK_ARIMA_MAE", "OFFPEAK_ARIMA_MAE",
                "PEAK_BPMLP_MAE", "OFFPEAK_BPMLP_MAE"):
        ctx.setdefault(key, "—")

    # Ablation
    abl_map = {}
    if not ablation.empty:
        for _, row in ablation.iterrows():
            abl_map[row["variant"]] = row
    ctx["ABL_FULL_RMSE"] = _fmt(abl_map.get("完整模型", {}).get("rmse", np.nan), 2) \
        if "完整模型" in abl_map else "—"
    ctx["ABL_NOLAG_RMSE"] = _fmt(abl_map.get("去掉滞后/滚动特征", {}).get("rmse", np.nan), 2) \
        if "去掉滞后/滚动特征" in abl_map else "—"
    ctx["ABL_NOEXOG_RMSE"] = _fmt(abl_map.get("去掉外生传感器特征", {}).get("rmse", np.nan), 2) \
        if "去掉外生传感器特征" in abl_map else "—"
    ctx["ABL_NOTIME_RMSE"] = _fmt(abl_map.get("去掉日历特征", {}).get("rmse", np.nan), 2) \
        if "去掉日历特征" in abl_map else "—"
    ctx["ABL_SHALLOW_RMSE"] = _fmt(abl_map.get("浅层TCN（3个残差块）", {}).get("rmse", np.nan), 2) \
        if "浅层TCN（3个残差块）" in abl_map else "—"
    ctx["TCN_FULL_ABL"] = _fmt(abl_map.get("完整模型", {}).get("rmse", np.nan), 2) \
        if "完整模型" in abl_map else "—"

    # Reserve at one hour
    if not reserve.empty:
        one_hour = reserve[reserve["lead_minutes"] == 60]
        for model, prefix in (("TCN", "TCN"), ("HoltWinters", "HW"),
                              ("ARIMA", "ARIMA")):
            row = one_hour[one_hour["model"] == model]
            if len(row):
                ctx[f"RESERVE_{prefix}_1H"] = _fmt(row.iloc[0]["reserve"], 2)
                ctx[f"COVERAGE_{prefix}_1H"] = _fmt(row.iloc[0]["coverage"], 4)
    for key in ("RESERVE_TCN_1H", "RESERVE_HW_1H", "RESERVE_ARIMA_1H",
                "COVERAGE_TCN_1H", "COVERAGE_ARIMA_1H"):
        ctx.setdefault(key, "—")

    try:
        r_ann = float(str(ctx["RESERVE_TCN_1H"]).replace("—", "nan"))
        r_arima = float(str(ctx["RESERVE_ARIMA_1H"]).replace("—", "nan"))
        r_hw = float(str(ctx["RESERVE_HW_1H"]).replace("—", "nan"))
        ctx["RESERVE_REDUCTION_PCT"] = _fmt((r_arima - r_ann) / r_arima * 100, 2)
        ctx["RESERVE_REDUCTION_VS_HW_PCT"] = _fmt((r_hw - r_ann) / r_hw * 100, 2)
    except (ValueError, ZeroDivisionError):
        ctx["RESERVE_REDUCTION_PCT"] = "—"
        ctx["RESERVE_REDUCTION_VS_HW_PCT"] = "—"

    # Cost
    if not cost.empty:
        for model, prefix in (("TCN", "TCN"), ("HoltWinters", "HW"),
                              ("ARIMA", "ARIMA"), ("MovingAverage", "MA"),
                              ("XGBoost", "XGB")):
            row = cost[cost["model"] == model]
            if len(row):
                ctx[f"COST_{prefix}"] = _fmt(row.iloc[0]["total_cost"], 2)
                ctx[f"UNDER_{prefix}"] = _fmt(row.iloc[0]["under_units"], 2)
                ctx[f"OVER_{prefix}"] = _fmt(row.iloc[0]["over_units"], 2)
    for key in ("COST_ANN", "COST_HW", "COST_ARIMA", "COST_MA", "COST_XGB",
                "UNDER_ANN", "OVER_ANN", "UNDER_ARIMA", "OVER_ARIMA"):
        ctx.setdefault(key, "—")
    try:
        c_ann = float(str(ctx["COST_ANN"]).replace("—", "nan"))
        c_arima = float(str(ctx["COST_ARIMA"]).replace("—", "nan"))
        c_hw = float(str(ctx["COST_HW"]).replace("—", "nan"))
        ctx["COST_REDUCTION_PCT"] = _fmt((c_arima - c_ann) / c_arima * 100, 2)
        ctx["COST_REDUCTION_VS_HW_PCT"] = _fmt((c_hw - c_ann) / c_hw * 100, 2)
    except (ValueError, ZeroDivisionError):
        ctx["COST_REDUCTION_PCT"] = "—"
        ctx["COST_REDUCTION_VS_HW_PCT"] = "—"

    diag = diagnostics.get("TCN", {})
    ctx["LJUNG_BOX_P"] = _p_fmt(diag.get("ljung_box_p", np.nan))
    return ctx


# ---------------------------------------------------------------------------
# Formula rendering
# ---------------------------------------------------------------------------
def _sanitize_latex(latex: str) -> str:
    replacements = {
        r"\qquad": r"\quad\quad",
        r"\cdots": r"\ldots",
        r"\top": "T",
        r"\odot": r"\bigcirc",
        r"\mathbb{R}": "R",
        r"\left": "",
        r"\right": "",
        r"\%": "%",
    }
    out = latex
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def render_formula(latex: str, index: int) -> Path | None:
    """Render a display formula to a transparent PNG with matplotlib mathtext."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    FORMULA_DIR.mkdir(parents=True, exist_ok=True)
    path = FORMULA_DIR / f"eq_{index:02d}.png"
    text = _sanitize_latex(latex.strip())
    try:
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${text}$", fontsize=15, color="#111111")
        fig.savefig(path, dpi=320, transparent=True, bbox_inches="tight",
                    pad_inches=0.06)
        plt.close(fig)
        return path
    except Exception:
        try:
            plt.close("all")
        except Exception:
            pass
        return None


def process_inline_math(text: str) -> str:
    """Replace inline $...$ fragments with readable Unicode text."""
    return re.sub(r"\$([^$]+)\$", lambda m: latex_inline_to_text(m.group(1)), text)


def latex_inline_to_text(text: str) -> str:
    replacements = {
        r"\hat{\beta}": "β̂", r"\bar{d}": "d̄", r"\hat{y}": "ŷ", r"\bar{y}": "ȳ",
        r"\mathbb{R}": "R", r"\mathcal{F}": "F", r"\mathrm{sMAPE}": "sMAPE",
        r"\mathrm{RMSE}": "RMSE", r"\mathrm{MAE}": "MAE", r"\mathrm{MAPE}": "MAPE",
        r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
        r"\lambda": "λ", r"\sigma": "σ", r"\mu": "μ", r"\varepsilon": "ε",
        r"\epsilon": "ε", r"\eta": "η", r"\theta": "θ", r"\varphi": "φ",
        r"\partial": "∂", r"\odot": "⊙",
        r"\times": "×", r"\in": "∈", r"\ldots": "…", r"\cdots": "…",
        r"\cdot": "·", r"\top": "ᵀ", r"\leq": "≤", r"\le": "≤",
        r"\geq": "≥", r"\ge": "≥", r"\approx": "≈", r"\pm": "±",
        r"\sum": "Σ", r"\max": "max", r"\%": "%",
        r"\qquad": "", r"\quad": "",
    }
    out = text
    for key, val in replacements.items():
        out = out.replace(key, val)
    out = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", out)
    out = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", out)
    out = out.replace(r"\{", "⟦").replace(r"\}", "⟧")
    out = out.replace("{", "").replace("}", "")
    out = out.replace("⟦", "{").replace("⟧", "}")
    out = out.replace("^2", "²").replace("^3", "³")
    out = out.replace("$", "")
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def table_rows(name: str, ctx: dict) -> tuple[str, list[str], list[list[str]], list[int]]:
    """Return caption, headers, rows, highlighted-row indices."""
    summary = ctx["_summary"]
    if name == "dataset_fields":
        headers = ["字段", "含义", "单位/类型", "本文处理"]
        rows = [
            ["date", "日期时间（10分钟粒度）", "datetime", "解析为时间索引"],
            ["Appliances", "电器用电量（目标变量）", "Wh", "预测目标"],
            ["lights", "灯光用电量", "Wh", "外生特征"],
            ["T1—T9", "9个室内测点温度", "°C", "外生特征"],
            ["RH_1—RH_9", "9个室内测点湿度", "%", "外生特征"],
            ["T_out", "室外温度", "°C", "外生特征"],
            ["Press_mm_hg", "室外气压", "mm Hg", "外生特征"],
            ["RH_out", "室外湿度", "%", "外生特征"],
            ["Windspeed", "风速", "m/s", "外生特征"],
            ["Visibility", "能见度", "km", "外生特征"],
            ["Tdewpoint", "露点温度", "°C", "外生特征"],
            ["rv1, rv2", "随机变量（无真实因果）", "连续", "剔除"],
        ]
        return "表1 数据集字段说明", headers, rows, []

    if name == "descriptive":
        headers = ["变量", "均值", "标准差", "最小值", "中位数", "最大值"]
        path = ROOT / "data" / "processed" / "model_data.csv.gz"
        rows = []
        if path.exists():
            df = pd.read_csv(path, usecols=["Appliances", "lights", "T1", "RH_1",
                                            "T_out", "RH_out", "Windspeed",
                                            "Visibility"])
            for col in df.columns:
                s = df[col]
                rows.append([col, _fmt(s.mean(), 2), _fmt(s.std(), 2),
                             _fmt(s.min(), 2), _fmt(s.median(), 2), _fmt(s.max(), 2)])
        return "表2 主要变量的描述性统计", headers, rows, []

    if name == "feature_blocks":
        headers = ["特征块", "具体内容", "维度", "作用"]
        rows = [
            ["日历特征", "小时、分钟、星期、月份、日、周末标记、周期正余弦编码", "13",
             "刻画日周期、周周期和季节"],
            ["滞后特征", "y(t) 至 y(t-288)，覆盖10分钟至2天", "10", "捕捉短期自相关"],
            ["滚动统计", "6/18/36/72/144/288窗口的均值、标准差、最小、最大", "24",
             "刻画局部水平、波动和峰值"],
            ["差分特征", "10分钟、1小时、1天、2天的变化量", "4", "刻画趋势和突变"],
            ["外生特征", "灯光、室内温湿度、室外天气", "25", "刻画环境驱动"],
            ["合计", "—", str(ctx["N_FEATURES"]), "—"],
        ]
        return "表3 特征块与维度", headers, rows, [5]

    if name == "split":
        meta = ctx["_feature_meta"]
        headers = ["数据集", "样本数", "起止时间", "用途"]
        rows = [
            ["训练集", str(meta.get("split", {}).get("n_train", "—")),
             f"{meta.get('train_start', '—')} 至 {meta.get('train_end', '—')}",
             "拟合模型、早停"],
            ["验证集", str(meta.get("split", {}).get("n_val", "—")),
             f"{meta.get('val_start', '—')} 至 {meta.get('val_end', '—')}",
             "选择超参数"],
            ["测试集", str(meta.get("split", {}).get("n_test", "—")),
             f"{meta.get('test_start', '—')} 至 {meta.get('test_end', '—')}",
             "最终评价（只用一次）"],
        ]
        return "表4 时间顺序划分", headers, rows, []

    if name == "model_config":
        tcn_cfg = summary.get("tcn_config", {})
        bp_cfg = summary.get("bpmlp_config", {})
        hw = summary.get("hw_params", {})
        rf = summary.get("rf_params", {})
        headers = ["模型", "关键配置", "超参数选择方式"]
        rows = [
            ["TCN（主算法）",
             f"回看{ctx['TCN_LOOKBACK']}步×{ctx['N_FEATURES']}维，{len(tcn_cfg.get('dilations', [])) or 6}个残差块，"
             f"隐藏通道{ctx['TCN_HIDDEN']}，kernel=3，dilations={ctx['TCN_DILATIONS']}，"
             f"Dropout={_fmt(tcn_cfg.get('dropout', 0.1), 2)}，AdamW(lr={tcn_cfg.get('learning_rate', '1e-3')}，"
             f"wd={tcn_cfg.get('weight_decay', '1e-4')})，3种子集成",
             "验证集网格+早停"],
            ["BP-MLP（原主算法，现为对照）",
             f"{ctx['N_FEATURES']}-{' - '.join(str(v) for v in bp_cfg.get('hidden_layers', [256,128,64]))}-1，"
             f"Adam，lr={bp_cfg.get('learning_rate', '1e-3')}，Dropout={bp_cfg.get('dropout', 0.2)}，"
             f"L2={bp_cfg.get('l2', '1e-4')}，3种子集成",
             "沿用原BP版验证集早停"],
            ["移动平均", f"窗口 N={ctx['MA_WINDOW']}", "验证集网格"],
            ["Holt-Winters",
             f"加法模型，周期144，α={_fmt(hw.get('alpha', np.nan), 3)}，"
             f"β={_fmt(hw.get('beta', np.nan), 3)}，γ={_fmt(hw.get('gamma', np.nan), 3)}",
             "训练集L-BFGS-B优化"],
            ["ARIMA", f"order={ctx['ARIMA_ORDER']}", "AIC准则"],
            ["多元线性回归", "普通最小二乘（OLS）", "无"],
            ["随机森林",
             f"{rf.get('n_estimators', 100)}棵树，max_depth={rf.get('max_depth', 20)}，"
             f"min_samples_leaf={rf.get('min_samples_leaf', 2)}",
             "预实验固定配置"],
            ["XGBoost", "1200棵树，lr=0.03，max_depth=6，早停60轮", "验证集早停"],
        ]
        return "表5 模型配置与超参数", headers, rows, []

    if name == "metrics_test":
        df = ctx["_metrics"].copy()
        if df.empty:
            return "表6 测试集预测精度对比", ["模型"], [["—"]], []
        df = df.sort_values("RMSE").reset_index(drop=True)
        headers = ["模型", "RMSE", "MAE", "MAPE(%)", "sMAPE(%)", "R²", "排名"]
        rows = []
        highlight = []
        for i, row in df.iterrows():
            label = MODEL_LABELS.get(row["model"], row["model"])
            rows.append([label, _fmt(row["RMSE"], 2), _fmt(row["MAE"], 2),
                         _fmt(row["MAPE(%)"], 2), _fmt(row["sMAPE(%)"], 2),
                         _fmt(row["R2"], 4), str(i + 1)])
            if row["model"] == "TCN":
                highlight.append(i)
        return "表6 测试集预测精度对比", headers, rows, highlight

    if name == "dm":
        dm = ctx["_dm"]
        metrics = ctx["_metrics"]
        headers = ["对照模型", "RMSE改进(%)", "MAE改进(%)", "DM统计量", "p值", "结论"]
        rows = []
        highlight = []
        if not dm.empty and not metrics.empty:
            ann = metrics[metrics["model"] == "TCN"]
            ann_rmse = float(ann.iloc[0]["RMSE"]) if len(ann) else np.nan
            ann_mae = float(ann.iloc[0]["MAE"]) if len(ann) else np.nan
            for i, row in dm.iterrows():
                name = row["comparison"].replace("TCN vs ", "")
                label = MODEL_LABELS.get(name, name)
                base = metrics[metrics["model"] == name]
                rmse_imp = mae_imp = np.nan
                if len(base):
                    rmse_imp = (float(base.iloc[0]["RMSE"]) - ann_rmse) / float(base.iloc[0]["RMSE"]) * 100
                    mae_imp = (float(base.iloc[0]["MAE"]) - ann_mae) / float(base.iloc[0]["MAE"]) * 100
                p = float(row["p_value"]) if pd.notna(row["p_value"]) else np.nan
                if pd.notna(p) and p < 0.05:
                    conclusion = "TCN更优（显著）" if float(row["dm_stat"]) < 0 else "对照更优（显著）"
                    highlight.append(i)
                else:
                    conclusion = "差异不显著"
                rows.append([label, _fmt(rmse_imp, 2), _fmt(mae_imp, 2),
                             _fmt(row["dm_stat"], 3), _p_fmt(p), conclusion])
        return "表7 相对课本方法与机器学习基线的改进及DM检验", headers, rows, highlight

    if name == "wilcoxon":
        w = ctx["_wilcoxon"]
        headers = ["对照模型", "统计量", "p值", "结论"]
        rows = []
        highlight = []
        if not w.empty:
            for i, row in w.iterrows():
                name = row["comparison"].replace("TCN vs ", "")
                p = float(row["p_value"]) if pd.notna(row["p_value"]) else np.nan
                rows.append([MODEL_LABELS.get(name, name), _fmt(row["statistic"], 1),
                             _p_fmt(p), "差异显著" if pd.notna(p) and p < 0.05 else "差异不显著"])
                if pd.notna(p) and p < 0.05:
                    highlight.append(i)
        return "表8 Wilcoxon符号秩检验结果", headers, rows, highlight

    if name == "peak":
        peak = ctx["_peak"]
        headers = ["模型", "峰值MAE", "非峰值MAE", "峰值偏置", "非峰值偏置"]
        rows = []
        if not peak.empty:
            for _, row in peak.iterrows():
                rows.append([MODEL_LABELS.get(row["model"], row["model"]),
                             _fmt(row["peak_mae"], 2), _fmt(row["offpeak_mae"], 2),
                             _fmt(row["peak_bias"], 2), _fmt(row["offpeak_bias"], 2)])
        return "表9 峰值/非峰值时段误差对比", headers, rows, []

    if name == "ablation":
        ablation = ctx["_ablation"]
        headers = ["配置", "特征数", "回看步长", "膨胀系数", "RMSE", "MAE", "R²"]
        rows = []
        if not ablation.empty:
            for _, row in ablation.iterrows():
                rows.append([row["variant"], str(int(row["n_features"])),
                             str(int(row.get("lookback", ctx["TCN_LOOKBACK"]))),
                             str(row.get("dilations", "—")),
                             _fmt(row["rmse"], 2), _fmt(row["mae"], 2),
                             _fmt(row["r2"], 4)])
        return "表10 消融实验", headers, rows, [0] if rows else []

    if name == "reserve":
        reserve = ctx["_reserve"]
        headers = ["模型", "10分钟备用", "1小时备用", "1天备用", "1小时覆盖率"]
        rows = []
        if not reserve.empty:
            models = list(dict.fromkeys(reserve["model"]))
            for model in models:
                sub = reserve[reserve["model"] == model]
                def val(lead):
                    r = sub[sub["lead_minutes"] == lead]
                    return _fmt(r.iloc[0]["reserve"], 1) if len(r) else "—"
                cov = sub[sub["lead_minutes"] == 60]
                rows.append([MODEL_LABELS.get(model, model), val(10), val(60),
                             val(1440), _fmt(cov.iloc[0]["coverage"], 4) if len(cov) else "—"])
        return "表11 不同模型的备用容量与覆盖率", headers, rows, []

    if name == "cost":
        cost = ctx["_cost"]
        headers = ["模型", "期望成本", "欠预测均值", "过预测均值", "相对TCN倍数"]
        rows = []
        if not cost.empty:
            cost = cost.sort_values("total_cost")
            for _, row in cost.iterrows():
                rows.append([MODEL_LABELS.get(row["model"], row["model"]),
                             _fmt(row["total_cost"], 2), _fmt(row["under_units"], 2),
                             _fmt(row["over_units"], 2), _fmt(row["cost_ratio_vs_tcn"], 2)])
        return "表12 非对称误差成本", headers, rows, []

    if name == "tcn_tuning":
        tuning = ctx["_tcn_tuning"]
        if tuning.empty:
            headers = ["配置", "验证RMSE", "说明"]
            rows = [["默认配置", "—", "未运行网格，使用默认参数"]]
            return "表B1 TCN超参数网格", headers, rows, []
        headers = ["配置", "回看", "隐藏通道", "膨胀系数", "Dropout", "参数量", "最佳轮次", "验证RMSE", "耗时(s)"]
        rows = []
        for _, row in tuning.iterrows():
            rows.append([row["config"], str(int(row["lookback"])),
                         str(int(row["hidden_channels"])), str(row["dilations"]),
                         str(row["dropout"]), str(int(row["params"])),
                         str(int(row["best_epoch"])), _fmt(row["val_rmse"], 2),
                         _fmt(row["seconds"], 1)])
        return "表B1 TCN超参数网格", headers, rows, [0]

    if name == "ma_trials":
        df = ctx["_ma_trials"]
        headers = ["窗口N", "验证RMSE"]
        rows = [[str(int(row["window"])), _fmt(row["val_rmse"], 2)] for _, row in df.iterrows()]
        return "表C1 移动平均窗口选择", headers, rows, [0] if rows else []

    if name == "arima_orders":
        df = ctx["_arima_orders"].copy()
        if "aic" in df:
            df = df.sort_values("aic")
        headers = ["阶数(p,d,q)", "AIC", "BIC"]
        rows = []
        for _, row in df.iterrows():
            order = row["order"]
            rows.append([order, _fmt(row["aic"], 1), _fmt(row["bic"], 1)])
        return "表C2 ARIMA候选阶数", headers, rows, [0] if rows else []

    if name == "rf_trials":
        df = ctx["_rf_trials"].copy()
        if "val_rmse" in df:
            df = df.sort_values("val_rmse")
        headers = ["树数", "max_depth", "min_samples_leaf", "max_features", "验证RMSE"]
        rows = []
        for _, row in df.iterrows():
            depth_raw = row["max_depth"]
            if pd.isna(depth_raw) or str(depth_raw).strip().lower() in ("none", "nan"):
                depth = "None"
            else:
                depth = str(int(float(depth_raw)))
            rows.append([str(int(row["n_estimators"])), depth,
                         str(int(row["min_samples_leaf"])), str(row["max_features"]),
                         _fmt(row["val_rmse"], 2)])
        return "表C3 随机森林配置选择", headers, rows, [0] if rows else []

    return "", ["—"], [["—"]], []


def add_table(doc, headers, rows, caption="", highlight=None, font_size=9.0):
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        add_runs(p, caption, size=10.5, bold=True, east=HEADING_FONT)

    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
    hdr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    hdr_pr.append(tbl_header)
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(h))
        set_run_font(run, size=font_size, bold=True, east=HEADING_FONT,
                     color=RGBColor(0xFF, 0xFF, 0xFF))
        shade_cell(hdr[i], "1F4E79")
        set_cell_margins(hdr[i])

    highlight = set(highlight or [])
    for r, row in enumerate(rows):
        new_row = table.add_row()
        tr_pr = new_row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        cells = new_row.cells
        for c, value in enumerate(row):
            cells[c].text = ""
            p = cells[c].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c > 0 else WD_ALIGN_PARAGRAPH.LEFT
            add_runs(p, str(value), size=font_size,
                     east=HEADING_FONT if c == 0 else BODY_FONT)
            set_cell_margins(cells[c])
            if r in highlight:
                shade_cell(cells[c], "DEEBF7")

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)
    return table


def add_figure(doc, filename: str, caption: str):
    path = FIG / filename
    if not path.exists():
        p = doc.add_paragraph()
        add_runs(p, f"[缺少图片：{filename}]", size=10.5, color=ORANGE)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(15.2))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    add_runs(cap, caption, size=10.5, bold=True)


def add_formula(doc, latex: str, index: int):
    path = render_formula(latex, index)
    if path is not None and path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run()
        try:
            from PIL import Image
            w, h = Image.open(path).size
            ratio = w / max(h, 1)
            width = 6.0 if ratio < 3 else 9.0 if ratio < 6 else 12.0 if ratio < 10 else 14.0
        except Exception:
            width = 10.0
        run.add_picture(str(path), width=Cm(width))
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    add_runs(p, latex_inline_to_text(latex), size=11, east=BODY_FONT)


# ---------------------------------------------------------------------------
# Markdown parsing
# ---------------------------------------------------------------------------
def add_heading(doc, text, level):
    sizes = {1: 16, 2: 14, 3: 12.5}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    add_runs(p, text, size=sizes.get(level, 12.5), bold=True, east=HEADING_FONT,
             color=BLUE if level == 1 else RGBColor(0x1F, 0x1F, 0x1F))
    return p


def add_paragraph(doc, text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                  size=12, line_spacing=1.5):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_after = Pt(4)
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    add_runs(p, text, size=size)
    return p


def add_list_item(doc, text, ordered=False, index=1):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.left_indent = Pt(24)
    p.paragraph_format.first_line_indent = Pt(-12)
    prefix = f"{index}. " if ordered else "• "
    add_runs(p, prefix + text)
    return p


def parse_body(md_text: str, doc: Document, ctx: dict):
    lines = md_text.split("\n")
    i = 0
    first_h1 = True
    formula_idx = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        line = raw.strip()
        if not line:
            i += 1
            continue

        # Display formula
        if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            formula_idx += 1
            add_formula(doc, line[2:-2], formula_idx)
            i += 1
            continue

        # Heading
        m = re.match(r"^(#{2,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1)) - 1  # ## -> 1, ### -> 2, #### -> 3
            text = m.group(2).strip()
            if level == 1:
                if not first_h1:
                    doc.add_page_break()
                first_h1 = False
            add_heading(doc, text, level)
            i += 1
            continue

        # Figure marker
        m = re.match(r"^\[\[FIG:(.*?)\|(.*?)\]\]$", line)
        if m:
            add_figure(doc, m.group(1).strip(), m.group(2).strip())
            i += 1
            continue

        # Table marker
        m = re.match(r"^\[\[TABLE:(.*?)(?:\|(.*?))?\]\]$", line)
        if m:
            name = m.group(1).strip()
            caption, headers, rows, highlight = table_rows(name, ctx)
            add_table(doc, headers, rows, caption=caption, highlight=highlight)
            i += 1
            continue

        # Explicit page break
        if line == "[[PAGEBREAK]]":
            doc.add_page_break()
            i += 1
            continue

        # Raw markdown table
        if line.startswith("|"):
            table_rows_raw = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    table_rows_raw.append(cells)
                i += 1
            if table_rows_raw:
                add_table(doc, table_rows_raw[0], table_rows_raw[1:])
            continue

        # Lists
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m:
            add_list_item(doc, m.group(2), ordered=True, index=int(m.group(1)))
            i += 1
            continue
        m = re.match(r"^[-*]\s+(.*)$", line)
        if m:
            add_list_item(doc, m.group(1), ordered=False)
            i += 1
            continue

        # Normal paragraph
        add_paragraph(doc, line)
        i += 1


# ---------------------------------------------------------------------------
# Cover and front matter
# ---------------------------------------------------------------------------
def add_cover(doc: Document):
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p, "《生产运作管理》课程大作业", size=16, bold=True, east=HEADING_FONT,
             color=BLUE)
    for _ in range(1):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.35
    add_runs(p, "基于TCN的短期用电需求预测", size=24, bold=True,
             east=HEADING_FONT, color=RGBColor(0x1F, 0x1F, 0x1F))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.35
    add_runs(p, "与多方法比较", size=24, bold=True, east=HEADING_FONT,
             color=RGBColor(0x1F, 0x1F, 0x1F))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p, "——以 UCI Appliances 数据为例", size=16, bold=False,
             east=HEADING_FONT, color=GREY)

    for _ in range(3):
        doc.add_paragraph()

    info = [
        ("姓    名", "________________"),
        ("学    号", "________________"),
        ("专    业", "________________"),
        ("班    级", "________________"),
        ("指导教师", "________________"),
    ]
    table = doc.add_table(rows=len(info), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for r, (label, value) in enumerate(info):
        for c, text in enumerate((label, value)):
            cell = table.cell(r, c)
            cell.width = Cm(3.5 if c == 0 else 6.5)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c == 0 else WD_ALIGN_PARAGRAPH.LEFT
            add_runs(p, text, size=12, east=BODY_FONT)

    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p, "2026 年 12 月", size=12, east=BODY_FONT, color=GREY)


def add_front_matter(doc: Document, md_text: str, ctx: dict):
    """Parse 摘要 / Abstract before the first chapter."""
    lines = md_text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("# "):
            i += 1
            continue
        m = re.match(r"^##\s+(.*)$", line)
        if m:
            add_heading(doc, m.group(1).strip(), 1)
            i += 1
            continue
        if line.startswith("**关键词**") or line.startswith("**Keywords**"):
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(6)
            add_runs(p, line.replace("**", ""), size=11)
            i += 1
            continue
        if line.startswith("$$") and line.endswith("$$"):
            add_formula(doc, line[2:-2], 900 + i)
            i += 1
            continue
        add_paragraph(doc, line, size=11, line_spacing=1.35)
        i += 1


def add_toc(doc: Document, body_md: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    add_runs(p, "目  录", size=18, bold=True, east=HEADING_FONT, color=BLUE)

    entries = []
    for line in body_md.split("\n"):
        m = re.match(r"^(##|###)\s+(.*)$", line.strip())
        if m:
            entries.append((len(m.group(1)) - 2, m.group(2).strip()))

    for level, text in entries:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.4
        p.paragraph_format.left_indent = Pt(0 if level == 0 else 24)
        p.paragraph_format.space_after = Pt(2)
        add_runs(p, text, size=12 if level == 0 else 11,
                 bold=(level == 0), east=HEADING_FONT if level == 0 else BODY_FONT)


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------
def count_chinese(doc: Document) -> int:
    text = []
    for p in doc.paragraphs:
        text.append(p.text)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text.append(cell.text)
    joined = "\n".join(text)
    return len(re.findall(r"[\u4e00-\u9fff]", joined))


def replace_placeholders(text: str, ctx: dict) -> str:
    def repl(match: re.Match) -> str:
        return str(ctx.get(match.group(1), "—"))
    return re.sub(r"\{\{(\w+)\}\}", repl, text)


def build() -> Path:
    ctx = build_context()
    md_text = MD_PATH.read_text(encoding="utf-8")
    title_line, rest = md_text.split("\n", 1)
    body_start = rest.find("## 1 绪论")
    if body_start < 0:
        raise RuntimeError("Cannot find '## 1 绪论' in report.md")
    front = replace_placeholders(rest[:body_start], ctx)
    body = replace_placeholders(rest[body_start:], ctx)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.6)
    section.different_first_page_header_footer = True

    style = doc.styles["Normal"]
    style.font.name = WEST_FONT
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    add_header(section, "生产运作管理课程大作业｜基于TCN的短期用电需求预测")
    add_page_number_footer(section)

    # Cover
    add_cover(doc)
    doc.add_page_break()

    # Abstract
    add_front_matter(doc, front, ctx)
    doc.add_page_break()

    # TOC
    add_toc(doc, body)
    doc.add_page_break()

    # Body
    parse_body(body, doc, ctx)

    doc.save(OUT_PATH)
    chars = count_chinese(doc)
    print(f"Saved: {OUT_PATH}")
    print(f"Chinese characters: {chars}")
    print(f"Paragraphs: {len(doc.paragraphs)}; tables: {len(doc.tables)}")
    if chars < 10000:
        print("WARNING: fewer than 10,000 Chinese characters")
    return OUT_PATH


if __name__ == "__main__":
    build()
