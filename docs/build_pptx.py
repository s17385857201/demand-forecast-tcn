"""Build the 20-slide defence deck from the experiment outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".venv-libs").exists():
    sys.path.insert(0, str(ROOT / ".venv-libs"))

import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement

RES = ROOT / "outputs" / "results"
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "docs" / "生产运作管理大作业答辩.pptx"

NAVY = RGBColor(0x1F, 0x4E, 0x79)
BLUE = RGBColor(0x2E, 0x75, 0xB6)
LIGHT = RGBColor(0xDE, 0xEB, 0xF7)
PALE = RGBColor(0xF2, 0xF6, 0xFB)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
GREY = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x1F, 0x1F, 0x1F)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x54, 0x82, 0x35)
FONT = "Microsoft YaHei"

MODEL_LABELS = {
    "TCN": "TCN", "BPMLP": "BP-MLP", "XGBoost": "XGBoost", "RandomForest": "随机森林",
    "ARIMA": "ARIMA", "HoltWinters": "Holt-Winters", "MovingAverage": "移动平均",
    "LinearRegression": "多元线性回归", "SeasonalNaive": "季节朴素法",
    "RandomWalk": "随机游走",
}


def read_csv(name: str) -> pd.DataFrame:
    path = RES / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def read_json(name: str) -> dict:
    path = RES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fmt(v, d=2) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(v) else f"{v:.{d}f}"


def set_run_font(run, size=18, bold=False, color=DARK, name=FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = OxmlElement("a:ea")
        rpr.append(ea)
    ea.set("typeface", name)


def textbox(slide, x, y, w, h, text, size=18, bold=False, color=DARK,
            align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.15):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    lines = str(text).split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        set_run_font(run, size=size, bold=bold, color=color)
    return box


def bullets(slide, x, y, w, h, items, size=16, color=DARK, spacing=1.15):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = spacing
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = f"• {item}"
        set_run_font(run, size=size, color=color)
    return box


def rect(slide, x, y, w, h, fill=LIGHT, line=None, radius=False):
    shape_type = 1 if not radius else 5
    from pptx.enum.shapes import MSO_SHAPE
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    shape.shadow.inherit = False
    return shape


def add_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def header(slide, title, subtitle=None, page=None):
    rect(slide, 0, 0, 13.333, 0.9, fill=NAVY)
    textbox(slide, 0.5, 0.18, 11.5, 0.55, title, size=26, bold=True, color=WHITE)
    if subtitle:
        textbox(slide, 0.55, 0.95, 12.2, 0.35, subtitle, size=12, color=GREY)
    if page is not None:
        textbox(slide, 12.35, 7.12, 0.7, 0.25, str(page), size=10, color=GREY,
                align=PP_ALIGN.RIGHT)
    textbox(slide, 0.5, 7.12, 8.0, 0.25,
            "《生产运作管理》课程大作业｜第6章 需求预测", size=9, color=GREY)


def add_image_fit(slide, path, x, y, w, h):
    if not path.exists():
        textbox(slide, x, y, w, 0.4, f"[缺少图片 {path.name}]", size=12, color=ORANGE)
        return
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    tw, th = iw * scale, ih * scale
    slide.shapes.add_picture(str(path), Inches(x + (w - tw) / 2),
                             Inches(y + (h - th) / 2),
                             width=Inches(tw), height=Inches(th))


def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=10,
              header_fill=NAVY, highlight_rows=None):
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x),
                                         Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)
    for c, h_text in enumerate(headers):
        cell = table.cell(0, c)
        cell.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = str(h_text)
        set_run_font(run, size=font_size, bold=True, color=WHITE)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    highlight_rows = set(highlight_rows or [])
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r + 1, c)
            cell.text = ""
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if r in highlight_rows else WHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(value)
            set_run_font(run, size=font_size, color=DARK,
                         bold=(r in highlight_rows))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return table


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build():
    summary = read_json("summary.json")
    metrics = read_csv("metrics_test.csv")
    dm = read_csv("dm_tests.csv")
    peak = read_csv("peak_valley.csv")
    ablation = read_csv("ablation.csv")
    reserve = read_csv("reserve.csv")
    cost = read_csv("asymmetric_cost.csv")
    importance = read_csv("feature_importance_tcn.csv")

    ann = metrics[metrics["model"] == "TCN"].iloc[0] if len(metrics) and "TCN" in metrics["model"].values else None
    best = metrics.sort_values("RMSE").iloc[0] if len(metrics) else None
    ann_rank = int(np.where(metrics["model"].values == "TCN")[0][0]) + 1 if ann is not None else "—"
    n_models = len(metrics)

    def get(model, key):
        sub = metrics[metrics["model"] == model]
        return float(sub.iloc[0][key]) if len(sub) else np.nan

    def imp(model, key="RMSE"):
        base = get(model, key)
        return (base - float(ann[key])) / base * 100 if ann is not None and np.isfinite(base) else np.nan

    def pval(model):
        sub = dm[dm["comparison"] == f"TCN vs {model}"]
        return float(sub.iloc[0]["p_value"]) if len(sub) else np.nan

    def one_hour(model):
        sub = reserve[(reserve["model"] == model) & (reserve["lead_minutes"] == 60)]
        return float(sub.iloc[0]["reserve"]) if len(sub) else np.nan

    def cost_of(model):
        sub = cost[cost["model"] == model]
        return float(sub.iloc[0]["total_cost"]) if len(sub) else np.nan

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ------------------------------------------------------------------
    # 1 Cover
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    rect(slide, 0, 0, 13.333, 7.5, fill=NAVY)
    rect(slide, 0.9, 2.05, 0.12, 2.2, fill=ORANGE)
    textbox(slide, 1.2, 1.55, 11.2, 0.4, "《生产运作管理》课程大作业", size=16,
            color=RGBColor(0xBD, 0xD7, 0xEE))
    textbox(slide, 1.2, 2.05, 11.0, 1.0,
            "基于TCN的短期用电需求预测", size=34, bold=True, color=WHITE)
    textbox(slide, 1.2, 3.02, 11.0, 0.75,
            "与多方法比较", size=30, bold=True, color=WHITE)
    textbox(slide, 1.2, 3.9, 11.0, 0.45,
            "——以 UCI Appliances 数据为例", size=18,
            color=RGBColor(0xBD, 0xD7, 0xEE))
    textbox(slide, 1.2, 5.2, 5.2, 0.35, "第6章 需求预测", size=14, color=WHITE)
    textbox(slide, 1.2, 5.6, 5.2, 0.35, "姓名：____________", size=12, color=WHITE)
    textbox(slide, 1.2, 5.95, 5.2, 0.35, "学号：____________", size=12, color=WHITE)
    textbox(slide, 9.2, 6.7, 3.5, 0.35, "2026年12月", size=12, color=WHITE,
            align=PP_ALIGN.RIGHT)
    notes(slide, "各位老师好，我的课程大作业题目是《基于TCN的短期用电需求预测与多方法比较》，"
                 "以UCI Appliances数据为例，对应教材第6章需求预测。")

    # ------------------------------------------------------------------
    # 2 Outline
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "汇报提纲", "从问题、数据、方法到证据与应用", 2)
    items = [
        ("01", "研究背景与问题", "需求预测为何是运作管理的起点"),
        ("02", "数据与特征", "19,735条、29列、10分钟粒度"),
        ("03", "方法与实验", "TCN + 5个对照 + 严格协议"),
        ("04", "结果与证据", "精度、显著性、消融、重要性"),
        ("05", "应用与结论", "备用容量、非对称成本、展望"),
    ]
    for i, (num, title, desc) in enumerate(items):
        y = 1.55 + i * 1.02
        textbox(slide, 0.75, y, 0.65, 0.6, num, size=26, bold=True, color=ORANGE)
        textbox(slide, 1.45, y, 4.2, 0.45, title, size=20, bold=True, color=NAVY)
        textbox(slide, 5.6, y + 0.05, 7.0, 0.4, desc, size=14, color=GREY)
    notes(slide, "汇报分为五个部分：背景、数据、方法、结果、应用。")

    # ------------------------------------------------------------------
    # 3 Background
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "研究背景：预测是运作管理的起点", "预测误差会沿供应链放大，形成牛鞭效应", 3)
    cards = [
        ("为什么预测", "产能、库存、排班、交付\n都以未来需求为输入", NAVY),
        ("为什么难", "强日周期 + 周末效应\n+ 天气与设备突变", BLUE),
        ("为什么现在", "智能电表与楼宇系统\n提供高频、多属性数据", ORANGE),
    ]
    for i, (title, body, color) in enumerate(cards):
        x = 0.6 + i * 4.2
        rect(slide, x, 1.55, 3.9, 1.65, fill=PALE, line=color, radius=True)
        textbox(slide, x + 0.25, 1.7, 3.4, 0.4, title, size=18, bold=True, color=color)
        textbox(slide, x + 0.25, 2.15, 3.4, 0.9, body, size=12, color=DARK)
    rect(slide, 0.6, 3.55, 12.1, 0.85, fill=LIGHT, radius=True)
    textbox(slide, 0.85, 3.68, 11.7, 0.6,
            "核心问题：TCN相对课本定量方法，精度提升多少？提升来自哪里？是否统计显著？",
            size=17, bold=True, color=NAVY)
    bullets(slide, 0.8, 4.75, 11.8, 1.8, [
        "课本方法：移动平均、Holt-Winters、ARIMA、多元线性回归——可解释、易部署，但难以同时处理非线性和多外生变量。",
        "神经网络：从数据中学习非线性映射，但需要特征工程、训练技巧和严格的防泄漏设计。",
        "本文不做“方法崇拜”，而是在同一数据、同一划分、同一协议下做可复现的比较。",
    ], size=13)
    notes(slide, "背景强调三点：预测是运作管理的输入；高频多变量数据使问题更难也更有价值；"
                 "本文关注的是可复现的证据，而不是单一的最优数字。")

    # ------------------------------------------------------------------
    # 4 Literature
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "文献脉络与研究缺口", "三条方法脉络最终汇聚到“预测—决策—评估”闭环", 4)
    cols = [
        ("统计时间序列", ["Box-Jenkins ARIMA", "指数平滑 / Holt-Winters", "M4竞赛：组合方法更稳健"], NAVY),
        ("机器学习", ["TCN与通用逼近", "随机森林 / XGBoost", "特征工程决定上限"], BLUE),
        ("能源预测", ["Appliances数据集", "概率负荷预测", "预测的决策价值"], ORANGE),
    ]
    for i, (title, items, color) in enumerate(cols):
        x = 0.55 + i * 4.25
        rect(slide, x, 1.45, 3.95, 3.15, fill=PALE, line=color, radius=True)
        textbox(slide, x + 0.2, 1.58, 3.5, 0.4, title, size=17, bold=True, color=color)
        bullets(slide, x + 0.2, 2.05, 3.55, 2.3, items, size=12)
    rect(slide, 0.55, 4.9, 12.2, 1.55, fill=LIGHT, radius=True)
    textbox(slide, 0.8, 5.0, 11.8, 0.35, "研究缺口", size=15, bold=True, color=ORANGE)
    textbox(slide, 0.8, 5.38, 11.7, 1.0,
            "① 缺少与课本方法的逐项对照与统计检验；② 预测误差很少转化为备用容量/成本；"
            "③ 高频数据下的防泄漏、消融与残差诊断常被忽略。",
            size=12, color=DARK)
    notes(slide, "文献从统计时序、机器学习、能源预测三条线展开，指出现有课程设计常见的三个缺口，"
                 "本文分别用5+1对比、DM检验、备用容量和消融实验来回应。")

    # ------------------------------------------------------------------
    # 5 Data
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "数据：UCI Appliances Energy Prediction", "一栋低能耗建筑、4.5个月、10分钟粒度", 5)
    stats = [
        ("19,735", "观测条数"),
        ("29", "原始列数"),
        ("10 min", "采样间隔"),
        ("4.5 个月", "时间跨度"),
        ("97.7 Wh", "目标均值"),
        ("60 Wh", "目标中位数"),
    ]
    for i, (value, label) in enumerate(stats):
        x = 0.55 + (i % 3) * 2.35
        y = 1.45 + (i // 3) * 1.15
        rect(slide, x, y, 2.1, 0.95, fill=PALE, line=LIGHT, radius=True)
        textbox(slide, x + 0.1, y + 0.08, 1.9, 0.45, value, size=20, bold=True,
                color=NAVY, align=PP_ALIGN.CENTER)
        textbox(slide, x + 0.1, y + 0.58, 1.9, 0.3, label, size=10, color=GREY,
                align=PP_ALIGN.CENTER)
    textbox(slide, 7.65, 1.45, 5.1, 0.35, "字段分组", size=15, bold=True, color=NAVY)
    table_rows = [
        ["目标", "Appliances 用电量", "Wh"],
        ["室内环境", "T1—T9 / RH_1—RH_9", "°C / %"],
        ["室外天气", "T_out / RH_out / 风速 / 能见度", "多种"],
        ["其他", "灯光、气压、露点", "Wh / mm Hg / °C"],
        ["剔除", "rv1、rv2 随机变量", "—"],
    ]
    add_table(slide, 7.65, 1.85, 5.1, 2.6, ["类别", "字段", "单位"],
              table_rows, [1.0, 3.0, 1.1], font_size=9)
    rect(slide, 0.55, 4.0, 6.8, 2.35, fill=LIGHT, radius=True)
    textbox(slide, 0.8, 4.12, 6.3, 0.35, "数据质量", size=15, bold=True, color=NAVY)
    bullets(slide, 0.8, 4.5, 6.3, 1.8, [
        "无缺失值，时间戳无重复",
        "目标右偏：均值 97.7 > 中位数 60",
        "少量高能耗事件，保留而非删除",
        "剔除两个随机变量，避免噪声",
    ], size=11)
    rect(slide, 7.65, 4.6, 5.1, 1.75, fill=PALE, line=ORANGE, radius=True)
    textbox(slide, 7.9, 4.72, 4.6, 0.35, "为什么用它", size=14, bold=True, color=ORANGE)
    textbox(slide, 7.9, 5.1, 4.6, 1.1,
            "29个原始属性、近2万条记录，满足“≥5000条、≥20属性”；\n"
            "目标具有日周期、周末效应和天气驱动，适合方法对比。",
            size=10.5, color=DARK)
    notes(slide, "数据部分是硬指标：19,735条、29列、10分钟粒度，满足作业要求。"
                 "目标右偏，所以后面同时看RMSE、MAE和MAPE。")

    # ------------------------------------------------------------------
    # 6 EDA
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "探索性分析：强日周期 + 强随机", "波形每天相似但不重复，峰值受天气与事件影响", 6)
    add_image_fit(slide, FIG / "fig01_target_series.png", 0.45, 1.35, 7.1, 5.25)
    add_image_fit(slide, FIG / "fig02_distribution.png", 7.75, 1.45, 5.1, 2.55)
    bullets(slide, 7.8, 4.25, 4.95, 2.3, [
        "日周期：144个10分钟观测",
        "周周期：工作日与周末波形不同",
        "右偏分布：峰值事件拉长右尾",
        "分小时箱线图：傍晚离散度最大",
    ], size=11)
    notes(slide, "左图是全样本与最后21天放大图，右图是分布与分小时箱线图。"
                 "结论是：日周期明显，但日与日之间不重复，需要外生变量和非线性模型。")

    # ------------------------------------------------------------------
    # 7 Features
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "特征工程：76维、五个特征块", "所有特征在t时刻可观测，目标为t+1时刻需求", 7)
    blocks = [
        ("日历", "13", "小时/星期/月份\n周期正余弦", NAVY),
        ("滞后", "10", "10分钟—2天\n自相关", BLUE),
        ("滚动", "24", "均值/标准差\n最小/最大", RGBColor(0x2F, 0x55, 0x97)),
        ("差分", "4", "10分钟/1小时\n1天/2天", RGBColor(0x8F, 0xAA, 0xDC)),
        ("外生", "25", "室内温湿度\n室外天气", ORANGE),
    ]
    for i, (title, dim, desc, color) in enumerate(blocks):
        x = 0.5 + i * 2.5
        rect(slide, x, 1.55, 2.25, 2.2, fill=PALE, line=color, radius=True)
        textbox(slide, x + 0.15, 1.68, 1.95, 0.4, title, size=16, bold=True,
                color=color, align=PP_ALIGN.CENTER)
        textbox(slide, x + 0.15, 2.08, 1.95, 0.55, dim, size=30, bold=True,
                color=color, align=PP_ALIGN.CENTER)
        textbox(slide, x + 0.12, 2.7, 2.0, 0.9, desc, size=10, color=DARK,
                align=PP_ALIGN.CENTER)
    rect(slide, 0.5, 4.1, 12.3, 0.7, fill=LIGHT, radius=True)
    textbox(slide, 0.75, 4.22, 11.8, 0.4,
            "合计 76 维 ｜ 滚动窗口先 shift(1)，标准化器只在训练集拟合 ｜ 杜绝未来信息泄漏",
            size=15, bold=True, color=NAVY)
    bullets(slide, 0.75, 5.1, 11.9, 1.5, [
        "滞后特征让模型直接利用短期自相关；滚动统计刻画局部水平、波动和峰值风险。",
        "外生特征提供天气和室内环境信息；日历特征负责日周期、周周期和季节。",
        "没有使用目标未来时刻的统计量，也没有使用测试集均值/方差。",
    ], size=12)
    notes(slide, "特征工程是本文的主要工作量之一。76维分成五块，每一块都有明确的作用。"
                 "防泄漏的关键是shift(1)和先划分后标准化。")

    # ------------------------------------------------------------------
    # 8 Task & split
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "预测任务与数据划分", "一步预测：用t时刻信息预测t+1时刻需求", 8)
    textbox(slide, 0.65, 1.35, 12.0, 0.5,
            "ŷ(t+1) = f( 日历(t+1), y(t), y(t-1), …, 传感器(t) )",
            size=24, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    segments = [
        ("训练集 70%", "13,612条", "拟合 + 早停", NAVY, 3.2),
        ("验证集 15%", "2,917条", "超参数选择", BLUE, 5.7),
        ("测试集 15%", "2,917条", "最终评价（一次）", ORANGE, 8.2),
    ]
    for label, n, use, color, x in segments:
        rect(slide, x, 2.35, 2.3, 1.55, fill=color, radius=True)
        textbox(slide, x + 0.1, 2.45, 2.1, 0.35, label, size=13, bold=True,
                color=WHITE, align=PP_ALIGN.CENTER)
        textbox(slide, x + 0.1, 2.85, 2.1, 0.35, n, size=18, bold=True,
                color=WHITE, align=PP_ALIGN.CENTER)
        textbox(slide, x + 0.1, 3.3, 2.1, 0.35, use, size=10, color=WHITE,
                align=PP_ALIGN.CENTER)
    textbox(slide, 3.2, 4.1, 8.6, 0.4, "时间顺序 →", size=12, color=GREY,
            align=PP_ALIGN.RIGHT)
    rect(slide, 0.65, 4.65, 12.0, 1.75, fill=PALE, line=LIGHT, radius=True)
    textbox(slide, 0.9, 4.78, 5.6, 0.35, "防泄漏五条军规", size=14, bold=True, color=NAVY)
    bullets(slide, 0.9, 5.15, 5.6, 1.2, [
        "先划分，再标准化",
        "滚动窗口先 shift(1)",
        "ARIMA/HW 用真实观测更新",
        "测试集只使用一次",
    ], size=10.5)
    textbox(slide, 6.9, 4.78, 5.4, 0.35, "评价层次", size=14, bold=True, color=NAVY)
    bullets(slide, 6.9, 5.15, 5.4, 1.2, [
        "点预测：RMSE/MAE/MAPE/R²",
        "不确定性：Bootstrap 95%CI",
        "显著性：DM + Wilcoxon",
        "机制：消融 + 置换重要性",
    ], size=10.5)
    notes(slide, "任务定义是一步预测，提前10分钟。划分是70/15/15，严格按时间顺序。"
                 "测试集只使用一次，所有标准化只在训练集拟合。")

    # ------------------------------------------------------------------
    # 9 TCN architecture
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "TCN结构：因果卷积 + 膨胀卷积 + 残差块",
           "输入72步×76维序列；6个残差块，理论感受野253步，约42小时", 9)
    rect(slide, 0.6, 1.28, 12.1, 0.38, fill=LIGHT, radius=True)
    textbox(slide, 0.8, 1.34, 11.7, 0.28,
            f"参数量约 {fmt(summary.get('tcn_n_parameters', 0) / 10000, 1)} 万 ｜ 6个残差块（12层卷积） ｜ 回看72步 ｜ Dropout 0.1 ｜ AdamW ｜ 3种子集成",
            size=11, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    blocks = [
        ("输入\n72×76", LIGHT), ("1×1\n投影", PALE), ("R1\nd=1", LIGHT),
        ("R2\nd=2", LIGHT), ("R3\nd=4", LIGHT), ("R4\nd=8", LIGHT),
        ("R5\nd=16", LIGHT), ("R6\nd=32", LIGHT), ("1×1\n输出", PALE),
        ("末步\n预测", ORANGE),
    ]
    for i, (label, fill) in enumerate(blocks):
        col, row = i % 5, i // 5
        x = 0.55 + col * 2.52
        y = 1.8 + row * 1.38
        rect(slide, x, y, 1.95, 0.95, fill=fill, line=NAVY, radius=True)
        textbox(slide, x + 0.05, y + 0.14, 1.85, 0.7, label, size=12, bold=True,
                color=WHITE if fill == ORANGE else NAVY, align=PP_ALIGN.CENTER)
        if col < 4:
            slide.shapes.add_connector(1, Inches(x + 1.96), Inches(y + 0.47),
                                       Inches(x + 2.5), Inches(y + 0.47)).line.color.rgb = ORANGE
    textbox(slide, 0.65, 4.65, 12.0, 0.35,
            "每个残差块：两层因果空洞卷积 → ReLU → Dropout → 残差连接 → ReLU", size=12,
            bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    bullets(slide, 0.75, 5.05, 12.0, 1.8, [
        "因果卷积：左侧填充、右侧不填充，t时刻输出只依赖t及以前，结构上防止未来信息泄漏。",
        "空洞卷积：膨胀系数1→2→4→8→16→32，参数不变而感受野指数扩大；总感受野 R=1+2(K−1)Σd=253步。",
        "残差连接：H(x)=F(x)+x，让12层卷积稳定训练；每个块学习对已有表示的修正。",
    ], size=10.5)
    notes(slide, "TCN结构分为输入投影、6个残差块和输出头。每个残差块含两层因果空洞卷积；"
                 "膨胀系数1、2、4、8、16、32，理论感受野253步约42小时。因果卷积是防泄漏的关键。")

    # ------------------------------------------------------------------
    # 10 Training strategy
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "训练策略：让TCN稳定收敛", "回看窗口 + 残差深度 + 正则化 + 多种子集成", 10)
    items = [
        ("回看窗口72步", "约12小时历史\n显式输入序列"),
        ("6个残差块", "12层因果卷积\n感受野253步"),
        ("AdamW", "lr=1e-3\nweight_decay=1e-4"),
        ("Dropout 0.1", "随机失活\n控制过拟合"),
        ("早停 + 降学习率", "验证RMSE\n耐心15轮"),
        ("3种子集成", "平均预测\n降低方差"),
    ]
    for i, (title, desc) in enumerate(items):
        x = 0.55 + (i % 3) * 4.15
        y = 1.45 + (i // 3) * 1.36
        rect(slide, x, y, 3.85, 1.18, fill=PALE, line=BLUE, radius=True)
        textbox(slide, x + 0.18, y + 0.1, 3.4, 0.35, title, size=14, bold=True, color=NAVY)
        textbox(slide, x + 0.18, y + 0.45, 3.4, 0.62, desc, size=10, color=DARK)
    rect(slide, 0.55, 4.25, 12.2, 1.25, fill=LIGHT, radius=True)
    textbox(slide, 0.8, 4.35, 11.8, 0.3, "验证集调参：4组TCN配置（单种子，30轮上限）", size=12,
            bold=True, color=ORANGE)
    tuning = read_csv("tcn_tuning.csv")
    if len(tuning):
        tuning = tuning.sort_values("val_rmse")
        rows = [[r["config"], fmt(r["lookback"], 0), fmt(r["hidden_channels"], 0),
                 fmt(r["dropout"], 2), fmt(r["val_rmse"], 2)] for _, r in tuning.head(4).iterrows()]
        add_table(slide, 0.8, 4.68, 8.3, 0.75,
                  ["配置", "回看", "隐藏", "Dropout", "验证RMSE"], rows,
                  [3.3, 0.8, 0.8, 0.9, 1.3], font_size=8.5, highlight_rows=[0])
    textbox(slide, 9.3, 4.7, 3.3, 0.8,
            f"选中：回看{summary.get('tcn_config', {}).get('lookback', 72)} / "
            f"隐藏{summary.get('tcn_config', {}).get('hidden_channels', 48)} / 6块\n"
            f"3种子集成后测试RMSE={fmt(ann['RMSE'])}",
            size=10, color=DARK)
    textbox(slide, 0.65, 6.25, 12.0, 0.55,
            "训练/验证/测试窗口严格按时间切分：训练目标只落在训练段，验证与测试窗口只使用各自时刻及以前的信息；"
            "标准化器只在训练集拟合。",
            size=9.5, color=GREY, align=PP_ALIGN.CENTER)
    notes(slide, "训练策略：72步回看、6个残差块、AdamW、Dropout 0.1、早停与降学习率、3种子集成。"
                 "4组配置在验证集上比较后选中B配置，测试集只评一次。")

    # ------------------------------------------------------------------
    # 11 5+1 design
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "5+1 实验设计：TCN主算法 + 五个核心对照", "统一数据、统一划分、统一评价", 11)
    tcfg = summary.get("tcn_config", {})
    rows = [
        ["TCN", "主算法", f"回看{tcfg.get('lookback', 72)}×76，6个残差块，隐藏{tcfg.get('hidden_channels', 48)}，"
                        f"Dropout {tcfg.get('dropout', 0.1)}，3种子"],
        ["BP-MLP", "浅层对照", "256-128-64，3种子（原主算法）"],
        ["移动平均", "课本对照1", f"窗口N={summary.get('ma_window', 3)}（验证集选择）"],
        ["Holt-Winters", "课本对照2", "加法模型，周期144，L-BFGS-B优化"],
        ["ARIMA", "课本对照3", "AIC选择阶数，滚动一步滤波"],
        ["多元线性回归", "课本对照4", "OLS，标准化特征"],
        ["随机森林", "课本对照5", "100棵树，固定配置"],
        ["XGBoost", "强基线参照", "1200棵树，早停60轮"],
        ["季节朴素/随机游走", "弱基线参照", "周期性/持续性基准"],
    ]
    add_table(slide, 0.6, 1.45, 12.1, 4.55,
              ["模型", "角色", "关键配置"], rows, [2.5, 2.2, 7.4], font_size=9.5,
              highlight_rows=[0])
    textbox(slide, 0.6, 6.2, 12.1, 0.55,
            "评价：RMSE、MAE、MAPE、sMAPE、R² + Bootstrap 95%CI + DM/Wilcoxon + 消融 + 置换重要性",
            size=12, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    notes(slide, "5+1是：TCN为主，移动平均、Holt-Winters、ARIMA、多元回归、随机森林为5个核心对照，"
                 "原BP-MLP作为浅层对照，XGBoost、季节朴素、随机游走作为补充参照。")

    # ------------------------------------------------------------------
    # 12 Overall results
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "整体结果：TCN进入第一梯队", f"测试集 RMSE={fmt(ann['RMSE'])}，排名 {ann_rank}/{n_models}", 12)
    if len(metrics):
        table = metrics.sort_values("RMSE").head(9)
        rows = [[MODEL_LABELS.get(r["model"], r["model"]), fmt(r["RMSE"]), fmt(r["MAE"]),
                 fmt(r["MAPE(%)"]), fmt(r["R2"], 4)] for _, r in table.iterrows()]
        add_table(slide, 0.55, 1.45, 7.0, 4.9, ["模型", "RMSE", "MAE", "MAPE(%)", "R²"],
                  rows, [2.2, 1.2, 1.2, 1.2, 1.2], font_size=10,
                  highlight_rows=[i for i, r in enumerate(table.itertuples()) if r.model == "TCN"])
    add_image_fit(slide, FIG / "fig08_model_comparison.png", 7.8, 1.45, 5.1, 3.4)
    textbox(slide, 7.8, 5.0, 5.1, 1.4,
            f"• TCN RMSE 比移动平均低 {fmt(imp('MovingAverage'))}%\n"
            f"• 比 Holt-Winters 低 {fmt(imp('HoltWinters'))}%\n"
            f"• 比 ARIMA 低 {fmt(imp('ARIMA'))}%\n"
            f"• 与 XGBoost 差距 {fmt(imp('XGBoost'))}%",
            size=11, color=DARK)
    notes(slide, "整体结果表按RMSE排序。TCN进入第一梯队，与XGBoost、ARIMA接近，"
                 "明显优于移动平均和Holt-Winters。")

    # ------------------------------------------------------------------
    # 13 Textbook comparison
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "与课本方法对比：RMSE改善明显，MAE有取舍", "相对移动平均、Holt-Winters、ARIMA、线性回归", 13)
    models = ["MovingAverage", "HoltWinters", "ARIMA", "LinearRegression", "TCN"]
    labels = [MODEL_LABELS[m] for m in models]
    values = [get(m, "RMSE") for m in models]
    max_v = max(values) * 1.15
    rect(slide, 6.85, 2.1, 5.95, 4.3, fill=PALE, line=LIGHT, radius=True)
    for i, (label, value) in enumerate(zip(labels, values)):
        x = 7.1 + i * 1.1
        h = 3.25 * value / max_v
        color = ORANGE if label == "TCN" else BLUE
        rect(slide, x, 6.05 - h, 0.82, h, fill=color)
        textbox(slide, x - 0.2, 6.05 - h - 0.3, 1.2, 0.25, fmt(value), size=9,
                bold=True, color=DARK, align=PP_ALIGN.CENTER)
        textbox(slide, x - 0.25, 6.12, 1.3, 0.45, label, size=8, color=DARK,
                align=PP_ALIGN.CENTER)
    rect(slide, 0.6, 1.35, 12.1, 0.65, fill=LIGHT, radius=True)
    textbox(slide, 0.8, 1.45, 11.8, 0.4,
            f"RMSE 改进：vs 移动平均 {fmt(imp('MovingAverage'))}% ｜ vs Holt-Winters {fmt(imp('HoltWinters'))}% ｜ "
            f"vs ARIMA {fmt(imp('ARIMA'))}% ｜ vs 线性回归 {fmt(imp('LinearRegression'))}%",
            size=12, bold=True, color=NAVY)
    textbox(slide, 0.6, 2.15, 5.9, 0.35, "DM检验 p 值（TCN vs 对照）", size=11,
            bold=True, color=ORANGE)
    p_rows = [[MODEL_LABELS[m], fmt(pval(m), 3),
               "显著" if np.isfinite(pval(m)) and pval(m) < 0.05 else "不显著"]
              for m in ["MovingAverage", "HoltWinters", "ARIMA", "LinearRegression"]]
    add_table(slide, 0.6, 2.55, 5.95, 1.55, ["对照", "p值", "结论"], p_rows,
              [2.1, 1.8, 1.8], font_size=9)
    bullets(slide, 0.65, 4.35, 5.95, 2.1, [
        "移动平均只使用最近3期，无法利用天气和日历信息。",
        "Holt-Winters建模日周期，但参数全局，难以条件化响应。",
        "ARIMA不显式建模144期日周期，也不使用外生变量。",
        "线性回归只能捕捉线性关系，难以表达温度—需求的U形关系。",
    ], size=9.5)
    notes(slide, "与课本方法对比是本文的核心。柱状图按RMSE排序，TCN最低。"
                 "DM检验说明相对移动平均和Holt-Winters显著，相对ARIMA和线性回归的显著性要如实报告。")

    # ------------------------------------------------------------------
    # 14 Strong baselines
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "与机器学习基线对比：TCN略优于XGBoost，RF外推较弱", "特征工程是共同增益来源，但树模型对分布漂移更敏感", 14)
    rows = []
    for m in ["TCN", "BPMLP", "RandomForest", "XGBoost"]:
        if m in metrics["model"].values:
            rows.append([MODEL_LABELS[m], fmt(get(m, "RMSE")), fmt(get(m, "MAE")),
                         fmt(pval(m), 3) if m != "TCN" else "—"])
    add_table(slide, 0.65, 1.55, 6.2, 2.1, ["模型", "RMSE", "MAE", "DM p值"], rows,
              [2.2, 1.3, 1.3, 1.2], font_size=10.5,
              highlight_rows=[i for i, r in enumerate(rows) if r[0] == "TCN"])
    rect(slide, 7.15, 1.55, 5.55, 2.1, fill=PALE, line=ORANGE, radius=True)
    textbox(slide, 7.35, 1.68, 5.1, 0.35, "如何解读", size=14, bold=True, color=ORANGE)
    textbox(slide, 7.35, 2.05, 5.1, 1.45,
            f"TCN 与 XGBoost 的 RMSE 相差 {fmt(imp('XGBoost'))}%，DM p={fmt(pval('XGBoost'), 3)}，统计上不显著；\n"
            "随机森林在测试期误差明显偏高，提示分布漂移风险；\n"
            "TCN 的 RMSE 优于 BP-MLP，但 MAE 更高——更深网络并非全面胜出。",
            size=10.0, color=DARK)
    bullets(slide, 0.7, 4.05, 11.9, 2.3, [
        "随机森林：bagging 降方差，对噪声稳健，但分段常数预测在强外推场景下可能失效。",
        "XGBoost：boosting 降偏差，特征交互强，是表格数据的强基线；与TCN差距不显著。",
        "TCN：多层因果卷积学习长感受野时序模式；但MAE/MAPE高于BP-MLP和ARIMA。",
        "选择建议：评价指标（RMSE vs MAE）、成本方向、部署成本与可解释性共同决定模型选型。",
    ], size=10.5)
    notes(slide, "与机器学习基线对比要诚实：TCN和XGBoost在同一RMSE量级，DM检验不显著；"
                 "TCN的RMSE优于BP-MLP，但MAE更高。贡献不是宣称TCN天下第一，而是给出可复现的对比和机制解释。")

    # ------------------------------------------------------------------
    # 15 Error by hour
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "分时段误差：峰值时段是主战场", "各模型在傍晚峰值误差最大；TCN的峰值MAE并非最低", 15)
    add_image_fit(slide, FIG / "fig09_error_by_hour.png", 0.5, 1.35, 7.5, 4.9)
    if len(peak):
        rows = [[MODEL_LABELS.get(r["model"], r["model"]), fmt(r["peak_mae"]),
                 fmt(r["offpeak_mae"])] for _, r in peak.iterrows()]
        add_table(slide, 8.2, 1.55, 4.6, 3.6, ["模型", "峰值MAE", "非峰值MAE"], rows,
                  [1.9, 1.35, 1.35], font_size=9,
                  highlight_rows=[i for i, r in enumerate(peak.itertuples()) if r.model == "TCN"])
    textbox(slide, 8.2, 5.1, 4.6, 1.3,
            "峰值时段（7—9点、18—21点）误差更大；\n"
            "TCN峰值MAE高于BP-MLP和ARIMA，低于HW、移动平均和XGBoost；\n"
            "TCN的RMSE优势更多来自其它样本的大误差下降。",
            size=9.5, color=DARK)
    notes(slide, "分时段误差图说明：凌晨误差小，傍晚峰值误差大。TCN峰值MAE为35.77，"
                 "低于Holt-Winters/移动平均/XGBoost，但高于BP-MLP和ARIMA，不能笼统说TCN峰值更强。")

    # ------------------------------------------------------------------
    # 16 Ablation
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "消融实验：历史需求信息贡献最大", "去掉一个特征块，观察RMSE如何变化", 16)
    add_image_fit(slide, FIG / "fig11_ablation.png", 0.5, 1.35, 6.4, 4.9)
    if len(ablation):
        rows = [[r["variant"], str(int(r["n_features"])), fmt(r["rmse"]), fmt(r["mae"])]
                for _, r in ablation.iterrows()]
        add_table(slide, 7.15, 1.55, 5.6, 2.6, ["配置", "特征数", "RMSE", "MAE"], rows,
                  [2.5, 1.0, 1.05, 1.05], font_size=9, highlight_rows=[0])
    ab = ablation.set_index("variant") if len(ablation) else None
    if ab is not None:
        abl_text = (
            f"完整单种子 {fmt(ab.loc['完整模型','rmse'])}；去掉滞后/滚动/差分后升至 {fmt(ab.loc['去掉滞后/滚动特征','rmse'])}；\n"
            f"去掉外生后 {fmt(ab.loc['去掉外生传感器特征','rmse'])}（略降，冗余）；去掉日历后 {fmt(ab.loc['去掉日历特征','rmse'])}（上升，日历重要）；\n"
            f"浅层TCN {fmt(ab.loc['浅层TCN（3个残差块）','rmse'])} 略优于完整单种子，但3种子集成 {fmt(ann['RMSE'])} 最好。"
        )
    else:
        abl_text = "消融结果见 ablation.csv。"
    textbox(slide, 7.15, 4.25, 5.6, 2.1, abl_text, size=9.5, color=DARK)
    notes(slide, "消融实验回答“提升来自哪里”。历史需求特征和日历特征重要，外生特征冗余；"
                 "浅层TCN在单种子消融中略优，说明更深并不必然更好；完整3种子集成表现最好。")

    # ------------------------------------------------------------------
    # 17 Feature importance
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "特征重要性：差分、滞后与日历节律", "置换重要性：打乱一个特征通道后RMSE的增加量", 17)
    add_image_fit(slide, FIG / "fig10_feature_importance.png", 0.5, 1.35, 7.0, 5.0)
    imp_items = []
    for _, row in importance.head(6).iterrows():
        imp_items.append(f"{row['feature']}：RMSE +{row['importance']:.2f} Wh")
    imp_items += [
        "差分/滞后特征占主导，说明历史需求的变化与水平最关键。",
        "slot/dow等日历编码进入前列；温度特征相对较低。",
        "树模型与TCN的排序不完全一致，反映归纳偏置差异。",
        "重要性只用于解释，不用于测试集调参。",
    ]
    bullets(slide, 7.85, 1.55, 4.95, 5.0, imp_items, size=10.0)
    notes(slide, "置换重要性在验证集上计算，打乱一个特征通道后看RMSE增加量。"
                 "TCN排名靠前的是diff_1、diff_6、diff_288、diff_144、lag_144等历史需求特征，"
                 "日历编码也有贡献，而温度特征相对较低，与消融结果一致。")

    # ------------------------------------------------------------------
    # 18 Application
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "运作应用：从预测精度到备用容量与成本", "把误差翻译成决策指标", 18)
    add_image_fit(slide, FIG / "fig12_reserve.png", 0.45, 1.35, 7.2, 4.9)
    if len(cost):
        rows = [[MODEL_LABELS.get(r["model"], r["model"]), fmt(r["total_cost"])]
                for _, r in cost.sort_values("total_cost").head(5).iterrows()]
        add_table(slide, 7.9, 1.55, 4.9, 2.6, ["模型", "期望成本"], rows,
                  [3.0, 1.9], font_size=10,
                  highlight_rows=[i for i, r in enumerate(cost.sort_values("total_cost").head(5).itertuples())
                                  if r.model == "TCN"])
    textbox(slide, 7.9, 4.35, 4.9, 2.0,
            f"1小时备用容量：TCN {fmt(one_hour('TCN'))} Wh，ARIMA {fmt(one_hour('ARIMA'))} Wh；TCN低于ARIMA但高于XGBoost。\n"
            f"非对称成本（c_u=3, c_o=1）：TCN {fmt(cost_of('TCN'))}，ARIMA {fmt(cost_of('ARIMA'))}，XGBoost {fmt(cost_of('XGBoost'))}。\n"
            f"TCN过预测更多，成本高于ARIMA/XGBoost但低于BP-MLP。",
            size=9.5, color=DARK)
    notes(slide, "应用部分把RMSE翻译成备用容量和非对称成本。TCN备用容量低于ARIMA，但过预测更多，"
                 "非对称成本高于ARIMA和XGBoost、低于BP-MLP；RMSE排名不等于成本排名。")

    # ------------------------------------------------------------------
    # 19 Conclusions
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "结论与展望", "五点结论、三点局限、三个方向", 19)
    textbox(slide, 0.65, 1.4, 5.8, 0.35, "主要结论", size=15, bold=True, color=NAVY)
    bullets(slide, 0.65, 1.8, 5.8, 3.6, [
        f"TCN 测试集 RMSE={fmt(ann['RMSE'])}、R²={fmt(ann['R2'], 4)}，RMSE 排名 {ann_rank}/{n_models}；但 MAE/MAPE 并非最优。",
        f"相对移动平均/Holt-Winters/ARIMA/线性回归 RMSE 降低 {fmt(imp('MovingAverage'))}%/{fmt(imp('HoltWinters'))}%/{fmt(imp('ARIMA'))}%/{fmt(imp('LinearRegression'))}%；与XGBoost差异不显著（p={fmt(pval('XGBoost'), 3)}）。",
        "相对BP-MLP：RMSE降低1.89%，但MAE更高；深度不是全面胜出。",
        "消融：历史需求与日历特征重要，外生特征冗余；浅层TCN单种子略优。",
        "TCN备用容量低于ARIMA，但成本高于ARIMA/XGBoost、低于BP-MLP。",
    ], size=9.7)
    textbox(slide, 6.9, 1.4, 5.8, 0.35, "局限与展望", size=15, bold=True, color=ORANGE)
    bullets(slide, 6.9, 1.8, 5.8, 3.6, [
        "单一建筑、4.5个月，外部有效性有限。",
        "一步预测，未评估多步误差累积。",
        "点预测，缺少预测区间与概率校准。",
        "展望：LSTM/Transformer、多步预测、分位数回归、迁移学习。",
    ], size=10.5)
    rect(slide, 0.65, 5.65, 12.0, 0.9, fill=LIGHT, radius=True)
    textbox(slide, 0.9, 5.78, 11.5, 0.6,
            "一句话总结：TCN不是万能的。它在RMSE/大误差意义下优于课本方法和BP-MLP，"
            "但MAE/MAPE和成本并非全面胜出；方法适配比“更深”更重要。",
            size=12, bold=True, color=NAVY)
    notes(slide, "结论五点，局限三点，展望三个方向。最后一句话是全文的落脚点：方法适配，而非方法崇拜。")

    # ------------------------------------------------------------------
    # 20 References / thanks
    # ------------------------------------------------------------------
    slide = add_slide(prs)
    header(slide, "主要参考文献", "完整40篇见Word报告", 20)
    refs = [
        "[1] 陈荣秋, 马士华, 崔南方, 关旭. 生产运作管理(第7版). 机械工业出版社, 2025.",
        "[36] Oord A V D, et al. WaveNet: a generative model for raw audio. arXiv:1609.03499, 2016.",
        "[37] Bai S, Kolter J Z, Koltun V. An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. arXiv:1803.01271, 2018.",
        "[38] He K, Zhang X, Ren S, et al. Deep residual learning for image recognition. CVPR, 2016.",
        "[9] Hyndman R J, Athanasopoulos G. Forecasting: Principles and Practice. OTexts, 2021.",
        "[13] Candanedo L M, Feldheim V, Deramaix D. Data driven prediction models of energy use of appliances. Energy and Buildings, 2017.",
        "[14] Breiman L. Random forests. Machine Learning, 2001.",
        "[16] Diebold F X, Mariano R S. Comparing predictive accuracy. JBES, 1995.",
    ]
    for i, ref in enumerate(refs):
        textbox(slide, 0.6, 1.35 + i * 0.55, 12.1, 0.5, ref, size=9.5, color=DARK)
    rect(slide, 0.6, 6.0, 12.1, 0.75, fill=NAVY, radius=True)
    textbox(slide, 0.9, 6.12, 11.5, 0.5, "感谢各位老师，请批评指正！", size=18, bold=True,
            color=WHITE, align=PP_ALIGN.CENTER)
    notes(slide, "以上是主要参考文献，完整40篇在Word报告中。感谢各位老师。")

    prs.save(OUT)
    print(f"Saved: {OUT}")
    print(f"Slides: {len(prs.slides)}")


if __name__ == "__main__":
    build()
