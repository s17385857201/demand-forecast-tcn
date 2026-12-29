"""Build the Word report in the layout of the course journal template.

Source narrative: ``docs/report.md`` and the real experiment outputs.
Layout:            ``template-work/课程作业模板.doc`` (two-column paper).

The builder keeps the original course-report builder untouched.  It reads the
same narrative and results, renumbers the seven parts as 0-6, converts all
display and inline mathematics to native Word (OMML) equations, redraws wide
tables as three-line tables, and uses the compact greyscale figures produced by
``docs/build_journal_figures.py``.
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".venv-libs", ROOT, ROOT / "docs"):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

import build_report as legacy
from build_report import build_context, replace_placeholders, table_rows

DOCS = ROOT / "docs"
OUT_PATH = DOCS / "生产运作管理大作业报告.docx"
FIG_DIR = ROOT / "outputs" / "figures_journal"
RES = ROOT / "outputs" / "results"

SONG = "宋体"
HEI = "黑体"
TIMES = "Times New Roman"

BODY_PT = 10.5
BODY_LINE_PT = 15.75
COL_SPACE_TWIPS = 422
CONTENT_W_CM = 17.1
COL_W_CM = 8.18

# Full-width (通栏) exhibits.  All other exhibits sit inside one column.
WIDE_TABLES = {"model_config", "metrics_test", "dm", "ablation", "tcn_tuning"}
WIDE_FIGURES = {
    "fig00_technical_route.png",
    "fig03_correlation.png",
    "fig05_pred_vs_actual.png",
    "fig12_reserve.png",
}
FIG_WIDTH_CM = {
    "fig00_technical_route.png": 16.8,
    "fig01_target_series.png": 7.9,
    "fig02_distribution.png": 7.9,
    "fig03_correlation.png": 12.0,
    "fig05_pred_vs_actual.png": 16.8,
    "fig06_scatter.png": 7.6,
    "fig07_residuals.png": 7.9,
    "fig09_error_by_hour.png": 7.9,
    "fig10_feature_importance.png": 7.9,
    "fig11_ablation.png": 7.9,
    "fig12_reserve.png": 16.8,
}
# Column widths (cm) for each table.  Row heights remain automatic.
TABLE_WIDTHS = {
    "dataset_fields": [1.75, 3.20, 1.35, 1.70],
    "descriptive": [1.70, 1.26, 1.26, 1.26, 1.26, 1.26],
    "feature_blocks": [1.25, 3.90, 0.85, 2.00],
    "split": [1.20, 1.95, 3.25, 1.60],
    "model_config": [3.00, 9.50, 4.50],
    "metrics_test": [2.40, 1.85, 1.85, 1.95, 1.95, 2.10, 1.25],
    "dm": [2.60, 2.10, 2.10, 2.10, 1.50, 4.00],
    "wilcoxon": [2.20, 3.00, 1.10, 1.70],
    "peak": [2.20, 1.40, 1.50, 1.45, 1.45],
    "ablation": [3.60, 1.50, 1.50, 4.20, 2.00, 2.00, 2.00],
    "reserve": [2.20, 1.45, 1.45, 1.45, 1.45],
    "cost": [2.20, 1.45, 1.55, 1.45, 1.35],
    "tcn_tuning": [4.00, 1.30, 1.60, 3.10, 1.50, 1.70, 1.50, 1.70, 1.50],
    "ma_trials": [4.00, 4.00],
    "arima_orders": [3.00, 2.50, 2.50],
    "rf_trials": [0.95, 1.35, 2.55, 1.85, 1.30],
}

TITLE_LINES = [
    "基于TCN的短期用电需求预测",
    "与多方法比较——以UCI Appliances数据为例",
]

ABSTRACT = (
    "针对楼宇用电需求强周期、强随机和多外生因素耦合的特点，将短期需求预测视为生产运作管理的决策基础，"
    "基于UCI Appliances Energy Prediction数据集（19,735条、29列、10分钟粒度），构建数据清洗、特征工程、"
    "TCN训练、统计检验与运作应用相衔接的研究框架。以72个时间步×76维特征为输入，采用6个残差块、膨胀系数为"
    "1、2、4、8、16、32的因果空洞卷积，结合AdamW、早停和3种子集成，与移动平均、Holt-Winters、ARIMA、"
    "多元线性回归、随机森林5种课本方法及XGBoost、BP-MLP等参照模型，在同一时间顺序划分和一步预测协议下比较。"
    "结果表明，TCN的测试集RMSE为{{TCN_RMSE}}、MAE为{{TCN_MAE}}、MAPE为{{TCN_MAPE}}%、R²为{{TCN_R2}}，"
    "RMSE在{{N_MODELS}}个模型中排名第{{TCN_RANK}}，较移动平均、Holt-Winters、ARIMA和多元线性回归分别降低"
    "{{TCN_VS_MA_RMSE_PCT}}%、{{TCN_VS_HW_RMSE_PCT}}%、{{TCN_VS_ARIMA_RMSE_PCT}}%和"
    "{{TCN_VS_MLR_RMSE_PCT}}%；但MAE与MAPE并非最优，DM检验下相对XGBoost的差异不显著（p={{DM_XGB_P}}）。"
    "消融与置换重要性表明历史差分和滞后特征贡献最大。将误差转化为备用容量和非对称成本后，TCN的1小时备用为"
    "{{RESERVE_TCN_1H}} Wh，低于ARIMA的{{RESERVE_ARIMA_1H}} Wh；在$c_u=3$、$c_o=1$下期望成本为"
    "{{COST_TCN}}，高于ARIMA的{{COST_ARIMA}}和XGBoost的{{COST_XGB}}。研究表明，TCN在平方误差上具有优势，"
    "但方法选择还需结合误差结构、统计显著性与决策成本综合判断。"
)

KEYWORDS = [
    "需求预测", "时序卷积网络（TCN）", "因果卷积", "Holt-Winters",
    "ARIMA", "随机森林", "生产运作管理",
]

CLC = "TP183；F273"

OLD_STRUCTURE = (
    "全文共七章。第1章介绍研究背景、文献综述、研究内容和技术路线；第2章阐述需求预测、课本定量方法、"
    "TCN、评价指标与统计检验的理论基础；第3章介绍数据集、数据质量、描述性统计和探索性分析；第4章给出"
    "预测任务定义、特征工程、数据划分、模型配置和评价协议；第5章报告整体精度、与课本方法及机器学习基线的"
    "对比、统计检验、分时段误差、消融实验、特征重要性和残差诊断；第6章把预测结果应用于备用容量、峰谷运行"
    "和非对称成本；第7章总结结论、局限与展望。附录给出代码结构、主要超参数和补充结果。"
)
NEW_STRUCTURE = (
    "全文由前言、理论基础、数据与探索性分析、特征工程与实验设计、实验结果与分析、运作管理应用以及结论与展望"
    "七个部分构成。前言介绍研究背景、文献综述、研究内容和技术路线；理论基础部分阐述需求预测、课本定量方法、"
    "TCN、评价指标与统计检验；数据与探索性分析部分介绍数据集、数据质量、描述性统计和探索性分析；特征工程与"
    "实验设计部分给出预测任务定义、特征工程、数据划分、模型配置和评价协议；实验结果与分析部分报告整体精度、"
    "与课本方法及机器学习基线的对比、统计检验、分时段误差、消融实验、特征重要性和残差诊断；运作管理应用部分"
    "把预测结果应用于备用容量、峰谷运行和非对称成本；结论与展望部分总结主要结论、研究局限与未来方向。附录"
    "给出代码结构、主要超参数和补充结果。"
)

# Three display formulae are split at their natural join, and the cost formula is
# written in compact form with U_t / O_t defined immediately afterwards.
FORMULA_REPLACEMENTS = {
    14: [
        r"\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{t=1}^{n}e_t^2}",
        r"\mathrm{MAE}=\frac{1}{n}\sum_{t=1}^{n}|e_t|",
    ],
    15: [
        r"\mathrm{MAPE}=\frac{100}{n}\sum_{t=1}^{n}\left|\frac{e_t}{y_t}\right|",
        r"\mathrm{sMAPE}=\frac{100}{n}\sum_{t=1}^{n}\frac{2|e_t|}{|y_t|+|\hat{y}_t|}",
    ],
    18: [
        r"\hat{y}_{t+1}=f(F_t)",
        r"F_t=\{\mathrm{calendar}_{t+1},\ y_t,y_{t-1},\ldots,\ \mathrm{sensor}_t\}",
    ],
    19: [
        r"C=\frac{1}{n}\sum_{t=1}^{n}\left(c_u U_t+c_o O_t\right)",
    ],
}

# Chinese references in the template are followed by an English translation.
REF_TRANSLATIONS = {
    1: "CHEN Rongqiu, MA Shihua, CUI Nanfang, GUAN Xu. Production and operations management: 7th ed[M]. Beijing: China Machine Press, 2025.",
    2: "CHEN Rongqiu, MA Shihua. Production and operations management: 6th ed[M]. Beijing: China Machine Press, 2017.",
    26: "ZHOU Zhihua. Machine learning[M]. Beijing: Tsinghua University Press, 2016.",
    27: "LI Hang. Statistical learning methods: 2nd ed[M]. Beijing: Tsinghua University Press, 2019.",
    28: "MA Shihua, LIN Yong. Supply chain management: 5th ed[M]. Beijing: China Machine Press, 2016.",
    34: "LIU Sifeng, DANG Yaoguo, FANG Zhigeng, et al. Grey system theory and its applications: 5th ed[M]. Beijing: Science Press, 2010.",
    35: "WANG Zhenlong. Time series analysis[M]. Beijing: China Statistics Press, 2000.",
}

MML2OMML_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL"),
    Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"),
    Path(r"C:\Program Files (x86)\Microsoft Office\Office16\MML2OMML.XSL"),
    Path(r"C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL"),
]

_MATH_TOOLS = None
_OMML_CACHE: dict[tuple[str, int], etree._Element] = {}


def _math_tools():
    """Return (latex2mathml.convert, MML2OMML XSLT) or None if unavailable."""
    global _MATH_TOOLS
    if _MATH_TOOLS is not None:
        return _MATH_TOOLS or None
    _MATH_TOOLS = False
    try:
        from latex2mathml.converter import convert
        xsl_path = next((p for p in MML2OMML_CANDIDATES if p.exists()), None)
        if xsl_path is not None:
            xslt = etree.XSLT(etree.parse(str(xsl_path)))
            _MATH_TOOLS = (convert, xslt)
    except Exception as exc:  # pragma: no cover - graceful fallback
        print(f"WARNING: native equations disabled: {exc}")
    return _MATH_TOOLS or None


def latex_to_omml(latex: str, size_pt: float = BODY_PT):
    """Convert LaTeX to a native Word OMML element (or return None)."""
    tools = _math_tools()
    if tools is None:
        return None
    convert, xslt = tools
    key = (latex, int(round(size_pt * 2)))
    if key not in _OMML_CACHE:
        try:
            mathml = convert(latex)
            result = xslt(etree.fromstring(mathml.encode("utf-8")))
            root = result.getroot()
            if root is None:
                raise ValueError("empty OMML result")
            half_points = str(int(round(size_pt * 2)))
            for mr in root.iter(qn("m:r")):
                rpr = OxmlElement("w:rPr")
                rfonts = OxmlElement("w:rFonts")
                rfonts.set(qn("w:ascii"), "Cambria Math")
                rfonts.set(qn("w:hAnsi"), "Cambria Math")
                rpr.append(rfonts)
                sz = OxmlElement("w:sz")
                sz.set(qn("w:val"), half_points)
                rpr.append(sz)
                szcs = OxmlElement("w:szCs")
                szcs.set(qn("w:val"), half_points)
                rpr.append(szcs)
                old = mr.find(qn("w:rPr"))
                if old is not None:
                    mr.remove(old)
                insert_at = len(mr)
                for idx, child in enumerate(mr):
                    if child.tag == qn("m:t"):
                        insert_at = idx
                        break
                mr.insert(insert_at, rpr)
            _OMML_CACHE[key] = root
        except Exception as exc:
            print(f"WARNING: formula conversion failed for {latex!r}: {exc}")
            _OMML_CACHE[key] = None
    cached = _OMML_CACHE[key]
    return copy.deepcopy(cached) if cached is not None else None


def _set_run(run, size=BODY_PT, bold=False, east=SONG, west=TIMES,
             color: RGBColor | None = None, italic=False):
    run.font.name = west
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), west)
    rfonts.set(qn("w:hAnsi"), west)
    rfonts.set(qn("w:eastAsia"), east)
    rfonts.set(qn("w:cs"), west)


def _spacing(paragraph, line_pt=BODY_LINE_PT, before=0, after=0,
             rule="atLeast"):
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.line_spacing = Pt(line_pt)
    p_pr = paragraph._p.get_or_add_pPr()
    spacing = p_pr.find(qn("w:spacing"))
    if spacing is None:  # pragma: no cover - python-docx always creates it
        raise RuntimeError("w:spacing was not created")
    spacing.set(qn("w:lineRule"), rule)
    return paragraph


def _no_grid(paragraph):
    p_pr = paragraph._p.get_or_add_pPr()
    adjust = OxmlElement("w:adjustRightInd")
    adjust.set(qn("w:val"), "0")
    snap = OxmlElement("w:snapToGrid")
    snap.set(qn("w:val"), "0")
    tail = (
        "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
        "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
        "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle",
        "w:rPr", "w:sectPr", "w:pPrChange",
    )
    p_pr.insert_element_before(adjust, "w:snapToGrid", *tail)
    p_pr.insert_element_before(snap, *tail)


def _normalise_caption(text: str) -> str:
    return re.sub(r"^([图表])([A-Z]?\d+)\s+", r"\1\2  ", text.strip())


def _add_bottom_border(paragraph, double: bool = False):
    p_pr = paragraph._p.get_or_add_pPr()
    old = p_pr.find(qn("w:pBdr"))
    if old is not None:
        p_pr.remove(old)
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "double" if double else "single")
    bottom.set(qn("w:color"), "auto")
    bottom.set(qn("w:sz"), "4" if double else "6")
    bottom.set(qn("w:space"), "1")
    pbdr.append(bottom)
    p_pr.insert_element_before(
        pbdr,
        "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
        "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
        "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
        "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
        "w:textDirection", "w:textAlignment", "w:textboxTightWrap",
        "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr",
        "w:pPrChange",
    )


def _set_cell_margins(cell, top=20, bottom=20, left=45, right=45):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.insert_element_before(
            tc_mar,
            "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark",
            "w:headers", "w:cellIns", "w:cellDel", "w:cellMerge", "w:tcPrChange",
        )
    for tag, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def _shade_cell(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_table_borders(table):
    """Remove all table-level rules; three rules are set on individual cells."""
    tbl_pr = table._tbl.tblPr
    old = tbl_pr.find(qn("w:tblBorders"))
    if old is not None:
        tbl_pr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "nil")
        node.set(qn("w:sz"), "0")
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), "auto")
        borders.append(node)
    tbl_pr.insert_element_before(
        borders,
        "w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption",
        "w:tblDescription", "w:tblPrChange",
    )


def _set_three_line_borders(table):
    """Top and bottom rules of the data table (header rule is per cell)."""
    tbl_pr = table._tbl.tblPr
    old = tbl_pr.find(qn("w:tblBorders"))
    if old is not None:
        tbl_pr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge, val, size in (
        ("top", "single", "12"), ("left", "nil", "0"),
        ("bottom", "single", "12"), ("right", "nil", "0"),
        ("insideH", "nil", "0"), ("insideV", "nil", "0"),
    ):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), val)
        node.set(qn("w:sz"), size)
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), "auto")
        borders.append(node)
    tbl_pr.insert_element_before(
        borders,
        "w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption",
        "w:tblDescription", "w:tblPrChange",
    )


def _set_cell_rule(cell, *, top: str | None = None,
                   bottom: str | None = None):
    """Set only the horizontal rules of a cell (size in eighths of a point)."""
    tc_pr = cell._tc.get_or_add_tcPr()
    old = tc_pr.find(qn("w:tcBorders"))
    if old is not None:
        tc_pr.remove(old)
    if top is None and bottom is None:
        return
    tc_borders = OxmlElement("w:tcBorders")
    for edge, size in (("top", top), ("bottom", bottom)):
        if size is None:
            continue
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), size)
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), "auto")
        tc_borders.append(node)
    tc_pr.insert_element_before(
        tc_borders,
        "w:shd", "w:noWrap", "w:tcMar", "w:textDirection",
        "w:tcFitText", "w:vAlign", "w:hideMark", "w:headers",
        "w:cellIns", "w:cellDel", "w:cellMerge", "w:tcPrChange",
    )


def _set_header_bottom(paragraph, double: bool = False):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    _set_run(paragraph.add_run(" "), size=1, east=SONG)
    _add_bottom_border(paragraph, double=double)


class JournalReport:
    def __init__(self, ctx: dict):
        self.ctx = ctx
        self.doc = Document()
        self.formula_no = 0
        self.old_formula_no = 0
        self.current_cols = 1
        self.figure_count = 0
        self.table_count = 0
        self._init_document()

    # ------------------------------------------------------------------ layout
    def _configure_section(self, section, cols: int):
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.15)
        section.bottom_margin = Cm(2.15)
        section.left_margin = Cm(1.95)
        section.right_margin = Cm(1.95)
        section.header_distance = Cm(1.35)
        section.footer_distance = Cm(1.27)
        sect_pr = section._sectPr
        cols_el = sect_pr.xpath("./w:cols")
        if cols_el:
            cols_el = cols_el[0]
        else:
            cols_el = OxmlElement("w:cols")
            sect_pr.append(cols_el)
        cols_el.set(qn("w:num"), str(cols))
        cols_el.set(qn("w:space"), str(COL_SPACE_TWIPS if cols == 2 else 720))
        self.current_cols = cols

    def _init_document(self):
        doc = self.doc
        style = doc.styles["Normal"]
        style.font.name = TIMES
        style.font.size = Pt(BODY_PT)
        rpr = style._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        rfonts.set(qn("w:ascii"), TIMES)
        rfonts.set(qn("w:hAnsi"), TIMES)
        rfonts.set(qn("w:eastAsia"), SONG)
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(0)

        section = doc.sections[0]
        self._configure_section(section, 1)
        section.header.is_linked_to_previous = False
        header = section.header.paragraphs[0]
        header.text = ""
        _set_header_bottom(header)
        for footer in (section.footer, section.first_page_footer):
            footer.is_linked_to_previous = False
            for p in footer.paragraphs:
                p.text = ""

        props = doc.core_properties
        props.title = "基于TCN的短期用电需求预测与多方法比较——以UCI Appliances数据为例"
        props.subject = "《生产运作管理》第6章需求预测课程大作业（模板版）"
        props.author = "TCN Course Project"
        props.keywords = "需求预测；TCN；因果卷积；Holt-Winters；ARIMA；随机森林；生产运作管理"
        props.comments = "按课程论文模板排版：双栏正文、原生公式、三线表、灰度插图。"

    def _shrink_break_paragraph(self):
        p = self.doc.paragraphs[-1]
        _spacing(p, line_pt=1, rule="exact")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)

    def _switch_columns(self, cols: int):
        if cols == self.current_cols:
            return
        section = self.doc.add_section(WD_SECTION.CONTINUOUS)
        self._configure_section(section, cols)
        self._shrink_break_paragraph()

    # ---------------------------------------------------------------- rich text
    def _add_omml_inline(self, paragraph, latex: str, size: float):
        omml = latex_to_omml(latex, size_pt=size)
        if omml is not None:
            paragraph._p.append(omml)
        else:
            run = paragraph.add_run(legacy.latex_inline_to_text(latex))
            _set_run(run, size=size, east=SONG)

    def add_rich_text(self, paragraph, text: str, size=BODY_PT, bold=False,
                      east=SONG, color: RGBColor | None = None):
        """Add text supporting **bold**, $inline math$ and `code` spans."""
        text = text.replace("`", "")
        for chunk in re.split(r"(\*\*.*?\*\*)", text):
            if not chunk:
                continue
            chunk_bold = bold
            if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
                chunk = chunk[2:-2]
                chunk_bold = True
            for token in re.split(r"(\$[^$]+\$)", chunk):
                if not token:
                    continue
                if token.startswith("$") and token.endswith("$") and len(token) > 2:
                    self._add_omml_inline(paragraph, token[1:-1], size)
                else:
                    run = paragraph.add_run(token)
                    _set_run(run, size=size, bold=chunk_bold, east=east, color=color)

    # ------------------------------------------------------------------ cover
    def add_front_matter(self):
        doc = self.doc
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _spacing(p, line_pt=28, before=4, after=2, rule="exact")
        for idx, line in enumerate(TITLE_LINES):
            if idx:
                p.add_run().add_break(WD_BREAK.LINE)
            run = p.add_run(line)
            _set_run(run, size=22, bold=False, east=HEI, west=HEI)

        spacer = doc.add_paragraph()
        _spacing(spacer, line_pt=7, rule="exact")

        abstract_text = replace_placeholders(ABSTRACT, self.ctx)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _spacing(p, line_pt=14.5, before=0, after=3, rule="atLeast")
        _no_grid(p)
        run = p.add_run("摘要：")
        _set_run(run, size=9, bold=False, east=HEI)
        self.add_rich_text(p, abstract_text, size=9, east=SONG)

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _spacing(p, line_pt=14.5, before=1, after=2, rule="atLeast")
        _no_grid(p)
        run = p.add_run("关键词：")
        _set_run(run, size=9, bold=False, east=HEI)
        run = p.add_run("；".join(KEYWORDS))
        _set_run(run, size=9, east=SONG)

        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _spacing(p, line_pt=14.5, before=1, after=7, rule="atLeast")
        _no_grid(p)
        run = p.add_run("中图分类号：")
        _set_run(run, size=9, bold=False, east=HEI)
        run = p.add_run(CLC)
        _set_run(run, size=9, east=TIMES, west=TIMES)

    # ------------------------------------------------------------------ headings
    def _map_heading(self, text: str, markdown_level: int) -> str:
        text = text.strip()
        if text.startswith("附录"):
            return text
        if markdown_level == 2:
            m = re.match(r"^(\d+)\s+(.*)$", text)
            if not m:
                return text
            old = int(m.group(1))
            rest = m.group(2).strip()
            if old == 1:
                rest = "前言" if rest == "绪论" else rest
            return f"{old - 1}  {rest}"
        m = re.match(r"^(\d+)((?:\.\d+)+)\s+(.*)$", text)
        if not m:
            return text
        old_first = int(m.group(1))
        rest = m.group(2) + "  " + m.group(3).strip()
        return f"{old_first - 1}{rest}"

    def add_heading(self, text: str, markdown_level: int):
        mapped = self._map_heading(text, markdown_level)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.first_line_indent = Pt(0)
        if markdown_level == 2:  # first-level heading: 四号宋体
            _spacing(p, line_pt=22, before=10, after=4, rule="atLeast")
            run = p.add_run(mapped)
            _set_run(run, size=14, bold=False, east=SONG)
        elif markdown_level == 3:  # second-level: 五号黑体, number bold
            _spacing(p, line_pt=16, before=7, after=2, rule="atLeast")
            m = re.match(r"^([\d.]+)\s+(.*)$", mapped)
            if m and not mapped.startswith("附录"):
                run = p.add_run(m.group(1) + "  ")
                _set_run(run, size=BODY_PT, bold=True, east=SONG)
                run = p.add_run(m.group(2))
                _set_run(run, size=BODY_PT, bold=False, east=HEI, west=HEI)
            else:
                run = p.add_run(mapped)
                _set_run(run, size=BODY_PT, bold=False, east=HEI, west=HEI)
        else:  # third-level: 五号黑体
            _spacing(p, line_pt=15.75, before=5, after=1, rule="atLeast")
            run = p.add_run(mapped)
            _set_run(run, size=BODY_PT, bold=False, east=HEI, west=HEI)
        _no_grid(p)

    # ------------------------------------------------------------------ body
    def add_body_paragraph(self, text: str):
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Pt(21.25)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        _spacing(p, line_pt=BODY_LINE_PT, before=0, after=0, rule="atLeast")
        _no_grid(p)
        self.add_rich_text(p, text, size=BODY_PT, east=SONG)

    def add_formula(self, latex: str):
        self.formula_no += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_together = True
        _spacing(p, line_pt=18, before=4, after=4, rule="atLeast")
        _no_grid(p)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(4.09), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(8.05), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        omml = latex_to_omml(latex, size_pt=10.0)
        if omml is not None:
            p._p.append(omml)
        else:
            run = p.add_run(legacy.latex_inline_to_text(latex))
            _set_run(run, size=10, east=SONG)
        run = p.add_run(f"\t({self.formula_no})")
        _set_run(run, size=10, east=SONG, west=TIMES)

    def add_figure(self, filename: str, caption: str):
        path = FIG_DIR / filename
        if not path.exists():
            path = ROOT / "outputs" / "figures" / filename
        if filename == "fig12_reserve.png":
            caption = "图11  1小时提前期下各模型备用容量与覆盖率"
        wide = filename in WIDE_FIGURES
        if wide:
            self._switch_columns(1)
        self.figure_count += 1
        width = FIG_WIDTH_CM.get(filename, 7.9)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # Picture and caption live in ONE paragraph so Word cannot orphan them.
        p.paragraph_format.keep_together = True
        p.paragraph_format.first_line_indent = Pt(0)
        _spacing(p, line_pt=12, before=4, after=4, rule="atLeast")
        run = p.add_run()
        if path.exists():
            run.add_picture(str(path), width=Cm(width))
        else:
            fallback = ROOT / "outputs" / "figures" / filename
            if fallback.exists():
                run.add_picture(str(fallback), width=Cm(min(width, 15.2)))
            else:
                run = p.add_run(f"[缺少图片：{filename}]")
                _set_run(run, size=BODY_PT, east=SONG)
        p.add_run().add_break(WD_BREAK.LINE)
        _set_run(p.add_run(_normalise_caption(caption)), size=9, east=SONG)
        if wide:
            self._switch_columns(2)

    def add_table(self, name: str, caption: str):
        caption, headers, rows, highlight = table_rows(name, self.ctx)
        wide = name in WIDE_TABLES
        if wide:
            self._switch_columns(1)
        self.table_count += 1

        widths = TABLE_WIDTHS.get(name, [8.0 / len(headers)] * len(headers))
        total_width = sum(widths)

        # One borderless, unsplittable outer row wraps the caption and the
        # nested data table.  Word may otherwise orphan a caption or split a
        # table immediately after its header even when keep-with-next is set.
        outer = self.doc.add_table(rows=1, cols=1)
        outer.style = self.doc.styles["Normal Table"]
        outer.alignment = WD_TABLE_ALIGNMENT.CENTER
        outer.autofit = False
        _set_table_borders(outer)
        outer_row = outer.rows[0]
        outer_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        outer_col = outer.columns[0]
        outer_col.width = Cm(total_width)
        outer_cell = outer_row.cells[0]
        outer_cell.width = Cm(total_width)
        _set_cell_margins(outer_cell, top=0, bottom=0, left=0, right=0)

        cap = outer_cell.paragraphs[0]
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(6)
        cap.paragraph_format.space_after = Pt(2)
        cap.paragraph_format.line_spacing = 1.0
        cap.paragraph_format.keep_with_next = True
        self.add_rich_text(cap, _normalise_caption(caption), size=9, east=HEI)

        table = outer_cell.add_table(rows=1, cols=len(headers))
        table.style = self.doc.styles["Normal Table"]
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        _set_three_line_borders(table)

        for row in table.rows:
            tr_pr = row._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
        header_row = table.rows[0]
        tbl_header = OxmlElement("w:tblHeader")
        tbl_header.set(qn("w:val"), "true")
        header_row._tr.get_or_add_trPr().append(tbl_header)

        def fill_cell(cell, value: str, is_header: bool = False, col: int = 0):
            cell.text = ""
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if (is_header or col > 0)
                           else WD_ALIGN_PARAGRAPH.LEFT)
            self.add_rich_text(p, str(value), size=7.5, east=SONG)
            _set_cell_margins(cell)

        for i, h in enumerate(headers):
            fill_cell(header_row.cells[i], str(h), is_header=True, col=i)
            _set_cell_rule(header_row.cells[i], bottom="6")

        for row in rows:
            new_row = table.add_row()
            new_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for i, value in enumerate(row):
                fill_cell(new_row.cells[i], str(value), is_header=False, col=i)

        for col, width in zip(table.columns, widths):
            col.width = Cm(width)
        for row in table.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = Cm(width)

        # The cell must end with a paragraph; keep it from adding a blank line.
        trailing = outer_cell.paragraphs[-1]
        trailing.paragraph_format.space_before = Pt(0)
        trailing.paragraph_format.space_after = Pt(0)
        trailing.paragraph_format.line_spacing = Pt(1)
        _set_run(trailing.add_run(""), size=1, east=SONG)

        # A very small paragraph keeps the following text off the table border.
        spacer = self.doc.add_paragraph()
        _spacing(spacer, line_pt=4, rule="exact")
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.first_line_indent = Pt(0)
        if wide:
            self._switch_columns(2)

    # ------------------------------------------------------------------ parser
    def parse_blocks(self, md_text: str, *, main_part: bool = False):
        for raw in md_text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line == "[[PAGEBREAK]]":
                continue
            if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
                self.old_formula_no += 1
                latex = line[2:-2].strip()
                options = FORMULA_REPLACEMENTS.get(self.old_formula_no, [latex])
                for item in options:
                    self.add_formula(item)
                if main_part and self.old_formula_no == 19:
                    self.add_body_paragraph(
                        "式中，$U_t=\\max(y_t-\\hat{y}_t,0)$为欠预测量，"
                        "$O_t=\\max(\\hat{y}_t-y_t,0)$为过预测量；$c_u=3$、$c_o=1$。"
                    )
                continue

            m = re.match(r"^(#{2,4})\s+(.*)$", line)
            if m:
                self.add_heading(m.group(2).strip(), len(m.group(1)))
                continue

            m = re.match(r"^\[\[FIG:(.*?)\|(.*?)\]\]$", line)
            if m:
                self.add_figure(m.group(1).strip(), m.group(2).strip())
                continue

            m = re.match(r"^\[\[TABLE:(.*?)(?:\|(.*?))?\]\]$", line)
            if m:
                self.add_table(m.group(1).strip(), m.group(2) or "")
                continue

            self.add_body_paragraph(line)

    # ------------------------------------------------------------------ refs
    def add_references(self, refs_text: str):
        entries = re.findall(r"^\[(\d+)\]\s+(.*)$", refs_text, re.MULTILINE)
        if not entries:
            raise RuntimeError("No reference entries found")
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.first_line_indent = Pt(0)
        _spacing(p, line_pt=18, before=10, after=4, rule="atLeast")
        run = p.add_run("参  考  文  献")
        _set_run(run, size=BODY_PT, bold=False, east=HEI, west=HEI)

        for number, text in entries:
            number = int(number)
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Cm(0.78)
            p.paragraph_format.first_line_indent = Cm(-0.78)
            _spacing(p, line_pt=12.5, before=0, after=0.5, rule="atLeast")
            _no_grid(p)
            self.add_rich_text(p, f"[{number}] {text}", size=9, east=SONG)
            if number in REF_TRANSLATIONS:
                t = self.doc.add_paragraph()
                t.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                t.paragraph_format.left_indent = Cm(0.78)
                t.paragraph_format.first_line_indent = Cm(0)
                _spacing(t, line_pt=12.0, before=0, after=1.0, rule="atLeast")
                _no_grid(t)
                self.add_rich_text(t, REF_TRANSLATIONS[number], size=9, east=SONG)

    # ------------------------------------------------------------------ build
    def _adapt_chapter_refs(self, text: str) -> str:
        text = text.replace(OLD_STRUCTURE, NEW_STRUCTURE)
        text = text.replace("本文第6章将", "本文第5章将")
        text = text.replace("本文在第6章把", "本文在第5章把")
        text = text.replace("本文在第6章的分时段", "本文在第5章的分时段")
        text = text.replace("这是第7章展望", "这是第6章展望")
        text = text.replace("第7章会进一步讨论", "第6章会进一步讨论")
        text = text.replace("第4.3节", "第3.3节")
        text = text.replace("5.6节", "4.6节")
        text = text.replace("5.7节", "4.7节")
        return text

    def build(self) -> Path:
        md = legacy.MD_PATH.read_text(encoding="utf-8")
        md = replace_placeholders(md, self.ctx)
        body_all = md[md.find("## 1 绪论"):]
        main_end = body_all.find("## 参考文献")
        app_start = body_all.find("## 附录")
        if min(main_end, app_start) < 0:
            raise RuntimeError("Cannot locate references/appendix")
        main_text = self._adapt_chapter_refs(body_all[:main_end])
        appendix_text = body_all[app_start:]
        refs_text = body_all[main_end:app_start]

        self.add_front_matter()
        self._switch_columns(2)
        self.parse_blocks(main_text, main_part=True)
        self.parse_blocks(appendix_text, main_part=False)
        self.add_references(refs_text)

        self.doc.save(OUT_PATH)
        return OUT_PATH


def count_chinese(doc: Document) -> int:
    # Read the XML text nodes once so merged cells and nested tables are not
    # counted twice (or missed, as with python-docx's cell.text on a wrapper).
    text = "\n".join(t.text or "" for t in doc.element.body.xpath(".//w:t"))
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def main() -> None:
    ctx = build_context()
    report = JournalReport(ctx)
    out = report.build()
    doc = Document(out)
    print(f"Saved: {out}")
    print(f"Chinese characters: {count_chinese(doc)}")
    print(f"Paragraphs: {len(doc.paragraphs)}; tables: {len(doc.tables)}; "
          f"figures: {report.figure_count}; display formulae: {report.formula_no}")
    print(f"OMML equations: {len(doc.element.body.xpath('.//m:oMath'))}; "
          f"inline images: {len(doc.inline_shapes)}; sections: {len(doc.sections)}")


if __name__ == "__main__":
    main()
