"""Build the AI-interaction log required by the course assignment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".venv-libs").exists():
    sys.path.insert(0, str(ROOT / ".venv-libs"))

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

RES = ROOT / "outputs" / "results"
OUT = ROOT / "docs" / "AI交互过程记录.docx"

BODY = "宋体"
HEAD = "黑体"
WEST = "Times New Roman"
BLUE = RGBColor(0x1F, 0x4E, 0x79)
GREY = RGBColor(0x59, 0x59, 0x59)


def read_json(name: str) -> dict:
    path = RES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_csv(name: str) -> pd.DataFrame:
    path = RES / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def font(run, size=11, bold=False, east=BODY, color=None):
    run.font.name = WEST
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), east)
    if color is not None:
        run.font.color.rgb = color


def para(doc, text, size=11, bold=False, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         space_after=4):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.4
    p.paragraph_format.space_after = Pt(space_after)
    p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Pt(22)
    run = p.add_run(text)
    font(run, size=size, bold=bold)
    return p


def heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 9)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    font(run, size=15 if level == 1 else 12.5, bold=True, east=HEAD, color=BLUE)
    return p


def bullet(doc, text, size=10.5):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.left_indent = Pt(20)
    p.paragraph_format.first_line_indent = Pt(-10)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("• " + text)
    font(run, size=size)
    return p


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def table(doc, headers, rows, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    header_pr = t.rows[0]._tr.get_or_add_trPr()
    header_pr.append(OxmlElement("w:cantSplit"))
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    header_pr.append(tbl_header)
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(h))
        font(run, size=size, bold=True, east=HEAD, color=RGBColor(255, 255, 255))
        shade(cell, "1F4E79")
    for row in rows:
        new_row = t.add_row()
        new_row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cells = new_row.cells
        for i, value in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            font(run, size=size)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(3)
    return t


def page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText")
    i.set(qn("xml:space"), "preserve")
    i.text = "PAGE"
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    run._r.append(b)
    run._r.append(i)
    run._r.append(e)
    font(run, size=9)


def build():
    summary = read_json("summary.json")
    metrics = read_csv("metrics_test.csv")
    ann = metrics[metrics["model"] == "TCN"].iloc[0] if len(metrics) else None
    rank = int(np.where(metrics["model"].values == "TCN")[0][0]) + 1 if ann is not None else "—"

    doc = Document()
    s = doc.sections[0]
    s.page_width = Cm(21)
    s.page_height = Cm(29.7)
    s.top_margin = Cm(2.54)
    s.bottom_margin = Cm(2.54)
    s.left_margin = Cm(2.8)
    s.right_margin = Cm(2.6)
    style = doc.styles["Normal"]
    style.font.name = WEST
    style.font.size = Pt(11)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    page_number(s)

    # Cover
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("AI 交互过程记录")
    font(run, size=26, bold=True, east=HEAD, color=BLUE)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("——生产运作管理课程大作业")
    font(run, size=15, east=HEAD, color=GREY)
    for _ in range(5):
        doc.add_paragraph()
    info = [
        ("课程名称", "生产运作管理"),
        ("大作业题目", "基于TCN的短期用电需求预测与多方法比较"),
        ("使用工具", "DeepSeek Harness（deepseek-flash 模型）"),
             ("记录日期", "2026年12月29日（TCN版、模板版）"),
             ("记录范围", "选题、BP版初稿、TCN改版、模板版重排、调参、调试、文档生成全过程"),
    ]
    t = doc.add_table(rows=len(info), cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r, (k, v) in enumerate(info):
        for c, text in enumerate((k, v)):
            cell = t.cell(r, c)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c == 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(text)
            font(run, size=10.5, bold=(c == 0))
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("说明：本记录用于说明 AI 在课程大作业中的辅助过程，不替代学生自己的理解、核验与答辩准备。")
    font(run, size=9, color=GREY)
    doc.add_page_break()

    # 1
    heading(doc, "1 记录说明")
    para(doc, "本记录对应《生产运作管理》（第7版）第6章“需求预测”课程大作业。大作业要求包括："
              "以某一章节为主题、包含至少一种智能算法（以人工神经网络为主）、与课本算法进行5+1对比、"
              "使用不少于5000条且不少于20个属性的真实数据、PyCharm组织程序、约1000行代码、"
              "PPT、不少于10000字的Word报告、不少于20篇参考文献，以及AI交互过程记录。")
    para(doc, "本次工作使用DeepSeek Harness中的deepseek-flash模型作为辅助工具。AI主要承担："
              "章节目录核对、选题菜单生成、工程骨架搭建、代码实现与调试、实验编排、图表与文档排版；"
              "学生主要承担：主题选择、实验数据核验、结果解释、答辩准备与最终提交。")
    para(doc, "本次记录还包含一次重要的算法改版：初稿主算法为三层BP-MLP，用户认为“BP人工神经网络算法较为简单”，"
              "要求推荐深度更高的人工神经网络。AI先后推荐了堆叠LSTM、TCN、GRU等候选，用户最终确认改为TCN。"
              "TCN版保留了原BP-MLP作为浅层对照，并重新训练全部对照模型、重新生成报告、PPT和本记录。")
    para(doc, "为避免“AI代写”争议，本记录保留了关键提示词、AI响应要点、出现的问题与修复过程，"
              "并在第7节列出人工核验清单。所有数值结果均来自本工作区中真实运行的代码输出，"
              "不是AI凭空生成。")

    # 2
    heading(doc, "2 交互阶段总览")
    table(doc,
          ["阶段", "用户输入/目标", "AI主要输出", "对应产物"],
          [
              ["1 需求解析", "课程大作业要求（章节、5+1、数据、四样交付物）", "核对第7版目录；拆解约束；给出执行计划", "需求清单"],
              ["2 选题", "每章一个题目，供挑选", "10个章节题目、数据源、算法对比与可行性", "选题菜单"],
              ["3 主题确认", "先帮我确定一个主题", "定题：第6章需求预测 + UCI Appliances", "题目与数据方案"],
              ["4 环境与数据", "PyCharm组织、数据≥5000条", "下载数据、检查19,735×29、安装依赖", "data/raw/energydata_complete.csv"],
              ["5 编码", "代码1000行左右、含ANN", "BP版工程骨架、BP网络、5个对照、评价与绘图", "src/、run.py"],
              ["6 调试", "保证能跑通、结果可复现", "修复pip、joblib、ARIMA、公式、Word/PPT问题", "可运行工程"],
              ["7 调优", "ANN要与课本方法对比", "BP调参网格、3种子集成、最终全量实验", "outputs/results/"],
              ["8 文档", "PPT、10000字报告、AI记录", "生成BP版docx/pptx并校验", "BP版四件套"],
              ["9 算法升级", "BP较简单，推荐深度更高算法", "推荐LSTM/TCN/GRU；用户确认TCN", "TCN方案"],
              ["10 TCN编码", "保持原要求，改为TCN", "PyTorch TCN：因果卷积、膨胀卷积、残差块", "src/models/tcn.py"],
              ["11 TCN调优", "先验证集选配置", "4组配置网格；选中B-72-h48-6blocks", "tcn_best_config.json"],
              ["12 TCN全量", "重跑5+1并更新四件套", "TCN+9对照、统计检验、消融、报告/PPT/AI记录", "TCN版四件套"],
          ],
          widths=[2.2, 5.0, 5.8, 3.4], size=8.5)

    # 3
    heading(doc, "3 选题过程")
    para(doc, "用户最初给出10个可选章节（4、5、6、7、8、9、10、11、12、15），要求每章生成一个相关题目。"
              "AI先核对了第7版目录：第4章选址与布置、第5章工作设计与作业组织、第6章需求预测、"
              "第7章生产计划、第8章库存管理、第9章MRP、第10章供应链管理、第11章制造业作业计划与控制、"
              "第12章服务业作业计划、第15章精细生产。")
    table(doc,
          ["章节", "候选题目", "数据与可行性", "结论"],
          [
              ["第4章", "区域订单需求预测与配送中心选址", "DataCo 180,519×53；需接选址模型；非UCI", "备选"],
              ["第5章", "作业活动识别与标准工时测算", "UCI HAR 10,299×561；分类任务", "备选"],
              ["第6章", "短期用电需求预测与多方法比较", "UCI Appliances 19,735×29；回归，最贴合课本", "选中"],
              ["第7章", "共享单车综合生产计划与MPS", "Bike Sharing 17,379×17；已有半成品", "备选"],
              ["第8章", "电商多品类需求预测与库存控制", "DataCo 180,519×53", "备选"],
              ["第9章", "零部件需求预测与MRP参数优化", "Online Retail II；需构造BOM", "不优先"],
              ["第10章", "订单延迟风险预测与供应商协同", "DataCo 180,519×53；分类", "备选"],
              ["第11章", "设备故障预警与作业计划调整", "APS 76,000×171；不平衡分类", "备选"],
              ["第12章", "服务需求预测与人员班次优化", "Bike Sharing 17,379×17", "备选"],
              ["第15章", "生产能耗预测与价值流改善", "Steel Energy 35,040×11；属性偏少", "不优先"],
          ],
          widths=[1.7, 5.0, 6.5, 2.0], size=8)
    para(doc, "选择第6章的理由：它是唯一同时满足“UCI原生≥20属性、≥5000条、回归型需求预测、"
              "能与6.3节移动平均/指数平滑/Holt-Winters/ARIMA/回归逐一对标、完全不需要仿真”的题目；"
              "数据属性不需要靠特征工程凑数，报告的理论部分也不会写成通用的机器学习模板。")
    para(doc, "进入TCN改版后，题目变为“基于TCN的短期用电需求预测与多方法比较——以UCI Appliances数据为例”。"
              "章节、数据、5+1要求、报告字数、参考文献数量、PPT页数、代码规模和AI记录要求全部保持不变；"
              "唯一变化是主算法由BP-MLP换为更深的时序卷积网络，并保留原BP-MLP作为浅层对照。")

    # 4
    heading(doc, "4 关键提示词与AI响应")
    table(doc,
          ["序号", "用户提示词（摘要）", "AI响应要点", "产出"],
          [
              ["P1", "课程大作业要求：章节4—12、15；5+1；数据≥5000、≥20属性；四样交付物", "拆解为章节、数据、算法、文档四条约束；核对第7版目录", "需求清单"],
              ["P2", "每章分别生出一个相关题目，供我挑选", "给出10个题目、数据规模、5+1设计、可行性星级", "选题菜单"],
              ["P3", "你先帮我确定一个主题", "定题第6章，说明数据合规性、课本对应、无仿真、代码量", "最终题目"],
              ["P4", "如果为预测需求，数据须达到5000条以上，避开仿真", "选择UCI Appliances 19,735条；强调真实数据与一步预测协议", "数据方案"],
              ["P5", "用PyCharm组织程序，代码1000行左右", "模块化src/、run.py、requirements.txt、README；BP版与TCN版共用工程结构", "工程骨架"],
              ["P6", "满足5+1（主算法对比五个其他算法）", "TCN vs 移动平均、Holt-Winters、ARIMA、线性回归、随机森林；另加XGBoost、BP-MLP", "实验设计"],
              ["P7", "做PPT、写10000字报告、参考文献≥20", "20页PPT、40篇参考文献、16个数据表、11幅图、22个公式（模板版）", "文档"],
              ["P8", "要交AI交互的过程", "生成本记录，保留问题与修复过程", "本文件"],
              ["P9", "BP人工神经网络算法较为简单，推荐深度更高的算法", "对比LSTM/GRU/TCN/Transformer；建议堆叠LSTM，并给出TCN等备选", "深度算法建议"],
              ["P10", "改为TCN后还能完成原要求和找到数据吗", "数据不变：19,735×29；5+1不变；说明TCN架构与风险", "可行性确认"],
              ["P11", "确认，重新生成题目，按原要求完成", "新建demand-forecast-tcn；实现TCN、重跑全部模型、重写文档", "TCN版四件套"],
              ["P12", "把大作业按照课程作业模板.doc的格式改一下", "解析双栏论文模板；改排为0—6章；原生公式、三线表、灰度图", "模板版报告"],
          ],
          widths=[1.2, 5.8, 6.6, 2.2], size=8.5)

    # 5
    heading(doc, "5 代码实现与调试记录")
    para(doc, "工程采用PyCharm可识别的目录结构：run.py为入口，src/下分config、data_loader、preprocess、"
              "models、evaluate、application、visualize、main等模块；scripts/放置数据下载与调参脚本；"
              "outputs/保存结果、图表和日志；docs/保存报告、PPT与本记录。")
    heading(doc, "5.1 TCN主模型实现要点", 2)
    bullet(doc, "输入：回看72步×76维的滑动窗口；训练/验证/测试窗口严格按时间切分，不跨段泄漏。")
    bullet(doc, "结构：1×1投影 → 6个残差块（每块两层因果空洞卷积）→ 1×1输出；隐藏通道48，kernel=3，dilations=1,2,4,8,16,32，感受野253步。")
    bullet(doc, "因果卷积：序列左侧填充、右侧不填充；t时刻输出只依赖t及以前的信息。残差连接H(x)=F(x)+x稳定12层卷积训练。")
    bullet(doc, "训练：PyTorch，AdamW(lr=1e-3, wd=1e-4)，Dropout 0.1，batch=128，最大100轮，早停耐心15，ReduceLROnPlateau，梯度裁剪1.0，3种子集成。")
    bullet(doc, "参数量：87,265；理论感受野253步（约42小时），远大于BP-MLP的逐行静态映射。")
    bullet(doc, "原BP-MLP（256-128-64，约6.1万参数，3种子集成）保留为浅层对照，使用同一套76维特征与数据划分。")
    bullet(doc, "防泄漏：先按时间划分，再在训练集上拟合标准化器；测试集只用一次；TCN每个窗口截止到预测原点。")
    heading(doc, "5.2 对照模型实现要点", 2)
    bullet(doc, "移动平均：窗口在验证集上从{3,6,12,24,36,72,144}选择，最终N=3。")
    bullet(doc, "Holt-Winters：加法模型，周期144；在训练集上用L-BFGS-B优化α、β、γ；验证/测试用真实观测滚动更新状态。")
    bullet(doc, "ARIMA：候选阶数(1,0,1)、(2,0,2)、(1,1,1)、(2,1,2)、(3,0,1)、(0,1,1)，按AIC选择(2,0,2)；用apply得到滤波一步预测。")
    bullet(doc, "多元线性回归：OLS，训练集标准化。")
    bullet(doc, "随机森林：100棵树、最大深度20、叶节点最少2个样本；单线程运行以保证在普通PyCharm环境可复现。")
    bullet(doc, "XGBoost：1200棵树、学习率0.03、最大深度6、早停60轮；作为强基线参照。")
    heading(doc, "5.3 主要问题与修复", 2)
    table(doc,
          ["问题", "现象", "原因", "修复"],
          [
              ["pip安装失败", "PermissionError: .whl.metadata", "沙箱禁止pip在临时目录写元数据", "将TEMP指向工作区；必要时申请一次完整权限"],
              ["joblib报错", "PermissionError: [WinError 5] 管道", "沙箱禁止multiprocessing命名管道", "RandomForest/XGBoost统一n_jobs=1"],
              ["ARIMA预测为常数", "forecast(1)重复同一值", "append传入标量，状态未更新", "改用result.apply(y).fittedvalues，或append数组"],
              ["公式渲染失败", "mathtext无法解析\\%或中文", "mathtext不支持百分号/中文", "清理公式：去掉\\%、中文改英文；失败时回退纯文本"],
              ["Word占位符未替换", "文档中仍有{{TCN_RMSE}}", "生成器漏了替换步骤", "增加replace_placeholders并重新生成"],
              ["Word第2页空白", "封面后出现空白页", "封面空段落+分页符溢出", "减少封面空段落，压缩前置部分行距"],
              ["PPT第9页重叠", "参数条压住神经元", "文本框与图形坐标冲突", "上移参数条、下移神经元"],
              ["PPT第13页重叠", "柱状图压住DM表", "图表与表格共用左侧区域", "左表右图分区重排"],
              ["RF训练过慢", "单线程全量RF耗时>10min", "树数量与调参网格过大", "固定100棵树配置，保留合理对照"],
              ["torch安装回溯", "pip在多个torch版本间反复回溯", "CPU索引上torch与依赖解析耗时", "固定torch==2.5.1+cpu，--progress-bar off，依赖分开处理"],
              ["后台输出阻塞", "pip/训练日志经管道写入后长时间无输出", "PowerShell Tee-Object管道缓冲", "改为 *> 文件重定向，不通过管道"],
              ["TCN窗口内存大", "训练窗口约数百MB，3种子时内存升高", "13,541×72×76 float32窗口", "控制lookback=72、batch=128，使用float32，顺序训练"],
              ["TCN DataLoader", "不能使用多进程worker", "沙箱禁止multiprocessing命名管道", "num_workers=0，单进程加载"],
              ["浅层TCN并不更差", "单种子消融中3块TCN略优于6块", "深度带来优化难度与方差", "如实报告；用3种子集成和验证集选择最终模型"],
          ],
          widths=[3.0, 5.0, 5.2, 6.0], size=8)

    # 6
    heading(doc, "6 实验迭代记录")
    para(doc, "BP版初稿曾进行6组超参数网格，验证集RMSE从64.20（64-32）逐步降到58.82（256-128-64，Dropout 0.2）；"
              "BP-MLP最终3种子集成测试RMSE为59.69，作为TCN版的浅层对照保留。")
    para(doc, "TCN改版先进行4组配置的验证集网格（单种子、30轮上限）。A（回看72、隐藏64）验证RMSE为58.73，"
              "B（回看72、隐藏48）为58.43，C（回看72、隐藏96、Dropout 0.15）为59.00，D（回看48、5块）为59.16。"
              "按验证集RMSE选择B-72-h48-6blocks-d0.1，最终用3个随机种子训练100轮上限并早停。")
    if ann is not None:
        para(doc, f"最终全量结果：TCN测试RMSE={float(ann['RMSE']):.2f}、MAE={float(ann['MAE']):.2f}、"
                  f"MAPE={float(ann['MAPE(%)']):.2f}%、R²={float(ann['R2']):.4f}，在{len(metrics)}个模型中RMSE排名第{rank}。"
                  "需要如实说明：TCN的RMSE/R²最优，但MAE/MAPE高于BP-MLP和ARIMA；DM检验下相对XGBoost不显著（p=0.131），"
                  "相对ARIMA、BP-MLP等显著；非对称成本高于ARIMA/XGBoost、低于BP-MLP。报告已按这些真实结果改写，没有沿用BP版的59.69作为TCN结果。")
    para(doc, "实验迭代遵循“验证集选模型、测试集只评一次”的原则。快速运行和调参结果只用于发现问题与选择配置，"
              "最终报告中的数值来自最后一次全量运行。TCN测试集只在最终评价时使用。")

    # 7
    heading(doc, "7 文档生成与人工核验")
    para(doc, "Word报告由docs/report.md与outputs/results自动生成：所有数字、表格、图注由脚本读取结果文件填充，"
              "避免“报告数字与代码输出不一致”。当前提交版由docs/build_report_journal.py按课程论文模板重排，"
              "使用docs/build_journal_figures.py生成的灰度插图；原课程报告版生成器docs/build_report.py保留。"
              "PPT由docs/build_pptx.py生成20页，图表直接引用outputs/figures。")
    table(doc,
          ["核验项", "要求", "实际", "状态"],
          [
              ["数据规模", "≥5000条、≥20属性", "19,735条×29列", "通过"],
              ["预测任务", "需求预测数据≥5000条", "19,735条，一步预测", "通过"],
              ["主算法", "深度人工神经网络", "TCN：因果膨胀卷积+6个残差块，3种子集成", "通过"],
              ["5+1", "主算法+5个对照", "TCN + MA/ HW/ ARIMA/ MLR/ RF；另加XGBoost、BP-MLP", "通过"],
              ["代码", "约1000行、PyCharm组织", "模块化TCN工程：核心约2,300行，含脚本/可视化约3,150行", "通过"],
              ["报告", "≥10000字、≥20篇参考文献", "模板版约1.58万字、40篇参考文献、16个三线表、11幅图、22个公式", "通过"],
              ["PPT", "答辩用", "20页，含数据/方法/结果/应用", "通过"],
              ["AI记录", "交互过程", "本文件", "通过"],
          ],
          widths=[2.6, 5.4, 6.6, 1.8], size=9)

    heading(doc, "7.1 模板版改版记录", 2)
    para(doc, "用户提供了《企业管理与先进制造生产模式》课程作业模板.doc。模板是一份双栏中文论文版式，"
              "而不是带封面和作者信息栏的课程报告。AI用Word以只读方式打开模板并导出PDF，读取了页面尺寸、"
              "页边距、分栏、标题层级、字号、图注、表题、公式位置和参考文献格式，再据此重排已经完成的TCN报告。")
    bullet(doc, "版式：A4，正文双栏；标题为二号黑体，摘要、关键词、中图分类号为小五，0 前言及后续一级标题为四号宋体，"
                "二级标题为五号黑体，正文为五号宋体；页眉为一条细线，无封面和目录，与模板一致。")
    bullet(doc, "结构：原第1—7章改编为“0 前言、1 理论基础、2 数据与探索性分析、3 特征工程与实验设计、4 实验结果与分析、"
                "5 预测结果在运作管理中的应用、6 结论与展望”；附录移到参考文献之前，参考文献放在文末。")
    bullet(doc, "公式：19组显示公式按自然连接拆分为22个编号公式，另含正文内联公式；全部用LaTeX→MathML→OMML转换为Word原生公式，共109个OMML对象，不再使用公式图片。")
    bullet(doc, "表格：16个数据表全部改为三线表，表题为小五黑体，表内为六号宋体；宽表通栏排版。用不可跨页的边框容器包住“表题+整张表”，"
                "避免Word把表题、表头或数据行拆到不同页。")
    bullet(doc, "插图：重绘11幅适合双栏或黑白打印的灰度插图，交替使用线型、标记和网纹；图注统一为小五宋体并紧贴图片，"
                "宽图通栏。原始彩色插图仍保留在outputs/figures供PPT使用。")
    bullet(doc, "核验：用Word导出PDF并逐页检查19页版面；正文15,818个汉字，40篇参考文献，16个数据表，11幅图，22个编号公式；"
                "章节和图表编号无重复或错位，图表题注不再与主体分离。")

    # 8
    heading(doc, "8 使用反思与学术规范")
    para(doc, "AI在本项目中的最大价值是“把零散要求变成可执行工程”：快速核对目录、生成选题菜单、搭建模块化代码、"
              "定位沙箱与API问题、把结果自动写入Word/PPT。它显著缩短了重复劳动的时间，使更多精力可以放在"
              "实验设计、结果解释和文档逻辑上。")
    para(doc, "但AI也有明显局限。第一，AI不能替代真实运行：所有指标必须由代码在真实数据上跑出来，"
              "否则报告数字不可信。第二，AI对运行环境不敏感，pip、joblib、字体、PPT布局等问题只有在实际运行时才暴露。"
              "第三，参考文献的版本、页码、DOI需要人工核对；AI生成的文字也可能存在过度概括。"
              "第四，答辩要求学生理解代码与结论，不能只背AI写的稿子。")
    para(doc, "TCN改版还带来一个方法上的教训：更深的网络并不必然在所有指标上更好。TCN把RMSE从59.69降到58.56，"
              "但MAE从25.97升到28.31，非对称成本也高于ARIMA；单种子消融中浅层TCN甚至略优于完整TCN。"
              "AI可以提出候选结构和代码，但“是否真的更好”只能由验证集、测试集和多指标证据回答；报告必须保留这种"
              "与直觉不一致的结果，而不是只挑最好看的指标。")
    para(doc, "因此，本项目把AI定位为“研究助理”而非“代写工具”：AI负责脚手架、初稿、调试与排版，"
              "学生负责选题、核验、解释与答辩。提交前应逐项核对数据来源、代码可运行性、报告数字与图表一致性，"
              "并遵守课程对AI使用的具体规定。")
    para(doc, "本记录中的提示词与响应为过程性摘要，部分长对话做了压缩；关键结论均可在工作区代码、"
              "outputs/results与docs/中的最终文件中复核。")

    doc.save(OUT)
    print(f"Saved: {OUT}")
    print(f"Paragraphs: {len(doc.paragraphs)}; tables: {len(doc.tables)}")


if __name__ == "__main__":
    build()
