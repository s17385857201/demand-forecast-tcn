# 基于TCN的短期用电需求预测与多方法比较

《生产运作管理》（第7版）第6章“需求预测”课程大作业（TCN版）。以 UCI Appliances Energy Prediction 数据集（19,735 条、29 列、10 分钟粒度）为对象，使用 PyTorch 实现深度时序卷积网络（TCN），并与移动平均、Holt-Winters、ARIMA、多元线性回归、随机森林进行“5+1”对比；另加 XGBoost、原 BP-MLP、季节朴素法、随机游走作为参照。

Word 报告已按用户提供的课程作业模板重排为**双栏中文论文版式**：标题二号黑体，正文五号宋体，原生 Word 公式（OMML），三线表，灰度插图，40 篇参考文献（中文文献附英文对照）。模板没有封面和作者信息栏，因此报告直接从标题、摘要和关键词开始；PPT 与 AI 交互记录不套用论文双栏版式。

## 主算法

- 输入：回看 72 步 × 76 维特征的滑动窗口；
- 结构：1×1 投影 → 6 个残差块（每块两层因果空洞卷积）→ 1×1 输出；隐藏通道 48，kernel=3，dilations=1,2,4,8,16,32；
- 理论感受野 253 步（约 42 小时），参数量 87,265；
- 训练：AdamW（lr=1e-3，wd=1e-4）、Dropout 0.1、batch 128、最大 100 轮、早停耐心 15、ReduceLROnPlateau、梯度裁剪 1.0、3 种子集成；
- 防泄漏：因果卷积左侧填充、右侧不填充；训练/验证/测试窗口严格按时间切分；标准化器只在训练集拟合。

原 BP-MLP（256-128-64，约 6.1 万参数）保留为“浅层对照”，用于回答“更深的网络是否值得”。

## 测试集结果

| 模型 | RMSE | MAE | MAPE(%) | R² | RMSE排名 |
|---|---:|---:|---:|---:|---:|
| **TCN（主算法）** | **58.56** | 28.31 | 27.11 | **0.5851** | **1** |
| BP-MLP（原主算法，浅层对照） | 59.69 | **25.97** | 22.63 | 0.5690 | 2 |
| XGBoost | 60.14 | 31.14 | 30.62 | 0.5625 | 3 |
| ARIMA | 60.44 | 26.48 | 23.93 | 0.5581 | 4 |
| 多元线性回归 | 61.00 | 30.97 | 31.67 | 0.5499 | 5 |
| Holt-Winters | 68.89 | 36.09 | 34.90 | 0.4258 | 7 |
| 移动平均 | 72.45 | 30.07 | 23.70 | 0.3650 | 8 |
| 随机森林 | 81.57 | 51.32 | 54.52 | 0.1951 | 9 |

- TCN 的 RMSE 相对移动平均、Holt-Winters、ARIMA、线性回归分别降低 **19.17%、14.99%、3.11%、3.99%**；相对原 BP-MLP 降低 **1.89%**；相对 XGBoost 降低 **2.62%**。
- 但 TCN 的 MAE/MAPE **并非最优**：BP-MLP 的 MAE 25.97、ARIMA 的 MAE 26.48，都低于 TCN 的 28.31。TCN 的优势主要是平方误差/大误差尾部，不是所有绝对误差指标。
- DM 检验：TCN 相对移动平均、Holt-Winters、ARIMA、线性回归、随机森林、BP-MLP 的平方误差差异显著；相对 XGBoost 不显著（p=0.131）；Wilcoxon 检验下相对所有对照均显著。
- 消融：完整单种子 RMSE 60.15；去掉滞后/滚动/差分后升至 95.03；去掉外生后 59.05（略降，冗余）；去掉日历后 63.92（上升，日历重要）；浅层 TCN 59.48 略优于完整单种子，但 3 种子集成 58.56 最好。
- 置换重要性 Top：`diff_1`（+9.05 Wh）、`diff_6`、`diff_288`、`diff_144`、`lag_144`、`lag_288`。
- 运作应用：TCN 1 小时备用容量 232.88 Wh，低于 ARIMA 241.29 Wh，但高于 XGBoost 228.64 Wh；在 `c_u=3, c_o=1` 的非对称成本下，TCN 成本 53.48 高于 ARIMA 52.70、XGBoost 51.78，低于 BP-MLP 54.11。

## 项目结构

```
demand-forecast-tcn/
├── run.py                         # PyCharm 一键运行入口
├── requirements.txt               # 含 torch>=2.2
├── README.md
├── LICENSE
├── GITHUB_SETUP.md
├── data/
│   ├── raw/energydata_complete.csv
│   └── processed/model_data.csv.gz
├── src/
│   ├── config.py                  # TCN、BP-MLP、特征、绘图配置
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── models/
│   │   ├── tcn.py                 # TCN主模型：因果卷积、残差块、训练与集成
│   │   ├── ann.py                 # 原BP-MLP基线
│   │   ├── baselines.py           # 移动平均、Holt-Winters、ARIMA等
│   │   └── ml_models.py           # 线性回归、随机森林、XGBoost
│   ├── evaluate.py                # 指标、Bootstrap、DM、Wilcoxon、残差
│   ├── application.py             # 备用容量、非对称成本、峰谷分析
│   ├── visualize.py
│   └── main.py                    # TCN实验编排
├── scripts/
│   ├── download_data.py
│   ├── tune_tcn.py                # TCN验证集网格
│   └── tune_ann.py                # 原BP-MLP网格（保留）
├── outputs/
│   ├── figures/
│   ├── figures_journal/          # 模板版报告的灰度插图（300 dpi）
│   ├── results/                   # 指标、预测、TCN权重、summary.json
│   └── logs/
└── docs/
    ├── report.md
    ├── 生产运作管理大作业报告.docx
    ├── 生产运作管理大作业答辩.pptx
    ├── AI交互过程记录.docx
    ├── build_report.py           # 原课程报告版式
    ├── build_report_journal.py   # 当前提交的模板版报告
    ├── build_journal_figures.py  # 模板版灰度插图
    ├── build_pptx.py
    └── build_ai_log.py
```

## 快速开始（PyCharm）

1. 用 PyCharm 打开本目录；
2. 新建 Python 3.10+ 解释器；
3. 安装依赖（CPU 版 PyTorch 可用官方 CPU 索引，安装更快）：
   ```bash
   pip install -r requirements.txt
   # 或者先安装 CPU 版 torch：
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
4. 运行 `run.py`（或 `python run.py`）。

可选：先运行 TCN 调参（会写入 `outputs/results/tcn_best_config.json`）：
```bash
python scripts/tune_tcn.py
```

## 实验协议

- 任务：一步预测，用 t 时刻及以前的信息预测 t+1 时刻 Appliances 用电量（提前 10 分钟）。
- 划分：按时间顺序 70%/15%/15%，训练 13,612、验证 2,917、测试 2,917。
- 序列窗口：训练 13,541、验证 2,917、测试 2,917 个窗口（回看 72 步）。
- 评价：RMSE、MAE、MAPE、sMAPE、R²；Bootstrap 95% CI；DM 检验；Wilcoxon；消融；置换重要性；残差 ACF/Ljung-Box。
- 防泄漏：先划分再标准化；TCN 因果卷积；窗口只使用预测原点及以前信息；测试集只用一次。

## 数据来源

- UCI Machine Learning Repository: [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction)
- Candanedo L M, Feldheim V, Deramaix D. Data driven prediction models of energy use of appliances in a low-energy house[J]. Energy and Buildings, 2017, 140: 81-97.
- 数据集引用：Candanedo L. Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository, 2017. DOI: 10.24432/C5VC8G.

## 交付物

| 交付物 | 位置 |
|---|---|
| 程序（PyCharm模块化工程，约3,150行） | `src/`、`run.py`、`scripts/` |
| TCN版Word报告（模板版：约1.58万字、16个三线表、11幅图、22个编号公式、40篇参考文献） | `docs/生产运作管理大作业报告.docx` |
| TCN版答辩PPT（20页） | `docs/生产运作管理大作业答辩.pptx` |
| TCN版AI交互过程记录（含模板版改版记录） | `docs/AI交互过程记录.docx` |
| 全部结果与图表 | `outputs/` |

## 报告模板版

当前 `docs/生产运作管理大作业报告.docx` 按模板重排为 19 页双栏论文：`0 前言`、`1 理论基础`、`2 数据与探索性分析`、`3 特征工程与实验设计`、`4 实验结果与分析`、`5 预测结果在运作管理中的应用`、`6 结论与展望`，附录在前、参考文献在文末。排版要点：

- A4 双栏，页边距上/下 2.15 cm、左/右 1.95 cm，栏间距 422 twips；
- 标题二号黑体，摘要/关键词/中图分类号小五，一级标题四号宋体，二级标题五号黑体，正文五号宋体（15.75 pt 行距）；
- 公式全部为 Word 原生 OMML（LaTeX → MathML → OMML），共 22 个编号公式、109 个 OMML 对象；
- 16 个数据表为三线表，表题小五黑体、表内六号宋体；宽表通栏；
- 11 幅插图为 300 dpi 灰度图，用线型/标记区分曲线，图注小五宋体并紧贴图片；
- 40 篇参考文献，中文文献附英文翻译，采用悬挂缩进。

重新生成模板版报告（需要 `python-docx`、`matplotlib`、`latex2mathml`；Windows 上还需安装 Microsoft Office 以使用 `MML2OMML.XSL` 生成原生公式，缺少时脚本会回退为公式图片）：

```bash
python docs/build_journal_figures.py
python docs/build_report_journal.py
```

原课程报告版生成器 `docs/build_report.py` 仍保留；PPT 仍使用 `outputs/figures/` 下的原始彩色图。

## 与BP版的关系

相邻目录 `demand-forecast-ann` 是BP版初稿，保留不覆盖。本目录是TCN改版：数据、章节、5+1、报告/PPT/AI记录要求均保持一致；主算法换为TCN，原BP-MLP作为对照重新训练。TCN版的实际指标以 `outputs/results/summary.json` 为准，不复用BP版的59.69。

## 许可

代码仅用于课程教学与学习。数据集遵循 UCI 的 CC BY 4.0 许可，使用时请引用原始论文与数据集。
