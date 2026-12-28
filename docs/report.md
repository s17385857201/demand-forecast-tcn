# 基于TCN的短期用电需求预测与多方法比较——以UCI Appliances数据为例

## 摘要

生产运作管理的本质是供需协调，而需求预测是协调过程的起点。预测精度不仅影响生产计划、库存水平与交付能力，还通过牛鞭效应沿供应链逐级放大。随着楼宇、园区和制造企业用电数据的实时采集日益普及，如何在强周期、强随机、多外生因素耦合的条件下获得稳定的短期需求预测，成为生产运作管理数字化的重要问题。本文以《生产运作管理》（第7版）第6章“需求预测”为理论依据，选取UCI机器学习库的Appliances Energy Prediction数据集（19,735条、29列、10分钟粒度）作为经验对象，将楼宇电器用电量视为短期需求序列，构建“数据清洗—探索性分析—特征工程—深度时序建模—统计检验—运作应用”的完整研究链条。

在方法上，本文将主算法由原来的BP-MLP升级为**时序卷积网络（Temporal Convolutional Network，TCN）**。TCN以72个时间步×76维特征作为输入，采用6个残差块、膨胀系数为1、2、4、8、16、32的因果空洞卷积，隐藏通道数为48，Dropout为0.1，AdamW优化，早停和3个随机种子集成。因果卷积保证t时刻的输出只依赖t及以前的输入，从结构上避免未来信息泄漏。为满足“5+1”的对比要求，本文保留移动平均、Holt-Winters、ARIMA、多元线性回归和随机森林5个核心对照，并加入XGBoost、原BP-MLP、季节朴素法和随机游走作为补充参照。全部模型采用统一的时间顺序划分（70%/15%/15%）与一步预测协议：预测t+1时刻的需求时只能使用t时刻及以前的信息，标准化器仅在训练集上拟合，测试集只在最终评价时使用一次。

实验结果表明，TCN在测试集上取得RMSE={{TCN_RMSE}}、MAE={{TCN_MAE}}、MAPE={{TCN_MAPE}}%、R²={{TCN_R2}}，在全部{{N_MODELS}}个模型中RMSE排名第{{TCN_RANK}}。需要如实指出，TCN的RMSE/R²最优，但MAE和MAPE并非最优：BP-MLP和ARIMA的MAE更低；TCN的统计显著性和成本排序也呈现出“平方误差占优、绝对误差与成本有取舍”的格局，正文第5、6章将逐项说明。与移动平均、Holt-Winters、ARIMA、多元线性回归和随机森林相比，TCN的RMSE分别变化{{TCN_VS_MA_RMSE_PCT}}%、{{TCN_VS_HW_RMSE_PCT}}%、{{TCN_VS_ARIMA_RMSE_PCT}}%、{{TCN_VS_MLR_RMSE_PCT}}%和{{TCN_VS_RF_RMSE_PCT}}%（正值为降低）；相对原BP-MLP的变化为{{TCN_VS_BPMLP_RMSE_PCT}}%，相对XGBoost为{{TCN_VS_XGB_RMSE_PCT}}%。具体的DM检验、Wilcoxon检验、消融实验和特征重要性结果在正文第5章逐项报告。将预测结果用于备用容量测算后，TCN相对ARIMA的备用容量变化为{{RESERVE_REDUCTION_PCT}}%；非对称成本分析进一步揭示了点预测精度与决策成本之间的差异。

本文的贡献主要体现在三个方面：一是将课本第6章的定量预测方法与深度TCN放在同一数据、同一划分、同一评价协议下系统比较，并保留原BP-MLP作为“浅层对照”，使“更深网络是否值得”的问题可以被实证检验；二是用DM检验、Wilcoxon检验、Bootstrap置信区间、消融实验和置换重要性构成多层次的证据链；三是把预测误差进一步转化为备用容量和非对称成本，使预测研究回到生产运作管理的决策语境。

**关键词**：需求预测；TCN；时序卷积网络；因果卷积；Holt-Winters；ARIMA；随机森林；生产运作管理

## Abstract

Demand forecasting is the starting point of supply-demand coordination in production and operations management. This paper investigates short-term electricity demand forecasting using the UCI Appliances Energy Prediction dataset (19,735 observations, 29 columns, 10-minute resolution). The main model is a Temporal Convolutional Network (TCN) with six residual blocks, causal dilated convolutions (dilations 1, 2, 4, 8, 16, 32), 48 hidden channels, a 72-step lookback window and a three-seed ensemble. The causal design ensures that the forecast at time t only depends on information available at t and earlier. Five core benchmarks are retained: moving average, Holt-Winters, ARIMA, multiple linear regression and random forest. XGBoost, the original BP-MLP, seasonal naive and random walk are added as additional references. All models share a chronological 70%/15%/15% split and a strict one-step-ahead protocol with no future leakage.

On the test set, the TCN achieves RMSE={{TCN_RMSE}}, MAE={{TCN_MAE}}, MAPE={{TCN_MAPE}}% and R²={{TCN_R2}}, ranking {{TCN_RANK}} out of {{N_MODELS}} models by RMSE. Its MAE and MAPE are not the best: BP-MLP and ARIMA have lower MAE. The statistical tests and cost analysis therefore show a trade-off between squared-error performance and absolute-error/cost performance, which is discussed in Chapters 5 and 6. Relative to moving average, Holt-Winters, ARIMA, multiple linear regression and random forest, its RMSE changes by {{TCN_VS_MA_RMSE_PCT}}%, {{TCN_VS_HW_RMSE_PCT}}%, {{TCN_VS_ARIMA_RMSE_PCT}}%, {{TCN_VS_MLR_RMSE_PCT}}% and {{TCN_VS_RF_RMSE_PCT}}% respectively (positive means lower error). The change relative to the original BP-MLP is {{TCN_VS_BPMLP_RMSE_PCT}}%, and relative to XGBoost it is {{TCN_VS_XGB_RMSE_PCT}}%. Diebold-Mariano and Wilcoxon tests, ablation studies and permutation importance are reported in Chapter 5. The forecast is further translated into reserve capacity and asymmetric error cost, linking predictive accuracy to operational decisions.

**Keywords**: demand forecasting; temporal convolutional network; causal convolution; Holt-Winters; ARIMA; random forest; forecast error; operations management

## 1 绪论

### 1.1 研究背景与意义

生产运作管理研究如何把输入资源转化为产品或服务，并在时间、成本、质量和柔性之间取得平衡。无论是制造业的物料采购、产能安排，还是服务业的排班、库存与交付，其起点都是对未来需求的判断。预测偏高会带来库存积压、资金占用和降价损失；预测偏低则会造成缺货、加班、紧急采购和客户流失。更为隐蔽的是，预测误差会沿着供应链向上游传播，形成“牛鞭效应”，使上游库存和产能波动远大于终端需求波动[1][19][22]。因此，需求预测不是一项孤立的统计工作，而是生产运作决策的基础设施。

经典教材通常把预测方法分为定性预测与定量预测两大类。定量方法又可分为时间序列法、因果分析法和机器学习法[1][9]。时间序列法（移动平均、指数平滑、Holt-Winters、ARIMA等）依赖序列自身的历史规律，计算简单、可解释性强，但难以同时纳入天气、节假日、设备状态等外生变量；因果分析法（如多元线性回归）可以纳入外生变量，却对非线性关系和交互效应刻画不足；以人工神经网络为代表的机器学习方法则提供了从数据中自动学习非线性映射的路径[3][5][11]。

与此同时，生产运作的数据环境正在发生变化。智能电表、楼宇管理系统、物联网传感器和制造执行系统以分钟级甚至秒级频率记录需求与运行状态，形成了高频率、多属性、强噪声的时间序列。这类数据样本量大、外生变量丰富，既为数据驱动的预测提供了条件，也对模型的非线性拟合能力、特征工程和防泄漏设计提出了更高要求。楼宇用电需求是这一变化的典型场景：它受作息、温度、湿度、光照、节假日和天气的共同影响，具有明显的日周期和周周期，又夹杂着突发的高能耗事件，非常适合用来检验不同预测范式的能力边界。

在此背景下，本文选择《生产运作管理》（第7版）第6章“需求预测”作为课程大作业的主题，以UCI Appliances Energy Prediction数据集为经验对象，系统比较基于PyTorch实现的TCN与课本定量预测方法。研究的意义在于：一方面，把课堂上的移动平均、指数平滑、Holt-Winters、ARIMA和回归方法落到真实数据上，检验它们在高频、多变量场景中的适用边界；另一方面，通过严格的实验设计和统计检验，回答“神经网络相对课本方法究竟提升了多少、提升来自哪里、是否统计显著”三个问题，避免把“调出一个好看的数字”误当作研究结论。

### 1.2 国内外研究现状

需求预测的方法演进大致经历了三个阶段。第一阶段以统计时间序列模型为主。Box与Jenkins系统建立了ARIMA的建模框架，将差分、自回归、移动平均和模型识别、估计、诊断、预测结合起来，成为经典教材的标准内容[8]。Hyndman与Athanasopoulos系统总结了指数平滑、状态空间模型和预测评价方法，并强调了预测实践中的分层、组合与不确定性[9]。Makridakis等发起的M4竞赛汇集了10万条时间序列和61种方法，发现组合预测和机器学习方法在多数场景下具有竞争力，但没有一种方法在所有序列上占优[10]。这些研究说明，预测方法的选择高度依赖数据特征，脱离数据的“方法优劣”判断并不可靠。

第二阶段以人工神经网络和机器学习为主。Rumelhart等提出的误差反向传播算法使多层前馈网络的训练成为可能[3]；Hornik等证明了单隐层前馈网络可以以任意精度逼近连续函数，为神经网络用于回归预测提供了理论依据[4]。Zhang等对神经网络时间序列预测进行了系统综述与仿真研究，指出网络结构、样本量、噪声水平和输入选择都会显著影响预测表现[11][12]。Breiman提出的随机森林通过自助采样和随机特征子空间构建集成模型，在表格数据上表现稳健[14]；Chen与Guestrin提出的XGBoost通过二阶梯度信息和正则化目标函数，成为结构化数据竞赛中的强基线[15]。这些方法共同构成了本文“5+1”对比的方法谱系。

第三阶段是面向能源与运作场景的专用预测研究。Candanedo等基于楼宇传感器数据，比较了多元线性回归、支持向量机、随机森林和梯度提升等模型对电器能耗的预测能力，并发布了本文使用的Appliances数据集[13][33]。Hong与Fan对概率化电力负荷预测进行了系统综述，指出点预测之外还需关注预测区间、峰值风险和决策价值[23]。Syntetos等则从供应链视角指出，预测研究与实践之间存在明显鸿沟，学术模型往往忽视了数据质量、组织流程和决策反馈[24]。Petropoulos等对预测理论与实践进行了大规模梳理，强调了“预测—决策—评估”闭环的重要性[25]。

国内学者在生产运作与需求预测方面也开展了大量工作。陈荣秋、马士华等编著的《生产运作管理》系统阐述了需求预测、生产计划、库存管理和供应链管理的关系，是本文的理论基础[1][2]；马士华、林勇的《供应链管理》对牛鞭效应、供应商协同和库存控制进行了深入讨论[28]；周志华和李航的著作则为机器学习与统计学习提供了方法论支撑[26][27]。

综合来看，现有研究存在三点不足。第一，许多课程设计或应用研究只报告单一模型的最优指标，缺少与课本方法的逐项对照，也缺少统计显著性检验。第二，能源预测研究多关注模型精度，较少把预测误差转化为备用容量、库存或成本等运作决策指标。第三，高频数据下的防泄漏设计、特征块贡献和残差诊断往往被忽略，导致结果难以复现。本文试图在这三点上做出改进：用统一的实验协议比较6个以上模型，用DM检验和Wilcoxon检验判断差异是否显著，用消融实验和置换重要性解释增益来源，并把误差转化为备用容量和非对称成本。

### 1.3 研究内容与技术路线

本文围绕“TCN能否在短期用电需求预测中稳定优于课本方法”这一核心问题，开展以下五项工作。

（1）数据获取与探索性分析。使用UCI Appliances Energy Prediction数据集，检查缺失值、重复时间戳、采样间隔和目标分布，绘制全样本时序图、分小时箱线图和相关性热力图，识别日周期、周周期、趋势和异常值。

（2）特征工程与防泄漏设计。构造日历特征、滞后特征、滚动统计特征、差分特征和外生传感器特征，共{{N_FEATURES}}维；采用时间顺序划分训练集、验证集和测试集，所有标准化器仅在训练集上拟合，确保预测t+1时刻目标时只使用t时刻及以前的信息。

（3）多模型训练与超参数选择。使用PyTorch实现TCN，使用Adam、Dropout、L2、梯度裁剪、学习率衰减、早停和多种子集成；实现移动平均、Holt-Winters、ARIMA、多元线性回归、随机森林和XGBoost；在验证集上选择移动平均窗口、Holt-Winters平滑参数、ARIMA阶数、随机森林叶节点规模和神经网络结构。

（4）多层次评价。计算RMSE、MAE、MAPE、sMAPE和R²，使用Bootstrap给出置信区间，使用Diebold-Mariano检验和Wilcoxon符号秩检验判断模型差异的统计显著性，使用消融实验和置换重要性解释特征贡献，使用残差ACF和Ljung-Box检验诊断残差结构。

（5）运作应用。把预测误差转化为备用容量（安全库存的类比）、峰谷时段运行建议和非对称欠/过预测成本，说明预测精度改进对运作决策的经济价值。

技术路线如图1所示。整个流程强调“先划分、后拟合”“先验证、后测试”“先诊断、后解释”，避免常见的未来信息泄漏和测试集反复调参问题。

[[FIG:fig00_technical_route.png|图1 本文技术路线]]

### 1.4 论文结构

全文共七章。第1章介绍研究背景、文献综述、研究内容和技术路线；第2章阐述需求预测、课本定量方法、TCN、评价指标与统计检验的理论基础；第3章介绍数据集、数据质量、描述性统计和探索性分析；第4章给出预测任务定义、特征工程、数据划分、模型配置和评价协议；第5章报告整体精度、与课本方法及机器学习基线的对比、统计检验、分时段误差、消融实验、特征重要性和残差诊断；第6章把预测结果应用于备用容量、峰谷运行和非对称成本；第7章总结结论、局限与展望。附录给出代码结构、主要超参数和补充结果。

## 2 理论基础

### 2.1 需求预测在生产运作管理中的地位

生产运作管理的计划体系通常分为长期、中期和短期三个层次。长期计划关注产能、选址和技术路线；中期计划以综合生产计划为代表，确定产品族产量、劳动力水平和库存水平；短期计划包括主生产计划、物料需求计划和车间作业计划[1][21]。三个层次的输入都离不开需求预测：长期预测决定产能投资，中期预测决定生产速率和库存策略，短期预测决定排班、补货和订单承诺。

预测误差的成本是不对称的。对于制造企业，缺货可能导致停线、紧急采购和客户罚款；对于服务企业，能力不足会导致排队和流失；对于库存管理，过量预测会带来持有成本和降价风险。报童模型给出了经典的单周期决策框架：在欠预测成本$c_u$和过预测成本$c_o$已知时，最优订货量对应需求分布的$c_u/(c_u+c_o)$分位数[19]。本文第6章将借用这一思想，用非对称成本评价不同预测模型的决策价值。

需求预测还受到“预测—计划—执行—反馈”闭环的约束。预测不是一次性的统计拟合，而是需要随着数据积累、季节更替和业务变化不断更新。模型的可复现性、监控指标和再训练机制，与模型精度同样重要[9][25]。本文在实验设计中保留了验证集用于超参数选择和早停，测试集只使用一次，并用残差诊断检查模型是否遗漏了系统性结构，这些做法都服务于“可复现、可监控”的工程目标。

### 2.2 课本定量预测方法

#### 2.2.1 移动平均法

移动平均法用最近$N$期观测的算术平均作为下一期预测：

$$F_{t+1}=\frac{D_t+D_{t-1}+\cdots+D_{t-N+1}}{N}$$

其中$D_t$为第$t$期实际需求，$F_{t+1}$为第$t+1$期预测，$N$为窗口长度。$N$越小，模型对近期变化越敏感，但方差越大；$N$越大，预测越平滑，但对拐点的响应越滞后。移动平均适合平稳序列，无法刻画趋势和季节性是其主要局限[1][9]。本文在验证集上搜索$N\in\{3,6,12,24,36,72,144\}$，最终选择$N={{MA_WINDOW}}$。

#### 2.2.2 指数平滑与Holt-Winters

一次指数平滑（SES）对历史观测施加指数递减的权重：

$$F_{t+1}=\alpha D_t+(1-\alpha)F_t$$

其中$\alpha\in(0,1)$为平滑系数。SES等价于对历史误差的几何加权，计算简单、存储需求低，但只适合无趋势、无季节的序列。

Holt-Winters在三参数指数平滑的基础上引入趋势和季节项。加法形式的递推方程为：

$$L_t=\alpha(D_t-S_{t-s})+(1-\alpha)(L_{t-1}+T_{t-1})$$

$$T_t=\beta(L_t-L_{t-1})+(1-\beta)T_{t-1}$$

$$S_t=\gamma(D_t-L_{t-1}-T_{t-1})+(1-\gamma)S_{t-s}$$

$$F_{t+m}=L_t+mT_t+S_{t+m-s}$$

其中$L_t$为水平项，$T_t$为趋势项，$S_t$为季节项，$s$为季节周期。本文数据为10分钟粒度，日周期$s=144$。Holt-Winters的优点是能同时刻画水平、趋势和日周期，缺点是对参数初值敏感、对突变响应较慢，且无法利用外生变量[1][9]。本文在训练集上以一步预测误差平方和为目标，用L-BFGS-B优化$\alpha,\beta,\gamma$，得到$\alpha={{HW_ALPHA}}$、$\beta={{HW_BETA}}$、$\gamma={{HW_GAMMA}}$。

#### 2.2.3 ARIMA模型

ARIMA（自回归积分滑动平均）把序列表示为自回归项、差分项和移动平均项的组合。记$B$为滞后算子，$\varphi(B)$和$\theta(B)$分别为$p$阶自回归和$q$阶移动平均多项式，则ARIMA$(p,d,q)$可写为：

$$\varphi(B)(1-B)^d y_t=\theta(B)\varepsilon_t$$

其中$d$为差分阶数，$\varepsilon_t$为白噪声。ARIMA的建模流程包括平稳性检验、模型识别、参数估计、残差诊断和预测[8]。本文在候选阶数$(1,0,1)$、$(2,0,2)$、$(1,1,1)$、$(2,1,2)$、$(3,0,1)$、$(0,1,1)$中按AIC选择，最终阶数为ARIMA{{ARIMA_ORDER}}。需要指出的是，标准ARIMA不显式建模144期日周期，也不使用外生变量，这两点在高频用电数据上可能成为明显短板。

#### 2.2.4 多元线性回归

多元线性回归假设目标与特征之间存在线性关系：

$$y=X\beta+\varepsilon,\qquad \hat{\beta}=(X^\top X)^{-1}X^\top y$$

其中$X$为$n\times p$特征矩阵，$\beta$为回归系数。线性回归可解释性强、训练速度快，是因果分析的基准方法。但其假设误差独立同分布、自变量与误差不相关，且无法自动刻画交互项和非线性项。对于本文这种强周期、多变量耦合的用电需求，线性模型只能捕捉平均线性效应，容易欠拟合[26][27]。

### 2.3 时序卷积网络（TCN）

#### 2.3.1 从BP-MLP到TCN

原来的BP-MLP把t时刻的76维特征（包括人工构造的滞后、滚动和差分特征）一次性映射到下一时刻的需求。它虽然有三层隐藏层，但本质上是一个静态的非线性映射：模型不会显式地沿着时间轴维护状态，时间信息主要靠人工特征提供。为了在不依赖循环结构的前提下获得更大的时间感受野，本文采用时序卷积网络（Temporal Convolutional Network，TCN）[36][37]。

TCN是一类专门为序列建模设计的因果卷积网络，其核心思想来自WaveNet[36]：用因果卷积保证不泄漏未来，用空洞卷积扩大感受野，用残差块让深层网络稳定训练。与循环神经网络相比，TCN可以在时间维度上并行计算，训练通常更稳定；与普通一维CNN相比，TCN的因果性和空洞结构更适合预测任务。本文的TCN把72个时间步×76维特征作为输入序列，输出下一时刻的Appliances需求，属于深度前馈网络在时间序列上的扩展。

#### 2.3.2 因果卷积

普通一维卷积在时刻t使用[t−K/2, t+K/2]的窗口，预测时会看到未来。因果卷积把窗口限制在t及以前：

$$y_t=\sum_{k=0}^{K-1}w_k x_{t-dk}$$

其中K为卷积核大小，d为膨胀系数，w_k为第k个卷积核权重，x_t为第t个时间步的输入。实现上，在序列左侧填充(K−1)d个零，右侧不填充，再做无填充卷积。这样输出序列与输入序列等长，且第t个输出只依赖x_t、x_{t−d}、…、x_{t−(K−1)d}。本文的K=3，因此每个卷积核只覆盖3个时间点；未来信息在结构上被隔离，不需要额外的人工mask。

#### 2.3.3 空洞卷积与感受野

空洞卷积（dilated convolution）在卷积核的元素之间插入间隔d，使同样的参数量可以覆盖更长的时间跨度。第l个残差块的膨胀系数为d_l时，单个卷积的自由度为K，两个串联卷积的感受野为：

$$R_l=1+2(K-1)d_l$$

把L个残差块堆叠起来，总感受野为：

$$R=1+2(K-1)\sum_{l=1}^{L}d_l$$

本文取K=3、L=6、d_l=1,2,4,8,16,32，因此R=1+2×2×63=253个时间步，约42小时，远大于72步的输入窗口。也就是说，输入窗口内的任意历史时刻都可以通过有限层卷积影响输出；而浅层TCN（例如只取前3个残差块，d=1,2,4）感受野只有25步，无法充分利用一天以上的周期信息。这正是第5.6节“浅层TCN”消融实验设计的基础。

#### 2.3.4 残差块

深层网络的梯度容易在反向传播中消失。TCN的每个残差块包含两次因果空洞卷积、ReLU激活、Dropout和一条残差连接：

$$H(x)=F(x)+x$$

其中F(x)为两个因果卷积、ReLU和Dropout组成的变换，x为输入。若输入输出通道不同，残差支路使用1×1卷积进行通道匹配。残差连接让梯度可以沿恒等路径直接传回浅层，同时让每个块学习“在已有表示上还需要修正什么”，从而把6个残差块（12个卷积层）稳定地堆叠起来[38]。最后一个残差块的输出经过1×1卷积压缩为单通道，取时间维最后一个位置的数值作为一步预测。

#### 2.3.5 训练策略

TCN的训练目标仍为均方误差：

$$L=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2$$

本文使用AdamW优化器[39]（学习率{{TCN_LR}}，权重衰减{{TCN_WD}}），批大小128，最大训练{{TCN_EPOCHS}}轮，验证集RMSE早停（耐心{{TCN_PATIENCE}}轮），并用ReduceLROnPlateau在验证损失停滞时把学习率减半。梯度裁剪的阈值为1.0，Dropout概率为{{TCN_DROPOUT}}。训练集、验证集和测试集分别构造滑动窗口：训练样本的目标索引必须落在训练段，验证和测试样本只使用各自时刻及以前的信息；标准化器只在训练集上拟合。最后用3个随机种子（42、2024、7）训练并取平均，以降低初始化、Dropout和mini-batch顺序带来的方差。

#### 2.3.6 保留BP-MLP作为“浅层对照”

如果只报告TCN的结果，读者无法判断“更深的网络”是否真的带来了差异。因此本文保留原来的三层BP-MLP（256-128-64，约6.1万参数，3种子集成）作为对照；它和TCN使用同一套76维特征、同一数据划分和同一评价协议。BP-MLP是一个有用的“浅层参照”：它的输入已经包含滞后、滚动和差分特征，能够利用历史信息；TCN则进一步在原始序列上用卷积层学习时间结构。两者对比可以看出，深度结构带来的增益是否足以抵消训练成本和复杂度。

### 2.4 预测误差与统计检验

设$y_t$为实际值，$\hat{y}_t$为预测值，$e_t=y_t-\hat{y}_t$，$n$为样本数。本文使用以下指标：

$$\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{t=1}^{n}e_t^2},\qquad \mathrm{MAE}=\frac{1}{n}\sum_{t=1}^{n}|e_t|$$

$$\mathrm{MAPE}=\frac{100}{n}\sum_{t=1}^{n}\left|\frac{e_t}{y_t}\right|,\qquad \mathrm{sMAPE}=\frac{100}{n}\sum_{t=1}^{n}\frac{2|e_t|}{|y_t|+|\hat{y}_t|}$$

$$R^2=1-\frac{\sum_t(y_t-\hat{y}_t)^2}{\sum_t(y_t-\bar{y})^2}$$

RMSE对大误差更敏感，MAE对绝对误差更稳健，MAPE和sMAPE便于跨序列比较，R²衡量模型解释的方差比例。由于目标存在低值样本，MAPE会被小分母放大，本文以RMSE和MAE为主要排序依据，MAPE和sMAPE作为辅助。

仅比较点估计不足以判断模型优劣。本文使用Diebold-Mariano（DM）检验比较两个模型的预测精度。设$d_t=e_{1t}^2-e_{2t}^2$，原假设为两个模型的期望损失相等。DM统计量为：

$$\mathrm{DM}=\frac{\bar{d}}{\sqrt{\hat{\sigma}^2_{\mathrm{HAC}}/n}}$$

其中$\hat{\sigma}^2_{\mathrm{HAC}}$为Newey-West异方差自相关一致方差，滞后阶数取24（4小时）。在5%显著性水平下，若$|DM|>1.96$，则拒绝等精度假设[16]。本文还使用Wilcoxon符号秩检验对绝对误差进行非参数比较，作为DM检验的稳健性补充[17]。残差诊断使用Ljung-Box检验，检验残差是否存在显著自相关[18]。

### 2.5 本章小结

本章梳理了需求预测在生产运作管理中的位置，介绍了移动平均、指数平滑、Holt-Winters、ARIMA和多元线性回归的基本原理，阐述了TCN的因果卷积、空洞卷积、残差块、感受野和AdamW训练机制，并给出了RMSE、MAE、MAPE、sMAPE、R²、DM检验、Wilcoxon检验和Ljung-Box检验的定义。这些理论构成了后续实验设计、结果分析和运作应用的基础。

## 3 数据与探索性分析

### 3.1 数据集来源与字段

本文使用UCI机器学习库的Appliances Energy Prediction数据集[33]。该数据集记录了一栋低能耗建筑在2016年1月11日至2016年5月27日期间的室内环境、室外天气和电器用电情况，采样间隔为10分钟，共19,735条记录、29列。目标变量为Appliances，表示电器用电量（Wh）；其余28列包括日期时间、灯光用电、9个室内测点的温度和湿度、室外温度、气压、室外湿度、风速、能见度、露点温度，以及两个用于测试特征筛选能力的随机变量rv1和rv2。数据集的详细信息见表1。

[[TABLE:dataset_fields|表1 数据集字段说明]]

需要说明的是，rv1和rv2是人工加入的随机变量，与目标没有真实因果关系。本文在建模时将其剔除，并在相关性分析中验证它们与目标的相关性接近于零。这一处理既遵循了数据集的设计意图，也避免了随机噪声对模型选择造成干扰。

### 3.2 数据质量检查

数据质量检查结果如下：19,735条记录、29列，无缺失值；时间戳无重复；相邻观测的时间间隔以10分钟为主，少量间隔为20分钟或更长，说明原始数据存在少量缺测时段，但整体连续性良好。目标变量Appliances的取值范围为10—1080 Wh，均值{{TARGET_MEAN}} Wh，中位数{{TARGET_MEDIAN}} Wh，均值明显大于中位数，分布右偏，存在少量高能耗事件。目标的最小值不是0，说明建筑存在持续的基础负荷；最大值超过1000 Wh，可能对应空调、热水器等大功率设备同时启动。

右偏分布对建模有两方面影响。一方面，RMSE会被高值样本主导，模型容易偏向于拟合峰值；另一方面，MAPE在低值区间会被放大，导致指标看起来偏高。本文在结果分析中同时报告RMSE、MAE、MAPE和R²，避免单一指标的误导。表2给出了主要数值变量的描述性统计。

[[TABLE:descriptive|表2 主要变量的描述性统计]]

### 3.3 描述性统计与分布

图2给出了目标变量的全样本时序和最后21天的放大图。全样本图显示，用电需求存在明显的日周期：清晨和傍晚出现峰值，深夜降至基础负荷；周末的峰值时间整体后移，且峰值略低。放大图进一步显示，日与日之间的波形并不完全重复，天气变化和突发高能耗事件会改变峰值的幅度和持续时间。这种“强周期+强随机+多外生变量”的结构，正是单一移动平均或ARIMA难以完全刻画的原因。

[[FIG:fig01_target_series.png|图2 Appliances用电需求时序图（上：全样本；下：最后21天）]]

图3给出了目标分布和分小时箱线图。左图显示分布右偏、尖峰，右尾较长；右图显示不同小时的分布位置和离散程度差异明显，傍晚时段的中位数和上四分位数均高于凌晨时段，说明分时段建模或引入小时特征是必要的。箱线图中仍存在大量离群点，这些点既可能是真实的设备启动事件，也可能是传感器噪声。本文没有简单删除离群点，而是通过滞后特征、滚动统计和鲁棒性更强的树模型来吸收它们的影响。

[[FIG:fig02_distribution.png|图3 目标变量分布与分小时箱线图]]

### 3.4 时间序列特征

从时间维度看，数据具有三个显著特征。第一，日周期：以144个10分钟观测为周期，需求在一天内呈现“低谷—上升—峰值—回落”的形态。第二，周周期：工作日和周末的作息不同，导致相同小时的需求分布存在差异。第三，趋势与季节：1月至5月气温逐渐升高，采暖需求下降、制冷需求上升，目标均值和峰值位置随之变化。图2的全样本日平均线显示，目标在2月至3月间有波动，4月后整体抬升，这与室外温度的变化一致。

这些特征决定了本文的特征工程策略：用日历特征捕捉日周期和周周期，用滞后/滚动特征捕捉短期自相关，用外生传感器特征捕捉天气和室内环境的影响。仅依靠单一时间索引无法表达“春节”“周末”“突然降温”等事件，因此需要把时间信息拆成周期编码、周末标记和月份编码，并与滞后目标联合使用。

### 3.5 相关性分析

图4给出了与目标相关性最强的15个特征及目标本身的Pearson相关矩阵。整体来看，滞后目标和滚动均值与目标的相关性最高，说明需求的自相关是短期预测的主要信息来源；室内温度、室外温度、湿度和气压与目标存在中等程度的相关，反映了环境对用电行为的影响；日历特征与目标的相关性较弱，但它们与滞后特征组合后可以显著改善日周期和周末效应的刻画。

[[FIG:fig03_correlation.png|图4 目标与主要特征的相关性热力图]]

相关性分析只能反映线性关系，不能替代模型。比如，温度与用电需求可能是U形关系：低温时采暖、高温时制冷，中间区间需求较低。线性相关系数会低估这种非线性关系，而TCN和树模型可以自动学习。本文在5.7节的置换重要性中进一步验证了温度、湿度和滞后特征的非线性贡献。

### 3.6 数据局限

本文数据来自单一建筑、4.5个月，时间跨度较短，建筑类型、气候区域和 occupant 行为都与其它场景不同。因此，本文的结论应理解为“在该数据集和该预测任务下的方法比较”，而不是对所有楼宇或所有生产系统的普遍结论。数据的时间跨度只覆盖冬末到春末，没有经历完整的夏季制冷高峰和冬季采暖高峰，模型对极端天气的外推能力有限。此外，10分钟粒度的目标噪声较大，一步预测的精度上限受采样噪声限制。这些局限在第7章会进一步讨论。

## 4 特征工程与实验设计

### 4.1 预测任务定义

本文将预测任务定义为一步预测：在时刻$t$，使用截至$t$时刻可观测的信息，预测$t+1$时刻的Appliances用电量。形式化地，设$\mathcal{F}_t$为$t$时刻的信息集，模型学习映射

$$\hat{y}_{t+1}=f(F_t),\qquad F_t=\{\mathrm{calendar}_{t+1},\ y_t,y_{t-1},\ldots,\ \mathrm{sensor}_t\}$$

其中日历特征对应预测时刻$t+1$（未来日历是已知的），滞后目标和滚动统计只使用$t$及以前的数据，外生传感器使用$t$时刻的读数。这样定义的好处是：预测结果具有明确的运作含义（提前10分钟预警），且不会把$t+1$时刻的目标或传感器信息泄漏到特征中。

需要强调的是，本文没有采用“用当前时刻目标预测当前时刻目标”的同期拟合，也没有在划分数据后对全样本做标准化。所有特征在进入模型前都经过严格的时间对齐检查：滞后$k$期的特征在$t$时刻只能取到$y_{t-k}$，滚动窗口在$t$时刻只能覆盖$y_{t-1}$及以前，差分特征只使用$t$及以前的观测。这些约束在代码中通过`shift`和`rolling`的组合实现，并在第4.3节给出验证。

### 4.2 特征构造

本文共构造{{N_FEATURES}}维特征，分为五个特征块，如表3所示。

[[TABLE:feature_blocks|表3 特征块与维度]]

（1）日历特征（13维）：小时、分钟、星期、月份、日、是否周末、一天内的10分钟槽位，以及槽位、星期、月份的正弦/余弦编码。周期编码的作用是让模型理解“23点与0点相邻”“12月与1月相邻”，避免把周期变量当作普通数值处理。

（2）滞后特征（10维）：$y_t,y_{t-1},y_{t-2},y_{t-3},y_{t-6},y_{t-12},y_{t-24},y_{t-36},y_{t-72},y_{t-144},y_{t-288}$，分别对应10分钟、20分钟、30分钟、1小时、2小时、4小时、6小时、12小时、1天和2天前的需求。滞后特征让模型能够直接利用短期自相关和日周期。

（3）滚动统计特征（24维）：对$y_{t-1}$及以前的序列，计算窗口为6、18、36、72、144、288的均值、标准差、最小值和最大值。滚动均值刻画局部水平，滚动标准差刻画波动，滚动极值刻画峰值风险。所有滚动窗口都先对目标做`shift(1)`，确保不包含$y_t$。

（4）差分特征（4维）：$y_t-y_{t-1}$、$y_t-y_{t-6}$、$y_t-y_{t-144}$、$y_t-y_{t-288}$，分别对应10分钟、1小时、1天和2天的变化量。差分特征对非平稳趋势和突变更敏感，可以弥补滞后水平特征的不足。

（5）外生传感器特征（25维）：灯光用电、9个室内测点的温度、9个室内测点的湿度、室外温度、气压、室外湿度、风速、能见度和露点温度。这些变量反映建筑的热环境和外部天气，是空调、照明和热水负荷的重要驱动因素。

特征构造的关键是“信息可用性”而不是“特征数量”。本文没有使用目标在未来时刻的统计量，也没有使用测试集的均值和方差。对于树模型，特征不需要标准化；对于TCN和线性回归，本文使用训练集的均值和标准差做z-score标准化，验证集和测试集使用同一组参数。

### 4.3 数据划分与防泄漏

本文按时间顺序将{{N_ROWS}}条有效样本划分为训练集{{N_TRAIN}}条（70%）、验证集{{N_VAL}}条（15%）和测试集{{N_TEST}}条（15%）。训练集用于拟合模型，验证集用于选择移动平均窗口、Holt-Winters参数、ARIMA阶数、随机森林叶节点规模和神经网络早停，测试集只在最终评价时使用一次。时间顺序划分比随机划分更贴近真实部署场景：模型只能用过去预测未来，不能随机抽取未来样本训练。

防泄漏的具体措施包括：第一，先划分再标准化，标准化器只在训练集上拟合；第二，滞后和滚动特征只使用历史观测，滚动窗口先`shift(1)`；第三，ARIMA和Holt-Winters在验证/测试阶段使用真实观测滚动更新状态，而不是用预测值递归；第四，模型选择和超参数调整只看验证集，不看测试集；第五，特征重要性在验证集上计算，避免测试集信息影响解释。表4给出了数据划分的起止时间和样本量。

[[TABLE:split|表4 时间顺序划分]]

### 4.4 模型配置与超参数

本文的模型配置如表5所示。TCN使用回看{{TCN_LOOKBACK}}步×{{N_FEATURES}}维的输入序列，6个残差块（每块含两层因果空洞卷积），隐藏通道{{TCN_HIDDEN}}，卷积核大小3，膨胀系数为{{TCN_DILATIONS}}，理论感受野{{TCN_RF}}步，Dropout概率{{TCN_DROPOUT}}。优化器为AdamW（学习率{{TCN_LR}}，权重衰减{{TCN_WD}}），批大小128，最大训练{{TCN_EPOCHS}}轮，验证集RMSE早停（耐心{{TCN_PATIENCE}}轮），学习率在停滞时减半，训练3个随机种子（42、2024、7）并取平均。验证集网格从4组“回看步长×隐藏通道×膨胀块数×Dropout”配置中选择了当前配置（附录B）。原BP-MLP（{{N_FEATURES}}-256-128-64-1，约6.1万参数，3种子集成）保留为浅层对照；移动平均的窗口在验证集上从{3,6,12,24,36,72,144}中选择，最终为{{MA_WINDOW}}；Holt-Winters的周期为144，$\alpha,\beta,\gamma$在训练集上优化；ARIMA在6个候选阶数中按AIC选择，最终为ARIMA{{ARIMA_ORDER}}。随机森林采用100棵树、最大深度20、叶节点最少2个样本的固定配置：在单线程环境下，大规模网格搜索的时间成本远高于其边际收益，因此以预实验确定的合理配置作为对照。XGBoost使用1200棵树的早停版本，学习率0.03，最大深度6，子采样0.8，列采样0.8。

[[TABLE:model_config|表5 模型配置与超参数]]

### 4.5 评价协议

本文的评价分为五个层次。第一层是点预测指标：RMSE、MAE、MAPE、sMAPE和R²，在测试集上计算。第二层是不确定性：用1,000次Bootstrap重采样给出RMSE和MAE的95%置信区间。第三层是统计显著性：用DM检验比较TCN与每个对照模型的平方误差损失，用Wilcoxon符号秩检验比较绝对误差。第四层是机制解释：用消融实验比较完整模型、去掉滞后/滚动特征、去掉外生特征、去掉日历特征、浅层TCN（仅3个残差块）五种配置；用置换重要性衡量每个特征通道对验证集RMSE的贡献。第五层是运作应用：用验证集残差估计备用容量，在测试集上检验覆盖率；用非对称成本比较不同模型的期望误差成本。

所有实验在同一台计算机、同一Python环境、同一数据划分下完成。随机森林、XGBoost和神经网络都固定随机种子。为便于复现，代码将数据加载、特征构造、模型训练、评价、绘图和结果保存拆分为独立模块，运行`python run.py`即可复现全部结果。

### 4.6 本章小结

本章定义了“用t时刻信息预测t+1时刻需求”的一步预测任务，构造了76维特征，给出了70%/15%/15%的时间顺序划分和防泄漏措施，列出了6个以上模型的配置和五层次评价协议。下一章将报告实验结果。

## 5 实验结果与分析

### 5.1 整体预测精度

表6给出了全部模型在测试集上的RMSE、MAE、MAPE、sMAPE和R²。TCN的RMSE为{{TCN_RMSE}}、MAE为{{TCN_MAE}}、MAPE为{{TCN_MAPE}}%、R²为{{TCN_R2}}，在{{N_MODELS}}个模型中排名第{{TCN_RANK}}。移动平均的RMSE为{{MA_RMSE}}，Holt-Winters为{{HW_RMSE}}，ARIMA为{{ARIMA_RMSE}}，多元线性回归为{{MLR_RMSE}}，随机森林为{{RF_RMSE}}，XGBoost为{{XGB_RMSE}}。从整体上看，所有模型都能捕捉日周期，因为滞后144期特征和日历特征提供了强烈的周期信号；模型之间的差异主要体现在峰值附近的误差、突变响应和对外生变量的利用上。

[[TABLE:metrics_test|表6 测试集预测精度对比]]

需要先强调一个容易被“排名第一”掩盖的事实：TCN的RMSE（{{TCN_RMSE}}）和R²（{{TCN_R2}}）最优，但其MAE（{{TCN_MAE}}）和MAPE（{{TCN_MAPE}}%）并不是最优——BP-MLP的MAE为{{BPMLP_MAE}}、ARIMA为{{ARIMA_MAE}}，都低于TCN；BP-MLP的MAPE也更低。TCN的优势主要体现在平方误差和大误差尾部，而不是所有绝对误差指标。这一差异会贯穿后续的DM/Wilcoxon检验、分时段误差和成本分析。

图5给出了测试集前3天的预测曲线。四幅子图分别对应TCN、BP-MLP、XGBoost和ARIMA。TCN、BP-MLP和XGBoost都能跟踪日周期的上升和下降，但在峰值处都有不同程度的低估；ARIMA的曲线在日周期上略显滞后，但其峰值MAE反而最低。这一直观对比说明，不同模型在不同时段的相对优势并不一致，不能只看全样本平均值。

[[FIG:fig05_pred_vs_actual.png|图5 测试集前3天的预测曲线对比]]

图6是TCN的预测值对实际值散点图。低值区（小于100 Wh）的样本密集分布在45度线附近，说明基础负荷和日常波动拟合较好；高值区的实际值对应的预测仍集中在较低区间，说明模型对峰值的外推能力有限。这一峰值低估是RMSE的主要来源，也解释了为什么TCN在峰值时段的MAE略高于ARIMA和BP-MLP（表9）；但TCN的RMSE仍低于它们，说明它在其它样本上减少了更大的平方误差。

[[FIG:fig06_scatter.png|图6 TCN预测值与实际值散点图]]

### 5.2 与课本方法的对比

表7给出了TCN相对各对照模型的RMSE改进比例和DM检验结果。与移动平均相比，TCN的RMSE降低{{TCN_VS_MA_RMSE_PCT}}%，MAE降低{{TCN_VS_MA_MAE_PCT}}%；与Holt-Winters相比，RMSE降低{{TCN_VS_HW_RMSE_PCT}}%，MAE降低{{TCN_VS_HW_MAE_PCT}}%；与ARIMA相比，RMSE降低{{TCN_VS_ARIMA_RMSE_PCT}}%，MAE变化{{TCN_VS_ARIMA_MAE_PCT}}%（负值表示TCN的MAE更高）；与多元线性回归相比，RMSE降低{{TCN_VS_MLR_RMSE_PCT}}%，MAE降低{{TCN_VS_MLR_MAE_PCT}}%。与原BP-MLP相比，TCN的RMSE降低{{TCN_VS_BPMLP_RMSE_PCT}}%，但MAE变化{{TCN_VS_BPMLP_MAE_PCT}}%（负值表示TCN的MAE更高）。DM检验的p值分别为{{DM_MA_P}}（移动平均）、{{DM_HW_P}}（Holt-Winters）、{{DM_ARIMA_P}}（ARIMA）、{{DM_MLR_P}}（线性回归）、{{DM_BPMLP_P}}（BP-MLP），在5%水平下{{DM_SIGNIFICANCE_TEXT}}。这说明TCN相对课本方法和原BP-MLP的RMSE优势是真实的，但并非所有误差指标都同步改进。

[[TABLE:dm|表7 相对课本方法与机器学习基线的改进及DM检验]]

这一结果并不意外。移动平均只使用最近{{MA_WINDOW}}期的平均，无法区分工作日/周末，也无法利用温度和湿度；Holt-Winters虽然建模了日周期，但参数是全局的，无法对不同天气、不同时段做条件化的响应；ARIMA不显式建模144期日周期，也不使用外生变量，因而在强周期、多变量的用电数据上处于劣势；多元线性回归只能捕捉线性关系，无法表达温度与需求之间的U形关系。TCN在72步输入窗口上通过因果空洞卷积学习多尺度时序模式，同时融合滞后、滚动和外生特征，其感受野覆盖约42小时，因此能够利用比单步滞后更长的上下文。

但也要看到，TCN相对课本方法的提升并不是“免费”的。它需要更多的特征工程、更长的训练时间和更多的超参数。移动平均只需一个窗口参数，Holt-Winters只需三个平滑参数，ARIMA只需选择阶数，而TCN需要选择回看步长、残差块数、隐藏通道、膨胀系数、Dropout、学习率、权重衰减、批大小和早停耐心等。对于数据量小、结构简单的场景，课本方法可能更划算；对于高频、多变量、非线性的场景，TCN的优势才明显。这一权衡是本文想强调的“方法适配”而非“方法崇拜”。

### 5.3 与机器学习强基线的对比

随机森林和XGBoost都是表格数据上的常用强基线，但二者在本文的时间外推任务上表现分化。随机森林的RMSE为{{RF_RMSE}}，XGBoost为{{XGB_RMSE}}；TCN的RMSE为{{TCN_RMSE}}。TCN相对XGBoost的RMSE改进了{{TCN_VS_XGB_RMSE_PCT}}%，MAE也低于XGBoost（{{TCN_MAE}}对{{XGB_MAE}}），但DM检验下两者差异不显著（p={{DM_XGB_P}}），只能视为“点估计略优、统计上同一量级”。相对随机森林，TCN的RMSE改进了{{TCN_VS_RF_RMSE_PCT}}%；相对原BP-MLP，TCN的RMSE改进了{{TCN_VS_BPMLP_RMSE_PCT}}%，MAE变化{{TCN_VS_BPMLP_MAE_PCT}}%（负值表示TCN的MAE更高）。

随机森林表现较弱的原因可能有三点。第一，bagging树模型对训练期分布的记忆较强，而测试期处于5月下旬，温度与用电结构较训练期发生变化；第二，树模型的预测是分段常数，难以外推超过训练范围的峰值；第三，固定深度/叶节点配置在验证集上尚可，但在测试期泛化不足。XGBoost通过boosting、正则化和早停，在这种分布漂移下表现更稳健。这一结果提醒我们，不能假设所有机器学习模型都优于课本方法，模型选择要结合数据的时间结构、分布漂移和部署条件。

从偏差-方差角度看，随机森林通过bagging降低方差，XGBoost通过boosting降低偏差，TCN通过多层因果卷积在时间维度上共享参数并扩大感受野。三者各有适用条件：随机森林对噪声和离群点更稳健，XGBoost在特征交互复杂、样本量充足时表现突出，TCN在需要长感受野、并行训练、平滑时序表示和多尺度模式时更有优势。本文的结论不是“TCN全面优于树模型”，而是“TCN在RMSE/R²意义下提供了显著的精度提升，并与XGBoost处于同一量级；MAE/MAPE和成本指标则有不同的排序，选择模型应结合数据规模、部署成本、可解释性要求和维护能力”。

### 5.4 统计显著性检验

表8给出了TCN与各对照模型的DM检验和Wilcoxon检验结果。DM检验的原假设是两个模型的期望平方误差相等；统计量为负表示TCN的损失更小。Wilcoxon检验对绝对误差的秩次进行比较，不依赖正态假设。DM检验下，TCN相对移动平均、Holt-Winters、ARIMA（p={{DM_ARIMA_P}}）、多元线性回归、随机森林和BP-MLP（p={{DM_BPMLP_P}}）的平方误差差异均显著；相对XGBoost（p={{DM_XGB_P}}）不显著。Wilcoxon检验下，TCN相对所有对照模型的绝对误差差异均显著（p<0.05）。需要特别注意：TCN的MAE高于ARIMA和BP-MLP，但DM检验和Wilcoxon检验仍然显著，原因是两个检验针对的是逐样本的误差损失分布与秩次，而不是简单的均值排序；TCN可能在多数样本上占优，但少数大误差抬高了MAE。这再次说明“统计显著”不等于“每个指标都更优”。

[[TABLE:wilcoxon|表8 Wilcoxon符号秩检验结果]]

统计显著并不等于经济显著。对于10分钟粒度的短期预测，RMSE降低几Wh可能只对应很小的备用容量变化；但对于峰值时段，几十Wh的误差可能触发不同的调度决策。本文在第6章把误差转化为备用容量和成本，正是为了回答“精度提升是否值得”的问题。

### 5.5 分时段误差分析

图7给出了TCN、XGBoost、Holt-Winters、ARIMA、移动平均（以及BP-MLP的对照表）在24个小时上的MAE。整体来看，所有模型在凌晨低负荷时段的误差较小，在傍晚峰值时段的误差较大。TCN在峰值时段的MAE为{{PEAK_TCN_MAE}}，低于XGBoost（46.04）、Holt-Winters（48.40）和移动平均（40.90），但高于BP-MLP（{{PEAK_BPMLP_MAE}}）和ARIMA（{{PEAK_ARIMA_MAE}}）。因此不能笼统地说TCN在峰值时段更强：它相对树模型和部分课本方法有优势，但相对ARIMA和BP-MLP仍有差距。TCN的RMSE优势更多来自其它样本上的平方误差降低，而不是峰值MAE的降低。

[[FIG:fig09_error_by_hour.png|图7 分时段预测误差（测试集）]]

表9给出了峰值时段（7—9点、18—21点）和非峰值时段的MAE对比。TCN在峰值时段的MAE为{{PEAK_TCN_MAE}}，非峰值时段为{{OFFPEAK_TCN_MAE}}；BP-MLP分别为{{PEAK_BPMLP_MAE}}和{{OFFPEAK_BPMLP_MAE}}；Holt-Winters分别为{{PEAK_HW_MAE}}和{{OFFPEAK_HW_MAE}}；ARIMA分别为{{PEAK_ARIMA_MAE}}和{{OFFPEAK_ARIMA_MAE}}。TCN的峰值误差低于Holt-Winters、移动平均和XGBoost，但高于BP-MLP和ARIMA；这说明更深的TCN并没有在所有时段都优于浅层BP-MLP，ARIMA的一步滤波在峰值段也仍有竞争力。这一结果提醒我们，不同模型在不同时间段的相对优势并不一致，评价时不能只看全样本平均值或单一排名。

[[TABLE:peak|表9 峰值/非峰值时段误差对比]]

### 5.6 消融实验

表10和图8给出了消融实验的结果。这里每个变体只训练1个种子（最多40轮），因此应与3种子集成的主结果区分开看。完整单种子模型的RMSE为{{ABL_FULL_RMSE}}；去掉滞后/滚动/差分特征后，RMSE升至{{ABL_NOLAG_RMSE}}，说明历史需求信息是短期预测的主要来源；去掉外生传感器特征后RMSE为{{ABL_NOEXOG_RMSE}}，略低于完整单种子模型，说明外生特征与历史特征存在一定冗余；去掉日历特征后RMSE为{{ABL_NOTIME_RMSE}}，明显高于完整模型，说明显式的周期编码仍然重要。浅层TCN（仅3个残差块）的RMSE为{{ABL_SHALLOW_RMSE}}，略低于完整单种子模型，说明“更深”并不必然更好：深度带来的收益可能被优化难度和方差抵消。完整3种子集成模型的测试RMSE（{{TCN_RMSE}}）仍优于所有消融变体。因此不能简单按“特征块重要性”或“层数越多越好”排序，需要结合置换重要性、验证集选择和集成稳定性综合判断。

[[TABLE:ablation|表10 消融实验]]

[[FIG:fig11_ablation.png|图8 消融实验：不同特征块对TCN的贡献]]

从消融结果看，历史需求特征（差分、滞后、滚动）是最重要的特征块，日历特征次之，外生传感器特征在TCN中反而呈现冗余。这一结果与“天气一定重要”的直觉不完全一致：在本数据中，室内外温湿度信息已经通过滞后目标和滚动特征部分反映，模型在验证集上更依赖时序本身的惯性。消融实验也提醒我们，特征工程不是越多越好：如果去掉某个特征块后误差没有明显上升，说明该块信息与其他特征冗余，保留它只会增加模型复杂度和过拟合风险。不过，外生特征的冗余结论只适用于本数据与当前TCN配置，不应外推到其它楼宇或其它预测任务。

### 5.7 特征重要性

图9给出了TCN的置换重要性前20名。置换重要性的计算方法是：在验证集上随机打乱某一列（对所有窗口、所有时间步），观察RMSE相对基线的增加量；增加越多，说明该特征通道越重要。排名靠前的是diff_1（一阶差分，约9.05 Wh）、diff_6（1小时差分，约4.10 Wh）、diff_288（2天差分，约3.41 Wh）、diff_144（1天差分，约3.16 Wh）、lag_144、lag_288、lag_1、lag_2、slot_sin、lag_6。差分和滞后特征占据主导，说明TCN学到的首要信息仍是“需求变化的方向与幅度”以及“昨天/两天前的水平”；slot_sin、slot_cos、dow_sin等日历编码也进入前15名，T1等温度特征的相对重要性较低。这与5.6节“外生特征冗余”的消融结果一致。

[[FIG:fig10_feature_importance.png|图9 TCN特征重要性（Top 20）]]

将TCN的置换重要性与随机森林/XGBoost的节点重要性对比可以发现，三类模型都高度依赖与目标历史相关的特征（差分、滞后、滚动），但排序不同：TCN更依赖diff_1等差分特征，树模型更倾向于使用能够直接切分空间的温度、湿度和小时特征。这种差异不说明谁更“正确”，而是反映了不同模型的归纳偏置：树模型擅长轴对齐的分段常数，TCN擅长平滑的时序卷积表示。

### 5.8 残差诊断

图10给出了TCN残差的分布和自相关函数。残差（实际值减预测值）均值为-3.14 Wh，说明模型平均略微高估需求；标准差为58.48 Wh，分布右偏、厚尾，说明少数大误差仍然存在。一阶ACF约为0.006，短期自相关已很弱，但Ljung-Box检验在24阶上的p值为{{LJUNG_BOX_P}}（小于0.05），说明更高阶仍存在残余自相关。残差诊断并不意味着模型无效，而是说明还有改进空间：可以加入更长窗口、使用LSTM/GRU/Transformer等循环或注意力模型，或对残差建立修正模型。

[[FIG:fig07_residuals.png|图10 TCN残差分布与ACF]]

残差诊断还提示我们，点预测指标会掩盖误差的时间结构。两个模型可能有相同的RMSE，但一个模型的误差集中在峰值、另一个模型的误差均匀分布，它们对运作决策的影响完全不同。本文在第6章的分时段误差和备用容量分析，正是为了揭示这种结构。

### 5.9 本章小结

本章报告了整体精度、与课本方法和机器学习基线的对比、DM/Wilcoxon检验、分时段误差、消融实验、特征重要性和残差诊断。主要发现是：TCN的RMSE和R²排名第1，相对移动平均、Holt-Winters、ARIMA、线性回归、随机森林、BP-MLP的平方误差差异在DM检验下显著，相对XGBoost不显著；但TCN的MAE/MAPE高于BP-MLP和ARIMA，说明“更深”的收益主要体现在平方误差和大误差尾部，不是所有指标同步改善。随机森林在该测试期表现较弱；消融显示滞后/差分特征和日历特征重要，外生传感器特征在TCN中存在冗余，浅层TCN在单种子消融中甚至略优于完整TCN，说明深度本身不是决定性因素。残差仍存在高阶自相关。下一章把这些发现转化为运作决策指标。

## 6 预测结果在运作管理中的应用

### 6.1 备用容量与安全库存

在库存管理中，安全库存用于吸收提前期内的需求波动：$SS=z\sigma_d\sqrt{L}$，其中$z$为服务水平对应的分位数，$\sigma_d$为需求标准差，$L$为提前期[19]。本文借用这一思想，把预测误差的标准差视为需求波动，把提前期设为10分钟、1小时和1天，计算不同模型所需的备用容量。备用容量越大，意味着为了达到同样的覆盖率需要预留更多资源；在电力系统中，这对应旋转备用或需求响应储备；在库存系统中，这对应安全库存。

表11给出了各模型在95%服务水平下的备用容量和测试集覆盖率。TCN在1小时提前期下的备用容量为{{RESERVE_TCN_1H}} Wh，Holt-Winters为{{RESERVE_HW_1H}} Wh，ARIMA为{{RESERVE_ARIMA_1H}} Wh。相对ARIMA，TCN减少约{{RESERVE_REDUCTION_PCT}}%的备用容量；相对Holt-Winters，减少约{{RESERVE_REDUCTION_VS_HW_PCT}}%。不过，XGBoost的备用容量（228.64 Wh）更低，BP-MLP（232.95 Wh）与TCN几乎相同；因此TCN的备用容量优势主要体现在相对ARIMA/Holt-Winters等课本方法，而不是相对所有机器学习模型。覆盖率方面，TCN在1小时提前期下达到{{COVERAGE_TCN_1H}}，高于95%的目标；ARIMA为{{COVERAGE_ARIMA_1H}}，两者都偏保守。这说明按验证集残差标准差设定的备用容量足以覆盖测试集的大部分波动，但也意味着备用容量还有压缩空间。

[[TABLE:reserve|表11 不同模型的备用容量与覆盖率]]

[[FIG:fig12_reserve.png|图11 备用容量与覆盖率对比]]

需要说明的是，$SS=z\sigma\sqrt{L}$假设误差独立同分布，而本文的残差存在正自相关，因此该公式会低估长提前期的备用需求。本文用它做“相对比较”而非“绝对定额”：在相同假设下，误差标准差更小的模型所需备用更少，这一相对结论是稳健的。实际部署时，应使用滚动回测和分位数回归估计更精确的备用曲线。

### 6.2 峰谷时段运行建议

分时段误差分析显示，傍晚峰值时段的预测误差最大，也是备用容量最紧张的时段。基于这一发现，可以给出三条运行建议。第一，在峰值时段前1—2小时启动预防性调度，比如提前开启储能、调整空调设定点、推迟非关键负荷；第二，把TCN的预测结果与规则型阈值结合，当预测峰值超过历史同时段95%分位数时触发人工复核；第三，针对峰值时段单独训练模型或增加峰值样本权重，以降低峰值低估的概率。

从生产运作的角度看，峰值预测的价值不仅在于“预测得更准”，还在于“提前多久知道”。10分钟提前期适合实时控制，1小时提前期适合机组组合和需求响应，1天提前期适合检修计划和采购。本文的一步预测协议对应10分钟提前期；如果要支持更长的提前期，需要把任务改为多步预测，并重新评估误差累积。这是第7章展望的内容之一。

### 6.3 非对称成本分析

在报童模型中，欠预测成本$c_u$和过预测成本$c_o$决定了最优决策分位数。本文假设$c_u=3$、$c_o=1$，即缺货/短供的代价是过量/闲置的3倍，计算各模型的期望误差成本：

$$C=\frac{1}{n}\sum_{t=1}^{n}\left[c_u\max(y_t-\hat{y}_t,0)+c_o\max(\hat{y}_t-y_t,0)\right]$$

表12给出了结果。TCN的期望成本为{{COST_TCN}}，ARIMA为{{COST_ARIMA}}，XGBoost为{{COST_XGB}}，BP-MLP为54.11，Holt-Winters为{{COST_HW}}。TCN的RMSE最低，但MAE不是最低；其期望成本位于BP-MLP与ARIMA之间：低于BP-MLP（54.11），但略高于ARIMA（52.70）和XGBoost（51.78）。TCN的欠预测均值为{{UNDER_TCN}}、过预测均值为{{OVER_TCN}}；ARIMA分别为{{UNDER_ARIMA}}和{{OVER_ARIMA}}。TCN的欠预测比ARIMA略少，但过预测更多；在$c_u=3$的设定下，过猜测多出的成本超过了欠预测减少的收益，因此总成本更高。BP-MLP的成本更高则是因为它的欠预测更多（14.07）。这一结果说明点预测的RMSE排名与决策成本排名并不一致；如果目标是降低期望成本，应在训练中引入非对称损失，或对预测值做分位数调整。

[[TABLE:cost|表12 非对称误差成本]]

非对称成本分析把“预测精度”翻译成了“经营成本”，使不同模型可以在同一经济尺度上比较。对于课程大作业而言，这一步是从“机器学习实验”走向“运作管理研究”的关键：预测模型不是目的，支持决策才是目的。

### 6.4 管理启示

本文的实验可以引出四点管理启示。第一，数据基础设施决定预测上限。本文的TCN之所以能取得较好的精度，很大程度上是因为数据提供了10分钟粒度、29个属性和4.5个月的历史；如果只有月度汇总数据，复杂的非线性模型未必优于指数平滑。第二，方法选择要与数据特征匹配。高频、多变量、非线性的场景适合TCN和树模型；低频、平稳、样本少的场景适合移动平均和指数平滑。第三，预测评价要超越单一指标。RMSE、MAE、MAPE、统计检验、分时段误差和决策成本应该结合使用，避免“平均精度很好但峰值总是低估”的陷阱。第四，预测需要运维。模型会随着季节、设备、occupant行为变化而退化，需要定期回测、监控残差和再训练。

## 7 结论与展望

### 7.1 主要结论

本文以《生产运作管理》（第7版）第6章“需求预测”为理论依据，基于UCI Appliances Energy Prediction数据集，系统比较了基于PyTorch实现的TCN与移动平均、Holt-Winters、ARIMA、多元线性回归、随机森林等算法，并保留了原BP-MLP与XGBoost作为参照。主要结论如下。

（1）TCN在测试集上取得RMSE={{TCN_RMSE}}、MAE={{TCN_MAE}}、MAPE={{TCN_MAPE}}%、R²={{TCN_R2}}，在{{N_MODELS}}个模型中RMSE排名第{{TCN_RANK}}。但它的MAE和MAPE并非最优：BP-MLP的MAE（{{BPMLP_MAE}}）和ARIMA的MAE（{{ARIMA_MAE}}）更低。TCN主要降低了平方误差和大误差尾部，而不是所有绝对误差指标。

（2）相对移动平均、Holt-Winters、ARIMA和多元线性回归，TCN的RMSE分别降低{{TCN_VS_MA_RMSE_PCT}}%、{{TCN_VS_HW_RMSE_PCT}}%、{{TCN_VS_ARIMA_RMSE_PCT}}%和{{TCN_VS_MLR_RMSE_PCT}}%；DM检验下TCN相对这四者以及随机森林、BP-MLP的平方误差差异显著，相对XGBoost（p={{DM_XGB_P}}）不显著；Wilcoxon检验下TCN相对所有对照均显著。统计显著与MAE的排序不一致，说明“显著”不等于每个误差指标都更优。

（3）与XGBoost相比，TCN的RMSE略低{{TCN_VS_XGB_RMSE_PCT}}%，两者处于同一量级；相对原BP-MLP，TCN的RMSE降低{{TCN_VS_BPMLP_RMSE_PCT}}%，但MAE变化{{TCN_VS_BPMLP_MAE_PCT}}%（负值表示更高）；随机森林在测试期表现较弱（相对RMSE为{{TCN_VS_RF_RMSE_PCT}}%）。这说明“更深”不是无条件的胜利：TCN改善了平方误差，但BP-MLP在平均绝对误差上仍有优势，模型结构要与评价指标和业务成本匹配。

（4）消融与置换重要性显示，滞后/差分特征贡献最大，diff_1、diff_6、diff_288、diff_144、lag_144等历史需求通道排名靠前；日历特征重要，外生传感器特征在TCN中存在冗余；浅层TCN在单种子消融中甚至略优于完整TCN，说明“更深”本身不是决定因素，网络结构要与数据和训练策略匹配。

（5）把预测误差转化为备用容量和非对称成本后，TCN相对ARIMA减少约{{RESERVE_REDUCTION_PCT}}%的备用容量，但仍高于XGBoost；在$c_u=3$的非对称成本下，TCN的期望成本（{{COST_TCN}}）低于BP-MLP（54.11）但高于ARIMA（{{COST_ARIMA}}）和XGBoost（{{COST_XGB}}）。这说明RMSE提升不必然带来成本下降，决策层需要同时关注误差方向与成本结构。

### 7.2 研究局限

本文存在四方面局限。第一，数据只来自单一建筑、4.5个月，外部有效性有限；第二，预测任务是一步预测（提前10分钟），没有评估多步预测的误差累积；第三，只做了点预测，没有给出预测区间和概率校准；第四，TCN是卷积结构，不维护循环状态，对超长依赖的建模仍受感受野和窗口长度约束，残差仍存在低阶自相关。此外，本文的备用容量公式假设误差独立同分布，与实际残差的自相关结构不完全一致，绝对数值应谨慎使用。

### 7.3 未来展望

未来可以从四个方向扩展。第一，引入LSTM、GRU或Transformer等序列模型，显式建模长短期依赖，并与本文的TCN对比；同时可尝试非对称损失或分位数损失，以改善MAE和成本指标。第二，开展多步预测和滚动 origin 评估，研究误差随提前期的增长规律。第三，采用分位数回归、 conformal prediction 或贝叶斯神经网络给出预测区间，把不确定性纳入备用容量和调度决策。第四，开展跨建筑、跨季节的迁移学习，检验模型在不同场景下的泛化能力。对于课程大作业而言，本文已经完成了“数据—特征—模型—评价—应用”的闭环，后续工作可以在任一环节深入。

## 参考文献

[1] 陈荣秋, 马士华, 崔南方, 关旭. 生产运作管理: 第7版[M]. 北京: 机械工业出版社, 2025.

[2] 陈荣秋, 马士华. 生产与运作管理: 第6版[M]. 北京: 机械工业出版社, 2017.

[3] RUMELHART D E, HINTON G E, WILLIAMS R J. Learning representations by back-propagating errors[J]. Nature, 1986, 323(6088): 533-536.

[4] HORNIK K, STINCHCOMBE M, WHITE H. Multilayer feedforward networks are universal approximators[J]. Neural Networks, 1989, 2(5): 359-366.

[5] LECUN Y, BENGIO Y, HINTON G. Deep learning[J]. Nature, 2015, 521(7553): 436-444.

[6] KINGMA D P, BA J. Adam: A method for stochastic optimization[C]//Proceedings of the 3rd International Conference on Learning Representations (ICLR). 2015.

[7] SRIVASTAVA N, HINTON G, KRIZHEVSKY A, et al. Dropout: a simple way to prevent neural networks from overfitting[J]. Journal of Machine Learning Research, 2014, 15(1): 1929-1958.

[8] BOX G E P, JENKINS G M, REINSEL G C, et al. Time series analysis: forecasting and control: 5th ed[M]. Hoboken: Wiley, 2015.

[9] HYNDMAN R J, ATHANASOPOULOS G. Forecasting: principles and practice: 3rd ed[M]. Melbourne: OTexts, 2021.

[10] MAKRIDAKIS S, SPILIOTIS E, ASSIMAKOPOULOS V. The M4 Competition: 100,000 time series and 61 forecasting methods[J]. International Journal of Forecasting, 2020, 36(1): 54-74.

[11] ZHANG G P. Time series forecasting using a hybrid ARIMA and neural network model[J]. Neurocomputing, 2003, 50: 159-175.

[12] ZHANG G, PATUWO B E, HU M Y. A simulation study of artificial neural networks for nonlinear time-series forecasting[J]. Computers & Operations Research, 2001, 28(4): 381-396.

[13] CANDANEDO L M, FELDHEIM V, DERAMAIX D. Data driven prediction models of energy use of appliances in a low-energy house[J]. Energy and Buildings, 2017, 140: 81-97.

[14] BREIMAN L. Random forests[J]. Machine Learning, 2001, 45(1): 5-32.

[15] CHEN T, GUESTRIN C. XGBoost: a scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2016: 785-794.

[16] DIEBOLD F X, MARIANO R S. Comparing predictive accuracy[J]. Journal of Business & Economic Statistics, 1995, 13(3): 253-263.

[17] WILCOXON F. Individual comparisons by ranking methods[J]. Biometrics Bulletin, 1945, 1(6): 80-83.

[18] LJUNG G M, BOX G E P. On a measure of lack of fit in time series models[J]. Biometrika, 1978, 65(2): 297-303.

[19] SILVER E A, PYKE D F, THOMAS D J. Inventory and production management in supply chains: 4th ed[M]. Boca Raton: CRC Press, 2016.

[20] HAX A C, CANDEA D. Production and inventory management[M]. Englewood Cliffs: Prentice-Hall, 1984.

[21] VOLLMANN T E, BERRY W L, WHYBARK D C, et al. Manufacturing planning and control for supply chain management: 5th ed[M]. New York: McGraw-Hill, 2005.

[22] CHOPRA S, MEINDL P. Supply chain management: strategy, planning, and operation: 7th ed[M]. Harlow: Pearson, 2019.

[23] HONG T, FAN S. Probabilistic electric load forecasting: a tutorial review[J]. International Journal of Forecasting, 2016, 32(3): 914-938.

[24] SYNTETOS A A, BABAI M Z, BOYLAN J E, et al. Supply chain forecasting: theory, practice, their gap and the future[J]. European Journal of Operational Research, 2016, 252(1): 1-26.

[25] PETROPOULOS F, APILETTI D, ASSIMAKOPOULOS V, et al. Forecasting: theory and practice[J]. International Journal of Forecasting, 2022, 38(3): 705-871.

[26] 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.

[27] 李航. 统计学习方法: 第2版[M]. 北京: 清华大学出版社, 2019.

[28] 马士华, 林勇. 供应链管理: 第5版[M]. 北京: 机械工业出版社, 2016.

[29] PEDREGOSA F, VAROQUAUX G, GRAMFORT A, et al. Scikit-learn: machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.

[30] SEABOLD S, PERKTOLD J. Statsmodels: econometric and statistical modeling with Python[C]//Proceedings of the 9th Python in Science Conference. 2010: 92-96.

[31] HARRIS C R, MILLMAN K J, VAN DER WALT S J, et al. Array programming with NumPy[J]. Nature, 2020, 585(7825): 357-362.

[32] MCKINNEY W. Data structures for statistical computing in Python[C]//Proceedings of the 9th Python in Science Conference. 2010: 56-61.

[33] CANDANEDO L. Appliances energy prediction[DS/OL]. UCI Machine Learning Repository, 2017. DOI: 10.24432/C5VC8G.

[34] 刘思峰, 党耀国, 方志耕, 等. 灰色系统理论及其应用: 第5版[M]. 北京: 科学出版社, 2010.

[35] 王振龙. 时间序列分析[M]. 北京: 中国统计出版社, 2000.

[36] OORD A V D, DIELEMAN S, ZEN H, et al. WaveNet: a generative model for raw audio[J]. arXiv preprint arXiv:1609.03499, 2016.

[37] BAI S, KOLTER J Z, KOLTUN V. An empirical evaluation of generic convolutional and recurrent networks for sequence modeling[J]. arXiv preprint arXiv:1803.01271, 2018.

[38] HE K, ZHANG X, REN S, et al. Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 770-778.

[39] LOSHCHILOV I, HUTTER F. Decoupled weight decay regularization[C]//Proceedings of the International Conference on Learning Representations (ICLR). 2019.

[40] GREFF K, SRIVASTAVA R K, KOUTNIK J, et al. LSTM: a search space odyssey[J]. IEEE Transactions on Neural Networks and Learning Systems, 2017, 28(10): 2222-2232.

## 附录

### 附录A 代码结构

本文的程序采用PyCharm工程组织，入口为`run.py`，核心代码位于`src/`目录。主要模块包括：`config.py`（路径、特征、模型和绘图配置）、`data_loader.py`（数据加载与质量检查）、`preprocess.py`（特征工程、数据划分、标准化）、`models/tcn.py`（PyTorch实现的TCN：因果膨胀卷积、残差块、训练与3种子集成）、`models/ann.py`（原BP-MLP基线，保留作浅层对照）、`models/baselines.py`（移动平均、Holt-Winters、ARIMA、季节朴素、随机游走）、`models/ml_models.py`（线性回归、随机森林、XGBoost）、`evaluate.py`（指标、Bootstrap、DM、Wilcoxon、残差诊断）、`application.py`（备用容量、非对称成本、峰谷分析）、`visualize.py`（全部图表）和`main.py`（实验编排）。`scripts/tune_tcn.py`用于TCN超参数网格，`scripts/tune_ann.py`保留用于BP-MLP基线，`scripts/download_data.py`用于数据下载。

### 附录B 主要超参数

[[TABLE:tcn_tuning|表B1 TCN超参数网格]]

### 附录C 补充结果

[[TABLE:ma_trials|表C1 移动平均窗口选择]]

[[TABLE:arima_orders|表C2 ARIMA候选阶数]]

[[TABLE:rf_trials|表C3 随机森林配置选择]]
