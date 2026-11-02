# 行为神经科学论文：文献依据、研究主线与六张主图设计

**使用方式：先阅读第1节和六图总表，再按第5节逐张组织图。第6–8节给出统计口径、现有文件来源和待完成工作。**

调研日期：2026-10-28。代码依据：`a9f80f7`。对象：当前保留的六类模型及已经保存的行为、回放和模拟结果。本文件是论文组织与作图说明，不是已经完成的统计检验或论文结论。本次只核对已有结果和文献，没有重新拟合、重新评估TEST或改动原有图。

## 1. 这篇文章应该回答什么

### 1.1 建议的中心问题与题目

**在视觉信息质量有限、候选路径共享节点的任务中，猴子如何协调看哪里、何时停止搜寻，以及最终选择哪条路径？**

建议工作题目：

> **视觉不确定性下猕猴的主动信息采样与路径决策**
>
> *Active information sampling and path decisions under visual uncertainty in macaques*

如果最终补充的模型检验足够有力，可使用更强调计算解释的副标题：*A Bayesian inference and diffusion-race account*。不要在标题里先断言“最优”“神经证据累积机制”或“遗忘提高决策表现”。

建议主线是：**清晰度变化伴随探索投入和选择质量变化；搜索和停止与已访问的奖励结构相关；一个结合视觉belief更新、注视策略和路径扩散竞争的模型，对这些相互关联的行为提供统一、可检验但不完全的解释。**

这比“尝试了六种网络，哪一种准确率最高”更适合作为行为神经科学论文。六类模型承担基准、机制对照和稳健性检验；六张图分别回答六个科学问题，不是一张图介绍一个模型。

### 1.2 文献决定的贡献边界

路径竞争式证据累积并非新的起点：Solway与Botvinick已经把累积模型用于树状路径决策；主动注视与停止的联合解释也已有研究。[R01](https://doi.org/10.1073/pnas.1505483112)、[R03](https://doi.org/10.1371/journal.pcbi.1008863)、[R04](https://doi.org/10.7554/eLife.63436)

本研究应突出这一组合：**非人灵长类＋可控的周边图形清晰度＋共享节点的八路径选择＋自主搜索终止＋由模型自行生成的完整眼动与选择序列。** 这是与所核对文献的差异，不据此宣称全球首次。

当前模型包含Bayesian更新，但注视权重和DDM分数网络由行为拟合，并没有求解奖励率最优策略。因此称为“Bayesian inference–diffusion race model”合适；称为“已证明的normative最优策略”不合适。现有数据没有神经记录，模型潜变量不能写成实际神经活动。

## 2. 关键词与文献调研范围

### 2.1 核心关键词

| 研究层面 | 中文关键词 | 英文检索词 | 本文用途 |
|---|---|---|---|
| 任务与被试 | 猕猴；主动视觉采样；凝视依赖呈现 | macaque; active visual sampling; gaze-contingent display; foveated vision | 将任务放进主动感知研究 |
| 决策问题 | 价值决策；树状搜索；多步路径选择 | value-based decision making; tree search; multistep choice; structured decision making | 突出路径共享节点与奖励整合 |
| 信息质量 | 感觉不确定性；周边视觉；对比度 | sensory uncertainty; peripheral information; visual contrast; information reliability | 区分感知质量与任务奖励难度 |
| 机制 | Bayesian belief updating; multi-alternative diffusion race; stopping rule; memory decay | 同左；另加 endogenous gaze; first-passage time | 串联探索、停止与选择 |
| 证据与检验 | 闭环生成；行为预测；模型可辨识性 | generative validation; held-out prediction; model recovery; parameter recovery | 避免只有准确率或漂亮累积曲线 |

检索组合包括：`"tree search" "eye tracking"`、`"information sampling" "stopping"`、`"multi-alternative" "gaze" "diffusion"`、`"attention-modulated decisions"`、`"macaque" "decision uncertainty"`、`"information gathering" "neural networks"`。

本次为针对论文设计的深度定向检索，截止2026-10-28，沿关键论文参考文献追溯；不是穷尽性系统综述。下列16篇分为13篇原始研究、1篇会议论文和2篇建模方法文章。核心判断核对原文正文或图注；少数出版站访问受限时使用作者存档、PubMed/PMC或机构版本。没有用二手介绍替代研究结果，也不把不同论文里的“contrast”“uncertainty”“time”默认视为相同变量。

### 2.2 最值得借鉴的研究思路

| 文献 | 别人如何组织问题和证据 | 对我们最直接的启发 | 不能直接照搬的部分 |
|---|---|---|---|
| **R01 Solway & Botvinick, 2015, PNAS** | Fig.1介绍树；Fig.3–4用路径价值差解释选择和决策时间，并叠加模型；比较不同搜索算法 | 必须分析路径级奖励和树结构，不能只报告14类眼动准确率 | 其“最佳相对次佳”边界、分阶段决策与我们固定绝对边界不同；本研究不能声称首次将DDM用于树搜索 |
| **R02 Callaway, Yu & Mattar, 2024, CogSci会议论文** | Fig.1展示凝视揭示奖励与单trial序列；Fig.2分节点深度和图结构转移；Fig.3进一步检验搜索延续 | 眼动序列本身可检验搜索结构；先做行为分析，再解释潜在算法 | 他们的深度、正负奖励及任务动作与我们不同；只看位置邻近不能直接证明树搜索 |
| **R03 Callaway, Rangel & Griffiths, 2021, PLoS Comp Biol** | Fig.3基本心理测量；Fig.4次数分布；Fig.5–6分别看信息采样与价值关系；Fig.7看注视—选择耦合 | 分布、条件行为和生成预测应同时出现，不能只比较均值 | 我们没有可靠的逐眼时长，不能照搬持续时间指标；未注视不等于没有信息 |
| **R04 Jang, Sharma & Drugowitsch, 2021, eLife** | Fig.1–2定义采样/切换/选择策略；Fig.3对照生成行为；Fig.4检查由理论导出的额外预测 | 显式区分“给定真实眼动预测选择”和“模型自己生成眼动”；清晰度影响信息可靠性 | 其最优性来自明确目标和动态规划，不是网络拟合后自动获得 |
| **R05 Krajbich & Rangel, 2011, PNAS** | Fig.1任务与三选项累积；Fig.2价值差、选择和注视次数；Fig.3分析凝视与选择关联 | 路径choice预测与实际最优选择率必须分开；保留注视—选择耦合 | 其注视采样依赖经验分布，不能与我们闭环生成能力混为一谈 |
| **R06 Towal, Mormann & Koch, 2013, PNAS** | 把视觉搜索与价值选择放入相互连接的累积过程，同时考虑显著性和价值 | 必须检验奖励作用是否超出位置、距离及视觉偏好 | 我们没有同样的图像显著性测量，不能把位置控制称为已经控制所有视觉显著性 |
| **R07 Horan, Daddaoua & Gottlieb, 2019, Nat Neurosci** | 在猴子的信息采样任务中区分决策信息增益与奖励因素，并联系采样后表现 | 先用任务可观察变量分解行为，再讨论模型的不确定性；信息与价值不应混成一个解释 | 本研究未正交操控所有信息价值与奖励因素，也没有对应神经记录 |
| **R08 Stewart, Ludwig & Schütz, 2022, Sci Rep** | 把跨注视的信息精度、被选物体和行为表现联系起来；Fig.4考察信息摄取空间范围 | 图示中必须保留周边信息；“访问记录”只作为信息暴露代理 | 他们有知觉报告和时长测量，我们不能借其结果直接证明本实验的内部置信度 |
| **R09 Churchland, Kiani & Shadlen, 2008, Nat Neurosci** | 两/四选项任务结合心理测量、时间和实际神经记录研究证据累积 | 从条件行为、个体轨迹到群体轨迹的展示顺序值得借鉴 | 神经放电到共同终值的证据强度与我们的条件后验到边界完全不同 |
| **R10 Tajima et al., 2019, Nat Neurosci** | 从多选项最优策略推导边界，再检查行为与神经响应特征 | 模型机制需要从数学约束和可检验预测解释 | 当前固定边界race不是该论文的归一化/紧迫性最优电路 |
| **R11 Drugowitsch et al., 2012, J Neurosci** | 从继续采样的收益与成本研究停止规则 | 停止机制应以整个停止分布和选择质量联合约束 | 注视次数不能替代真实反应时后还保留“每秒成本”解释 |
| **R12 D’Ambrogio et al., 2026, Nat Neurosci** | Fig.1–2任务与行为；Fig.3比较模型；Fig.4查看学到的函数；Fig.5简化及跨任务验证；Fig.6神经分析 | 非线性网络应被转化为可解释的行为预测或函数关系，不能只展示权重热图 | 我们没有符号回归、跨任务验证和神经结果；不能把这些写成已完成 |

链接与完整书目见第9节。特别推荐先读R01、R02、R03、R12：分别最接近路径累积、眼动树搜索、主动采样与行为生成、混合神经网络的机制解释。

另外四篇的作用较窄：R13 Huys等用于区分深度限制与价值相关的搜索终止，但我们的正奖励任务不能直接检验其“损失诱发剪枝”；R14 Desender等说明主观置信度需要独立测量，当前不能把entropy或STOP概率当成测得的置信度；R15–16用于规划参数恢复、模型恢复和生成检验。[R13](https://doi.org/10.1371/journal.pcbi.1002410)、[R14](https://doi.org/10.1177/0956797617744771)、[R15](https://doi.org/10.7554/eLife.49547)、[R16](https://doi.org/10.1016/j.tics.2017.03.011)

### 2.3 从文献得到的文章顺序

最适合本项目的顺序是：**任务约束 → 无需模型的行为规律 → 明确的计算假设 → 预测与生成两类检验 → 受数据限制的机制解释。**

“六张图”不是期刊通用规定。R03有七张主图，R12有六张。这里选择六张，是因为当前数据正好可以组织成以下六个问题，而不是为凑版面拆图。若新分析使第3图过满，可将“终止搜索”与“路径选择”拆成两张，形成七图；不必为每个模型增加一张主图。

## 3. 当前结果能够支持怎样的故事

### 3.1 数据范围与已经核对的行为

正文优先使用**Xixi BHV四个contrast、Yaya MVB四个contrast**。Xixi5与Yaya20作为独立reference展示，和mask四条件之间留间距、不连趋势线。Yaya BHV四份属于另一个批次，可做补充复现；当前joint并未覆盖它们，不能纳入joint主图后假装同样已拟合。

以下由joint无遗忘目录下各`observable/trials.csv`的`source=real`重算。共**50,262个有效trial、325,171次处理后的节点访问**；这是all口径，包含训练trial。`choice_valid=True`指路径合法，不指选到最优。

| 被试/条件 | 有效trial | 节点访问次数 | 平均次数T | 最优路径率 | 平均regret |
|---|---:|---:|---:|---:|---:|
| Xixi reference | 2,984 | 8,317 | 2.787 | 80.33% | 0.234 |
| Xixi c=1 | 4,682 | 27,852 | 5.949 | 44.40% | 0.768 |
| Xixi c=0.25 | 4,787 | 31,469 | 6.574 | 35.22% | 1.077 |
| Xixi c=0.125 | 4,794 | 31,373 | 6.544 | 28.18% | 1.311 |
| Xixi c=0.0625 | 4,981 | 32,884 | 6.602 | 27.52% | 1.369 |
| Yaya reference | 13,171 | 40,640 | 3.086 | 71.40% | 0.365 |
| Yaya c=1 | 3,988 | 36,456 | 9.141 | 53.71% | 0.629 |
| Yaya c=0.25 | 3,758 | 39,825 | 10.597 | 43.03% | 0.945 |
| Yaya c=0.125 | 3,532 | 37,960 | 10.747 | 42.55% | 0.941 |
| Yaya c=0.0625 | 3,585 | 38,395 | 10.710 | 43.63% | 0.914 |

最优包含全部并列最优路径；regret是最佳路径真实奖励减所选路径真实奖励，单位为任务价值单位，不自动等同于毫升奖励。

**目前可以描述的现象**：mask低contrast条件比c=1有更多访问、较低最优率；Xixi的选择表现更清楚地随contrast分化，Yaya三个低contrast条件接近。还不能直接写成“每降低一级contrast都会进一步降低表现”。须检查任务奖励难度、session和reveal_radius构成后再报告效应。

Xixi mask存19个session，Yaya MVB存24个session；reference的session元数据分别为1和20。Xixi reference的“1”只是当前文件中的编码，不能据此认定它只采集了一天。reference数据来源及原始时间标记需要在Methods补齐。

### 3.2 现有行为图中值得发展成论文结果的关系

c0.0625已有共同支持匹配图提供了明确线索：当前一级节点价值从低组1–2到高组5–6时，Xixi的下钻概率约70.6%→80.1%，Yaya约93.3%→96.1%；二级节点则约63.3%→59.9%、58.0%→46.8%。**奖励对搜索的影响可能依赖节点层级，不能汇总成“价值越高越向下看”。**

已完整访问路径中的最佳真实奖励从3–7组到11–18组时，匹配STOP率在Xixi约16.9%→31.1%，Yaya约6.2%→15.5%。这支持检验“找到可接受的路径后较易停止”，但不能仅凭关联证明satisficing或排除相对价值比较。

上述数字来自与无遗忘模拟共同匹配的已有`curves.csv`，仅用于确定分析重点。**正文的纯行为曲线需要重新按真实数据单独建立支持集**；不能让换模型导致真实曲线改变。其余contrast和正式置信区间仍需统一统计。

### 3.3 模型结果的真实边界

下表为每只猴子五条件等权TEST均值；不是合并所有事件后的准确率。W1为同批all任务、各条件三seed的注视次数Wasserstein距离等权均值，单位为访问次数。

| 联合DDM | 注视top1 | 终点STOP召回率 | 路径预测top1 | 预测分数S↓ | 次数分布W1↓ |
|---|---:|---:|---:|---:|---:|
| Xixi，无遗忘 | 59.54% | 61.03% | 58.86% | 3.87979 | 0.27422 |
| Xixi，有遗忘 | 60.10% | 59.99% | 55.52% | 3.80668 | 0.19498 |
| Yaya，无遗忘 | 52.86% | 47.66% | 58.92% | 4.41158 | 0.18858 |
| Yaya，有遗忘 | 52.89% | 61.39% | 55.63% | 3.97545 | 0.42794 |

其中S为注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial。它是当前验证/报告分数，**不是未经加权的每trial完整联合NLL**。

遗忘的收益有明确取舍，尤其Yaya终点STOP改善但choice及次数分布退步。不能只挑一个指标称为“遗忘机制已得到验证”。

Xixi五条件候选A/B/C的S分别为4.45050、3.79615、4.12969，对应无遗忘joint为3.87979。B注视提高约2.32个百分点，同时终点STOP下降约1.48、choice下降约0.66个百分点；参数1001→2631。A、C当前结果未提供额外优势，但单次初始化、训练上限及C的近似优化限制了机制层面的否定。**它们适合补充分析，不宜成为正文主线。**

## 4. 六张主图总览

| 主图 | 回答的问题 | 最重要的视觉内容 | 建议正文小标题 |
|---|---|---|---|
| **Fig.1** | 猴子面临什么信息限制，行为怎样改变？ | 四contrast下选择质量与搜索投入的配对图 | Visual information quality shapes search effort and choice performance |
| **Fig.2** | 整段探索遵循怎样的搜索过程？ | 实际转移矩阵→多步组织→转折规则→条件变化 | Sequential organization of visual exploration |
| **Fig.3** | 何时停止，搜过的信息怎样关联最终选择？ | 控制访问步数后的路径奖励—STOP关系 | Search termination and choice depend on sampled path information |
| **Fig.4** | 一个明确模型能否预测三类行为？ | 模型结构＋分项样本外预测和STOP校准 | A Bayesian diffusion-race model links sampling to commitment |
| **Fig.5** | 模型脱离真实眼动后还能生成相似行为吗？ | 全部条件的真实/模拟次数分布＋条件行为复现 | Closed-loop simulations reproduce key behavioral signatures |
| **Fig.6** | 跨contrast共享机制能解释什么，遗忘改变什么？ | 同一模型尺度上的漂移变化及记忆机制取舍 | Shared dynamics explain condition effects with limits to a forgetting account |

第2、3、5图的小标题是分析目标，最终须根据两猴及各条件的完整统计调整措辞。第6图不要改成“contrast越低累积必然越慢”的预设结论。

下面状态标记：**已有**＝已有结果可抽取重排；**待统计**＝数据或预测已保存，需按论文口径计算；**需新实验/拟合**＝当前结果没有提供，不能写成已经完成。当前设计不启动这些计算。

## 5. 每张主图的panel与绘图说明

### Fig.1｜任务、视觉操控与行为代价

**实施状态（2026-10-29）：**a–e已由[独立分析与绘图脚本](../scripts/paper/figure1/README.md)生成；[整图预览](../figures/paper/figure1/figure1_task_behavior.png)、[矢量PDF](../figures/paper/figure1/figure1_task_behavior.pdf)。统计从processed重新计算，并与十份joint分析的真实记录逐条核对一致。下表为当前五panel设计；具体统计方法和图注以脚本说明及输出的`figure1_caption.md`为准。

**主线：介绍任务→奖励敏感的选择与路径选择质量→探索投入。** 上排A/B介绍任务，中排C为两猴并排的心理测量曲线，底排D/E分别展示选择表现与访问次数，各自上下区分两猴。C/D用于说明猴子已掌握任务，不把跨条件的投入—表现关联当作探索有效性的证据。

| Panel | 图型与内容 | 横轴／纵轴／分组 | 数据、统计与状态 |
|---|---|---|---|
| A | 实际BHV树结构示意，标14节点、8条路径，展示六种图形价值 | 空间位置为真实布局；选一条三节点路径说明奖励求和 | 已生成矢量示意，沿用实际BHV几何 |
| B | 单trial流程图：中心→自由探索→自主结束→逐层路径确认 | 流程不按固定秒数画；注明探索时长自定，列出五种呈现条件 | 已生成；示意屏幕不是亮度校准结果 |
| C | 左右子树选择心理测量曲线 | x为左侧最佳路径奖励减右侧最佳路径奖励；y为选择左侧概率；每猴五条条件曲线 | 真实分箱比例与95%区间，另叠加自由截距logistic描述；无差值0的trial，0处仅为拟合插值 |
| D | 累计Top1/Top2选择率，session点作浅色背景 | x为No mask及四contrast，统一连线；y为最优/前两名奖励路径的选择比例 | 并列奖励全部计入相应cutoff；95%bootstrap区间，单session用trial bootstrap |
| E | 与D同样排列的平均访问次数图 | y为dedup节点访问次数T，展示每session均值与总体CI | 不标RT/s；缺测session不得补0；已生成 |

原F的session平均访问次数与最优率散点已删除：它混合了呈现条件、任务难度与session差异，且与D/E信息重复。无需新增panel来补位；本图支持任务掌握程度，不展示训练期学习过程。

图注定义：本文的fixation count是去掉中心/无ROI并合并连续同节点后的**节点访问事件数**，不是原始扫视次数或真实反应时。可在首次出现时写“node visits (deduplicated fixations)”。

本图可以讲“低清晰度条件增加搜索负担，仍伴随选择质量损失”；要使用因果措辞，先确认contrast分配、日期及任务难度平衡。Yaya低contrast平台必须显示。参考任务不能充当c>1的延伸。

文献依据：任务/序列展示借鉴[R02](https://escholarship.org/uc/item/8sm0k8z2) Fig.1；基本行为图逻辑借鉴[R05](https://doi.org/10.1073/pnas.1101328108) Fig.2和[R12](https://doi.org/10.1038/s41593-026-02342-9) Fig.2。

### Fig.2｜完整探索序列中的搜索组织规律

**2026-11-02更新为四个panel并重画。** 新主图为 `figures/paper/figure2/figure2_exploration_process.png`；可运行脚本与精确定义见 `scripts/paper/figure2/README.md`。按单步转移→多步组织→转折规则→跨条件概貌组织a–d，原有详细奖励与深度图已移为补充检查。以下保留设计依据与约定。

**核心问题：一段探索如何开始，怎样查看一个分支，在什么条件下转到别处，之后如何继续或回访？** 主图a为两猴×五条件的实际转移矩阵，后续panel分别检验多步组织、解释转折关联及比较条件。STOP和最终choice留给Fig.3，不使用DDM的belief、漂移或拟合准确率定义真实行为。

#### 文献给出的组织方式

| 原始研究 | 可借鉴的内容 | 本任务的使用边界 |
|---|---|---|
| [Callaway、Yu与Mattar，2024，CogSci会议论文](https://escholarship.org/uc/item/8sm0k8z2)；同研究的[CCN短文全文](https://2024.ccneuro.org/pdf/604_Paper_authored_may14.pdf) | 从眼动顺序区分向下扩展、局部比较、跳转和回访，再检验经典搜索策略的不同预测 | 其布局和连接变化、奖励含正负值；本任务固定空间布局且奖励全正，不能直接照搬算法结论或把低奖励称为损失剪枝 |
| [Callaway等，2022，Nature Human Behaviour](https://doi.org/10.1038/s41562-022-01332-8)，[作者全文](https://cocosci.princeton.edu/papers/callawayrationaluse.pdf) | Fig.4d用“第二次是否继续第一条路径及其与首次奖励的关系”区分候选搜索过程，强调条件下的序列预测 | 本任务需保留共享节点、周边可见信息和回访；一个向下转移比例不够证明深度优先或最佳优先 |
| [Jain等，2023，Behavior Research Methods，2022在线发表](https://doi.org/10.3758/s13428-022-01789-5) | 用完整过程记录推断策略，并区分单个操作和产生操作序列的规则 | 不照搬其79类策略；先用少量可直接观测的操作检查本任务 |
| [Skirzyński、Jain与Lieder，2024，Behavior Research Methods，2023在线发表](https://doi.org/10.3758/s13428-023-02062-z) | 将多步序列概括为可读的程序规则，并报告程序解释哪些行为 | 借鉴“序列→规则→验证”，不引入大规模自动规则搜索，也不强制所有trial服从同一条固定顺序 |
| [Zhang等，2022，PLOS Computational Biology](https://doi.org/10.1371/journal.pcbi.1010654) | 回访是完整搜索序列的一部分；用包含扫视距离约束的对照检验其发生率和间隔 | 回访不直接等同于遗忘；dedup序列不能分析同一节点内的连续停留时间 |

#### 待检验的过程描述

工作假设是**“以分支为单位的序贯查看，穿插局部比较、跨分支转移与回访”**：

```text
进入一个位置/分支
      ↓
查看分支内的节点
      ↓
根据当前位置、已访问记录和已访问节点奖励
      ├─ 继续向下查看
      ├─ 比较邻近候选
      ├─ 转入另一个分支 ──→ 再次查看
      └─ 回到已访问节点 ──→ 再次查看/比较
```

这是一套**候选描述**，不是已证实的心理算法。“比较”“查看”是对眼动操作的简称，不表示已经直接测量到内部比较。允许直接从中层/末端进入、跳层和跳过回访；不把每个trial硬切成固定的“探索→比较→确认”三个阶段。

2026-10-29只读初查：按现有合法trial和Yaya r=2.4口径，八个masked条件中，非零注视trial第一眼落在节点1/2的比例约94.8%–96.1%；Yaya No mask为22.8%。分母是T≥1的trial，不包含零注视。现有`data/paper/figure2/reward_effects.csv`还显示，Xixi c1高减低节点奖励对应的下钻差在深度1约+13.6百分点，在深度2约−15.3百分点。因此不能预设所有条件都从根节点开始，也不能先写成“奖励越高越向下搜索”。这些是设计依据，不代替新的序列级验证。

#### 当前四个panel

| Panel | 作用 | 图形与指标 |
|---|---|---|
| **a：单步转移** | 直接展示实际探索从哪里到哪里 | 2行×5列，行为Xixi/Yaya，列为No mask和四个contrast。14×14矩阵纵轴当前节点、横轴下一节点。全部合法trial相邻访问计数后逐行归一化，无平滑，统一0–1色标。无出发事件行显示灰色，保留逐格计数、行分母和贡献trial数 |
| **b：多步组织** | 检验超出单步转移偏好的连续结构 | 原panel c；三个预先指定片段的真实发生率减TRAIN-only一阶对照。仅用留出T≥3的trial。对照仍固定真实首节点与长度，每trial128次，不改成a的全trial表 |
| **c：转折规则** | 查看搜索在哪些已访问条件下转向 | 原panel d；共同支持匹配后的coverage—转移方向和分层奖励关联。不同层级允许不同关联方向 |
| **d：跨条件概貌** | 汇总两猴五条件的过程差异 | 原panel e；入口、连续片段、回访率，另列二阶历史的留出NLL改善。分母与不确定性保留在源表 |

原a的树上示例与原b的循环示意从正式图中删除。完整序列条带保留为补充检查；TRAIN-only矩阵与主图全trial实际矩阵分开存放。主图在上方放置a的2×5矩阵，下方依次b–d。

#### 编码、验证与统计的明确约定

1. **分支必须无歧义。** 两个根节点分别编码为R左={1}、R右={2}；四个二级分支为B3={3,7,8}、B4={4,9,10}、B5={5,11,12}、B6={6,13,14}。先保留原节点，再加区域、层级和new/revisit标签；区域不覆盖或替换原节点。根节点不强行归入某一条叶端路径。连续分支块是区域相同的最大连续片段；返回根节点会结束这个观测片段，但不能据此宣称心理上放弃了该分支。
2. **规则只读取当时可用历史。** 输入可含当前/先前节点、已访问集合、访问次数、曾访问祖先的客观奖励及contrast。不得用最终选择、最终T、下一次访问或未来奖励定义当时的规则。已访问奖励是外部刺激值，不是感知值；未访问也不等于没有周边信息。缺少祖先访问时单独标记，不用真实未看奖励补成完整路径价值。
3. **顺序对照保留已有位置规律。** 在TRAIN估计每猴每条件的节点一阶转移表；dedup下当前节点不能作为下一目标，中心0也不能进入序列。从真实首节点出发，以每个真实trial的同一T产生对照序列，用于检验多步组织是否超出单步转移可解释的范围。这是条件于已知长度的统计对照，不是自由模拟或预测STOP。按相同规则计算真实和对照片段；重叠片段只能报告发生率，不能直接堆成总和100%的策略比例。
4. **区分发现与检验。** 在现有TRAIN中确定片段和简洁转折规则，VALIDATION仅确定规则复杂度，冻结后在既有留出trial上检验。若拟合小型可解释分类器估计规则，应明确它是行为描述工具，不能称为纯无模型统计；不修改六类主模型。留出数据以前已被查看，只能称内部验证，不能声称新的确认性检验。没有优于一阶对照时，只报告可观察的序列规律，不声称发现了额外的规划/记忆机制。
5. **总体、风险集和边界。** 所有合法trial纳入描述，按猴子/五条件分别展示；规则概率只用存在下一次访问的t<T事件，终末片段不当作转向，零注视不伪造入口。原始块长度图包含终末块并标出其在trial结束处截断，不能解释为自主离开分支的等待时间。采用session聚类95%bootstrap，单存储session用trial bootstrap；同一trial的重复转移不视为独立样本。固定布局中距离与拓扑混杂、图形与奖励混杂仍需明示，不能由规则关联推出因果。

#### 旧图处理与执行顺序

旧奖励下钻/换侧曲线可以支持新c，但不能继续独立铺成三个panel；旧e只是c/d效应重述，从主图移除。旧深度占比、单步转移柱图和所有层级奖励曲线保留为补充检查。原TRAIN转移表作为b的序列对照使用，不再仅在主图重复画“Observed/Train transition”两组几乎同义的单步比例。

先重建完整序列和分支块，检查候选循环及其反例；再冻结规则和片段，做序列对照与留出验证；最后用同一套行为词汇绘制a–d。核心交付是**一段能逐步解释实际探索序列、且明确说明适用范围的过程描述**。已完成十份数据的序列编码、128条/trial的一阶对照、共同支持标准化、二阶序列表的留出检验及a–d组图。没有训练新的认知模型；二阶表仅作为更长历史的统计对照，VALIDATION选择收缩强度，TEST评分。主图b使用预先指定的片段而非数据挖掘选择片段，d保留五条件和No mask。详细区间、分母和来源hash见 `data/paper/figure2/process/`。原始数据和六类主模型结果未改。

实现后的主要结果：Xixi masked叶间连续访问超出一阶对照5.8–11.9百分点，根→中→叶则多数可由一阶偏好解释；Yaya低contrast三条件有更多连接下钻与叶间连续访问。两猴masked条件的短程分支A→B→A少于对照。coverage匹配保留Xixi25.4%、Yaya44.3%事件，故不外推到全部状态。二阶历史在十条件均改善留出NLL，支持多步依赖，但并不确立某一种认知算法。

### Fig.3｜搜索何时终止，以及访问历史如何关联选择

**核心图：B——控制已看次数后，已完整访问的路径奖励是否仍与停止关联？** 上排A–C为停止，下排D–E为选择。所有主panel先画真实行为，不使用拟合belief定义横轴。

| Panel | 图型与内容 | 横轴／纵轴／分组 | 数据、统计与状态 |
|---|---|---|---|
| A | 经验停止hazard折线，下方风险集人数 | x为已完成访问次数t；y为P(T=t\|T≥t)；颜色contrast、猴子分面 | 分母含在t停止者与继续者；保留t=0，尾部低支持不外推；待从trials重算 |
| B | 完整路径奖励—STOP率 | x为已完整访问路径中的最高真实奖励3–7/8–10/11–18；y为匹配停止率 | 仅至少完整访问一条路径；控制精确t、完整路径数、当前node。t<30用于与现有模拟可比。已有算法、待固定真实支持 |
| C | 难度—探索投入 | x为最佳与第二高路径真实总奖励差ΔR=0/1/2/3+；y为平均T，附n | 全trial；0为并列最优独立显示；条件/猴子分面，检查整体奖励水平和最优路径数量。待统计 |
| D | 难度—选择质量 | x同C；y为实际选择任一最优路径的比例 | 随机选择基线为该bin内最优路径数量/8的平均，不能统一画12.5%；已有choice曲线，待修正基线与排版 |
| E | 注视分配—最终侧别选择 | x=N_left−N_right；y=P(choose left)，左右最佳真实路径奖励差做标准化 | 用整数bin−8…8并合并两端，支持不足留空；全程实线，去掉最后两次访问作敏感性对照（另列n）。已有全程数据，敏感性待统计 |

完整访问定义为三个节点都至少被访问一次，不要求相邻或按路径顺序；共享节点可使多条路径同时变“完整”。完整不等于已经准确识别，未完整也不等于完全未知，因为有周边信息。

本图检验“终止与已获得的路径相关信息有联系”，但B不能单独区分绝对满意度、相对价值比较和未测得的疲劳；E不能证明眼动对选择的因果作用。也不要用最终选择/最终T回填较早时刻的解释变量。

文献依据：[R01](https://doi.org/10.1073/pnas.1505483112) Fig.3–4的路径难度逻辑；[R04](https://doi.org/10.7554/eLife.63436) Fig.3的生成行为与凝视选择关系。停止相关理论见[R11](https://doi.org/10.1523/JNEUROSCI.4010-11.2012)，但本图不估计每秒采样成本。

### Fig.4｜模型结构与给定真实历史的行为预测

**核心图：C和F——模型是否同时解释三个决策，而非只靠continue多数类取得高准确率？** 主文解释F8-8，遗忘作为机制对照；非DDM模型保留为预测基准。A/B/C网络实验放补充图。

| Panel | 图型与内容 | 横轴／纵轴／分组 | 数据、统计与状态 |
|---|---|---|---|
| A | 模型流程与八路径竞争示意 | 真实呈现→观测核→14×6 belief；一支43→14生成注视，另一支28→8→8→8产生s，再计算v并扩散到共同B | 清楚标出STOP与choice由首次越界共同产生；非DDM另画小框说明独立STOP/choice。已有公式，待绘制 |
| B | 跨contrast参数共享矩阵 | 行为参数组，列为reference及四contrast；同色表示共享，五个gamma分别着色 | 每猴单独拟合；1001/1002是整套五条件参数量。不能把单条件1339与五条件1001当作同一拟合任务；待绘制 |
| C | TEST预测分数与组成的点区间图 | x为五条件，y为S；无遗忘/遗忘配对。旁边小图分解注视、停止、选择NLL差 | 使用同一批trial，bootstrap配对。非DDM独立拟合结果另分栏标注“per-condition”，作为性能参考；已有预测、待统一统计 |
| D | 注视top1随目标序号变化 | x为要预测的第1–10次访问；y为准确率；猴子分面，mask四条件等权汇总，reference另列 | 同时显示TRAIN的上一节点条件转移基线；这个基线需只用TRAIN估计。既有模型准确率已有，基线与共同权重待统计 |
| E | 路径预测准确率 | x为五条件，y为模型预测与猴子实际路径一致的比例；显示TRAIN路径频率基线 | 与Fig.1D“猴子是否最优”不同；top2和8×8混淆矩阵放补充。已有预测，待统一统计 |
| F | STOP的两项识别率＋概率校准 | 主图分别画终点召回率和continue特异度；小图x为预测hazard、y为实际停止比例，并画y=x | 判别阈值固定0.5，不在TEST优化。校准按预测概率等频分箱，n不足合并，另报Brier/NLL；已有预测、待统计 |

**解释模型时只保留必要数学：**

\[
x_t^{43}=[\mu_{t,1:14},H_{t,1:14},\operatorname{onehot}_{15}(s_t^{\rm gaze})],
\qquad P(a_{t+1}\mid b_t)=\operatorname{softmax}(W_fx_t^{43}+b_f),
\]

\[
s_t=g_\theta([\mu_t,H_t]),\quad
v_t=s_t-\rho s_{t-1},\quad s_{-1}=0,
\]

\[
dE_p(t+u)=v_{t,p}\,du+dW_p(t+u),\quad 0\leq u\leq1,
\qquad B=\operatorname{softplus}(\beta).
\]

任一路径首次到B即停止并选择该路径；整个区间未越界才产生下一次注视并更新belief。八个扩散噪声在模型中独立，漂移由共享belief共同决定。**一个区间是模型的一个决策机会，不是真实一秒。** 首个区间使用中心观察后的belief。

这里s是网络输出的路径分数，不是路径奖励或选择概率；8维隐藏层也没有被约束为“8条路径的均值”。DDM选择概率来自首次越界概率积分，**不是对s做softmax**。无遗忘模型的belief采用当前代码的平均观测更新近似；不能将其描述为显式采样感知，也不能说它精确边际化了所有可能感知历史。

F8-8无遗忘作为主文讲解对象，依据是结构简洁、两猴五条件完整且能统一比较；**这不表示它已经在所有指标上优于非DDM或遗忘模型。** 尤其choice预测需要如实展示差距。

若要正式宣称“DDM机制比独立STOP/choice好”，须比较相同共享方式：现有每条件独立非DDM可与每条件独立DDM比较；joint DDM与独立非DDM的差别还包含参数共享。新的joint非DDM对照属于**需新拟合**，不能用当前结果代替。

文献依据：[R01](https://doi.org/10.1073/pnas.1505483112)、[R05](https://doi.org/10.1073/pnas.1101328108)支持路径/选项竞争的明确建模；[R12](https://doi.org/10.1038/s41593-026-02342-9) Fig.3和[R15](https://doi.org/10.7554/eLife.49547)支持分离模型比较、机制解释与验证。

### Fig.5｜闭环生成能否复现真实行为结构

**核心图：A——不提供真实眼动或真实停止次数，模型能否恢复整个访问次数分布？** 上半张图留给分布，下半张图检验搜索、停止和选择关联。真实任务奖励配置相同，模型自己产生全部行为。

| Panel | 图型与内容 | 横轴／纵轴／分组 | 数据、统计与状态 |
|---|---|---|---|
| A | 2行×4列次数PMF：行是猴子，列是四contrast | x为整数T，y为P(T=k)；真实点/细柱，模拟无遗忘实线、遗忘虚线；reference移到补充 | 每条分布以其全部配对trial为分母；统一x轴并保留尾部；三seed先按任务汇总。已有all图，TEST任务子集与统一CI待统计 |
| B | 分布分位数的真实—模拟QQ图 | x为真实T的10/25/50/75/90%分位数，y为模拟对应分位数；画y=x；猴子分面 | 小表列W1、均值差、P(T≥12)差及截断比例；尾部阈值在比较前固定。已有模拟，待计算 |
| C | 关键条件行为效应的配对点图 | 四列依次是一级高低奖励下钻差、二级下钻差、完整路径高低奖励STOP差、注视分配对选择的关联；每条件一组真实/模拟点 | 前三列用百分点，第四列使用相同预设模型的标准化关联；不能跨单位共用y轴。复用Fig.2/3定义和固定支持集；待统一统计 |
| D | 生成的选择质量对照 | x为真实最优率，y为闭环模拟最优率；五条件点、猴子分面、y=x | 这不是Fig.4E的预测准确率。模型可以预测多数选择而生成过度最优/过度随机的选择，需单独检查；已有数据，待统计 |

**首选论文口径：只从已有全任务模拟中筛出对应TEST任务，并与真实TEST trial配对。** 不重拟合、不重新选epoch，也不需要重新生成模拟。现有all结果继续保留，作为补充的全任务描述；论文新统计另存，不能给现有all图换一个“held-out”标签。

三seed提供每个任务的三次生成重复，不是三个独立生物样本。图A真实分布不按最高柱归一化；模拟不先强制匹配真实T，也不只保留生成正确choice的trial。截断不能当作自主STOP，若非零，单独报告并在分布尾部标记。

图C的真实曲线必须对所有模型固定。现有`matched_curve()`按真实和某一模拟的共同格子重新计算权重，因此不同模型的“真实曲线”可能略不同。论文需要预先确定真实参考权重与统一支持集，报告被排除比例，并保留未匹配曲线作敏感性检查；不能把支持集变化当成模型改善。

只有当Fig.5也成立，才能说模型解释了完整的行为生成过程；Fig.4单步预测高并不足够。结果若只匹配次数分布但不能匹配奖励驱动搜索，应直接指出这种机制缺口。

文献依据：[R03](https://doi.org/10.1371/journal.pcbi.1008863) Fig.4–7、[R04](https://doi.org/10.7554/eLife.63436) Fig.3提供多种生成行为同时检验的范式；[R16](https://doi.org/10.1016/j.tics.2017.03.011)解释为什么相对拟合优胜不能替代生成检验。

### Fig.6｜跨contrast的共同计算解释及遗忘机制的限度

**核心图：B——在同一套参数尺度下，条件差异与怎样的路径漂移变化相联系？** 图A解释感知参数，B定量比较，C仅作轨迹说明，D–E检验遗忘是否带来可解释且稳定的增益。

| Panel | 图型与内容 | 横轴／纵轴／分组 | 数据、统计与状态 |
|---|---|---|---|
| A | 条件观测核q(d)与gamma点图 | x为实际几何距离d、y为q；四contrast用离散颜色，reference灰色；两猴分面 | 主图画无遗忘，遗忘版本放小分面/补充；参数点不凭空添加CI。已有图及参数 |
| B | 逐trial平均漂移的条件比较 | x为四contrast；y为时间平均v；所选与其余七条平均分面；真实历史后验与自由模拟分别点/线 | 无遗忘与遗忘分行、两猴分列；reference独立放置。使用完整末段时长和任务配对，CI口径见第6节；已有数据，待论文重排 |
| C | 少量代表性的所选/其余证据轨迹 | x为决策区间时间，y为E/B；所选实线，其余平均虚线；画B/B=1 | 每猴选一个预定contrast和接近中位T的例子，真实历史条件后验/模拟分开；不选“最漂亮”轨迹。已有缓存 |
| D | 遗忘假设及其可观察预测 | 左为r含义和无新信息时r^k曲线；右为回访间隔与后续搜索/选择关系的真实—模拟对照 | r是belief保持率，不是扩散E泄漏。关联需控制深度、次数和节点奖励；右图为待统计，若支持不足移补充，不强行保留 |
| E | 加入遗忘的收益与代价 | x为五条件，y分别为ΔS、终点召回差、choice差、W1差；基线为无遗忘，0线 | 猴子分面，效应CI配对；四指标独立轴。已有结果，待统一区间。允许结论是“有所改善但不一致” |

图B使用：

\[
\tau_i=T_i+u_i,\qquad
\bar v_{i,p}(\tau_i)=
\frac{\sum_{t=0}^{T_i-1}v_{i,t,p}+u_i v_{i,T_i,p}}{T_i+u_i},
\quad 0<u_i\leq1.
\]

真实侧的\(u_i\)未知，使用给定真实T、choice和访问历史的首次越界时间后验，**先对每个候选停止时间计算这个比值，再积分**；不是把平均停止时间代入后计算一次。模拟使用实际采样的停止时间。所选路径按各自真实/模拟选择定义，其余七条先在trial内取均值。

由于所有contrast共享DDM网络和边界，组内可以直接比较同尺度漂移；不同猴子/不同模型的B不同，不应把其绝对漂移数值当成可直接比较的生物量。附录可给v/B作尺度敏感性分析。更低contrast不保证更低平均v：路径选择、T、风险集和网络响应都会参与决定它。

图C只能展示“该模型如何解释这些行为”。真实侧已经条件于最终T和choice，终点接近/到达B是条件设定；自由模拟到B是生成规则。**二者都不能独立证明猴子神经系统积累到了这个边界。** 当前summary/4.1是停止后保持终值的群体曲线，适合补充说明；其平均斜率不是v，不能取代图B。

遗忘目前只是可竞争的解释：Yaya有更好的终点STOP与更差的choice/次数分布，不能称为全面改进。若参数恢复不能区分r、观测可靠性与rho，就把D/E降为模型敏感性分析，不把“猴子存在特定半衰期”写成文章结论。相关恢复实验属于**需新拟合**。

文献依据：[R09](https://doi.org/10.1038/nn.2123)的累积可视化只借鉴展示层级，不借用神经证据结论；[R10](https://doi.org/10.1038/s41593-019-0453-9)帮助界定多选项模型的假设；[R12](https://doi.org/10.1038/s41593-026-02342-9) Fig.4–5提示应解释学到的函数及其可检验后果。

## 6. 所有图共用的统计与模型口径

### 6.1 行为量：先固定定义再作图

| 指标 | 精确定义 | 易混淆点 |
|---|---|---|
| 路径价值 | \(R_{i,p}=\sum_{j\in p}V_{i,j}\)，三节点之和3…18 | 这是任务真值，不是猴子当时的belief均值 |
| 最优路径率 | \(N^{-1}\sum_i\mathbf1[y_i\in\arg\max_pR_{i,p}]\) | 并列最优均算对；与模型choice top1分开 |
| regret | \(\max_pR_{i,p}-R_{i,y_i}\) | 越低越好；不擅自换算为液体奖励 |
| 次数PMF | \(\widehat P(T=k)=\#\{i:T_i=k\}/N\) | 分母是全部trial，不是该时刻仍继续者 |
| 经验hazard | \(\widehat h(t)=\#\{i:T_i=t\}/\#\{i:T_i\ge t\}\) | 与PMF不同；风险集随t变化 |
| 完整路径 | 路径三个节点在截至当前的访问集合中均出现 | 不要求连续三眼，也不排除周边视觉信息 |
| 下钻 | 下一目标是当前节点在树上的任意严格后代 | 与直接child分开；Fig.2C使用这个定义 |
| 换侧 | 下一目标属于另一侧一级子树 | 不要求落到对称位置 |
| W1 | 离散非负次数上\(\sum_{k\ge0}\lvert F_{\rm real}(k)-F_{\rm sim}(k)\rvert\) | 单位为访问次数；不是概率或百分比 |

**需要在论文分析前核对的一项测量一致性：**真实dedup序列合并连续同节点，模型模拟每一步却可以再次选同一节点。必须统计模拟连续同节点的频率，并统一“潜在更新步→可观测访问事件”的映射。不能只把模拟重复删掉、再挑更好的分布作为主结果。若这一差别实质影响结论，应事先规定共同处理规则，必要时重拟合；若影响很小，报告敏感性结果即可。当前文档没有执行这项检查。

### 6.2 预测loss、概率与复杂度

定义\(f_{i,t}\)为给定真实历史且继续时的下一访问分布，\(h_{i,t}\)为给定存活到当前区间的停止概率，\(c_{i,t}\)为在该区间停止条件下的路径分布。完整trial负对数似然为：

\[
\ell_i=
-\sum_{t=0}^{T_i-1}\log f_{i,t}(a_{i,t+1})
-\sum_{t=0}^{T_i-1}\log(1-h_{i,t})
-\log h_{i,T_i}
-\log c_{i,T_i}(y_i).
\]

DDM的\(h,c\)由同一个first-passage过程得到；非DDM由独立读出得到。零访问trial中两个求和为空，但仍有停止和choice项。

训练目标包含注视归一化和gamma正则：

\[
\mathcal L=
\frac{\sum_i\ell_i^{\rm fixation}}{M\bar T_{\rm TRAIN}}
+\frac{\sum_i\ell_i^{\rm stopping}}M
+\frac{\sum_i\ell_i^{\rm choice}}M
+0.01\,\overline\gamma.
\]

joint每步等权使用各条件的batch，\(\overline\gamma\)为五条件均值。论文可以报告现有S便于追溯，同时另算\(N^{-1}\sum_i\ell_i\)和各分项；**不把正则项加进预测似然，不把S冒充未经加权的联合NLL**。

终点STOP top1实际是终点召回率：\(P(\widehat h_{i,T_i}\ge0.5)\)。还应报告continue特异度、校准和完整停止时刻NLL。总STOP准确率的“总预测continue”基线为：

\[
\frac{\sum_i T_i}{\sum_i(T_i+1)}.
\]

参数量必须按**相同任务集合**列出：非DDM每条件1339，五套为6695；独立F8-8每条件997/998，五套为4985/4990；joint五条件1001/1002。ABC的Xixi joint参数为2233/2631/1001。不要单用参数越少或某一准确率越高来决定机制解释。

AIC/BIC可以放补充表，明确现有checkpoint由正则化训练和验证早停选择，未必是该数据联合似然的MLE。因此现有AIC/BIC只能作**描述性复杂度参照**；不是严格Bayes factor，也不能替代匹配设计的样本外预测。列明使用的原始log-likelihood、k、N及N的单位，不能把加权S代入AIC/BIC。

### 6.3 误差范围与统计单位

1. **每只猴子分别展示和估计效应。** 两只猴子不能因有5万trial就变成5万个独立被试；跨被试泛化的限制要写明。
2. 主行为图以trial/event加权量为中心估计，按session聚类bootstrap 2,000次、固定seed1234生成95%CI；四contrast共用session时配对重采样。不把不等量session均值简单平均后还称trial总体均值。
3. 真实/模拟配对时先抽session、保留对应任务，再保留每任务的模拟重复；三seed不是独立任务。主预测指标同样按任务配对并保留session层级。Xixi reference尚无真实session标签，暂用trial bootstrap并单独标出限制。
4. 现有部分漂移图是任务bootstrap/SEM，不能直接改图注说成session CI。论文统一口径需要从已有逐trial表重算，旧图保持原注释。
5. 显示个体差异时用10–90%分位带或小提琴；显示均值精度时用95%CI。前者不是CI，后者也不是潜在Brownian轨迹的完整噪声。
6. 参数q、gamma、B、rho、r的误差需要参数恢复/重复拟合或明确的后验估计；不能用行为trial bootstrap直接给固定参数加误差条。

不建议主图到处放星号。优先报告效应量、区间和支持量；如补充显著性检验，预先限定同一图的检验族并校正多重比较。数据支持不足的条件不连线、不补0。

### 6.4 划分、信息使用与可重复性

- 保持现有合法trial随机70/15/15、seed1234、Yaya mask的r=2.4筛选；图注明正式使用哪一套数据。这里r=2.4是`reveal_radius`，不是记忆保持率r，论文建议后者写\(r_{\rm mem}\)避免混淆。
- 训练和验证不使用TEST选择epoch。**但历史开发已反复查看TEST并据此调整结构**，所以当前TEST可称“保留集预测”，不宜称完全未触碰的最终确认集。更强的机制结论需要预留新session或重新设计嵌套/按session的外层评价；这属于后续工作，不改标签掩盖。
- 真实历史回放使用实际访问位置；闭环模拟只给奖励配置和条件，不给真实访问序列、T或choice。真实后验证据图则显式用了T和choice，必须单独标注。
- 低contrast下节点被注视时变清晰是实验呈现规则；reveal_radius是触发清晰的眼位半径，不能直接当作节点ROI半径或gamma。需要报告其分布、与session/contrast的关系及Yaya筛选依据。
- 每个图保留原始trial_uid、condition、session、source、模拟seed、n、统计定义与版本hash，保证正文数字能回到输入记录。

## 7. 现有图、代码与论文图的对应关系

下表路径相对于项目根目录。`<group>`为`xixi_bhv`或`yaya_mvb`；`<variant>`为`no_forgetting`或`forgetting`；`<dataset>`保持原文件名。表中模板是查找规则，不是需要新建的目录。

| 论文用途 | 首选输入或已有图 | 需要怎样整理 |
|---|---|---|
| Fig.1任务与几何 | [任务示意](../figures/task.png)、[任务文档](task.md)、[几何实现](../src/uncertainty/task/geometry.py) | 使用实际BHV布局；核对原始呈现和流程时点 |
| Fig.1–3纯行为 | `exploration/bayesian_dynamic_decision_race_joint/<group>/no_forgetting/data/<dataset>/observable/trials.csv`与`states.csv`，只取`source=real` | 真实记录只取一次；不要将两模型目录中的同一真实数据重复计数 |
| 行为算法与分箱 | [observable.py](../scripts/descriptive/bayesian_dynamic_decision/mechanism/observable.py) | 从逐trial/逐state表重新建立真实固定支持；不是直接拼接旧`curves.csv` |
| Fig.4预测 | `exploration/bayesian_dynamic_decision_race_joint/<group>/comparison/test_metrics.csv`与各条件`test_prediction.joblib` | 划分/参数hash核对；同批trial计算配对差和校准 |
| 非DDM基准 | `data/bayesian_dynamic_decision/summary/summary.csv`及各dataset checkpoint/预测 | 明确每条件独立拟合；只取与joint对应的十份数据 |
| Fig.5次数分布 | [joint次数图](../exploration/bayesian_dynamic_decision_race_joint/figs/summary/3.1_fixation_count_distributions.png)；各条件`simulation/`及observable表 | 已有图是all口径；新论文统计先按保存的TEST任务ID取子集 |
| Fig.5条件行为 | joint各contrast目录的`3.3_stopping.png`、`3.4_reward_guided_search.png`、`3.5_choice.png` | 提取预先指定的效应；统一真实支持与权重；不要合并成几十个小panel |
| Fig.6观测函数 | [joint观测函数](../exploration/bayesian_dynamic_decision_race_joint/figs/summary/2.1_observation_function.png)及`<group>/comparison/parameters.json` | 清晰区分四contrast/reference；参数不加伪造误差条 |
| Fig.6漂移 | `<group>/comparison/drift_speed.csv`、`batch/drift_distribution_*.csv`；[漂移分布图](../exploration/bayesian_dynamic_decision_race_joint/figs/summary/4.3_drift_distribution.png) | 复用逐trial比值，统一CI；与停止后保持终值的曲线分开 |
| Fig.6轨迹 | [群体证据图](../exploration/bayesian_dynamic_decision_race_joint/figs/summary/4.1_contrast_evidence.png)及各条件bridge/逐trial缓存 | 主图只选少量示例，其余补充；注明回顾性条件后验 |
| ABC稳健性 | `exploration/bayesian_dynamic_decision_race_candidates/comparison/xixi_bhv/`及各候选figs | 不并入joint主目录；A/B完整图、C只有基础图，不能假定C已有完整感知后验分析 |
| 数学与复现 | [diffusion_race.md](diffusion_race.md)、[race_candidates.md](race_candidates.md)、[F8-8代码](../src/uncertainty/bayesian_dynamic_decision/adaptive_race.py) | Methods逐项对照实际实现，不沿用已删除的DDM/时间STOP版本 |

推荐将论文成图**另存**为`figures/paper/fig01_task_behavior.{pdf,png}`至`fig06_contrast_mechanism.{pdf,png}`，配套统计另存`data/paper/`；这是后续建议，本次没有创建这些结果目录。主图不搬走、不覆盖现有模型结果。

统一视觉规则：

- Xixi始终左/Yaya右，或Xixi上/Yaya下；同一张图不切换逻辑。reference不与c=1合并。
- contrast用四种可辨别、色盲友好的离散颜色；reference用灰。**不再仅靠透明度区分contrast。**
- 真实用点/细柱，模拟用线；无遗忘/遗忘用实线/虚线。每张图至多让颜色承担一种含义。
- 相同指标共用轴限；概率0–1/0–100%，次数按整数；只用一次统一图例。panel依次A、B、C，标题写功能，条件写分面标题。
- 主图输出矢量PDF与至少300dpi PNG；文本缩到论文版心后仍可读。每panel配一份数值表和明确定义，不以图片像素作为数据源。

## 8. 补充图与实际作图顺序

### 8.1 补充材料保留什么

| 补充组 | 内容 | 作用 |
|---|---|---|
| S1 数据与提取 | 每session试次数、contrast/radius分布、眼动ROI实例、筛选流程、dedup与模拟重复处理审计 | 证明行为量来自一致测量过程 |
| S2 行为细节 | reference完整曲线、所有深度/contrast支持量、距离控制、早期注视分析、Yaya BHV独立批次复现 | 支撑主图而不让主文过满 |
| S3 预测诊断 | 全部混淆矩阵、top2、按长度终点STOP、校准、早期准确率下降与转移基线、训练曲线 | 公开模型薄弱位置及收敛状况 |
| S4 模型比较 | 独立与joint分开列；A/B/C结构、参数、分项NLL、描述性AIC/BIC、数值网格检查 | 避免只展示最佳架构；区分机制与优化近似 |
| S5 生成稳健性 | all与TEST子集、reference分布、三seed差异、截断和尾部、支持集敏感性 | 说明分布匹配不依赖特定分箱/seed |
| S6 机制可辨识性 | 参数恢复、模型恢复、观测/遗忘/rho混淆、预注册的额外行为预测 | 当前未完成；决定机制结论能写多强 |

不建议主文保留所有权重热图、每个T分组的累积轨迹、每种网络的完整诊断面板。ABC用于检验当前表征/优化选择的稳健性，不能把A未改善写成“完整belief无用”，也不能把C未改善写成“随机感知不存在”：A读出对非线性统计的表达不同，C使用有限粒子和有偏straight-through梯度。

### 8.2 推荐执行顺序

**第一步：锁定论文数据和统计口径。** 核对十份输入、session来源、筛选、随机划分和参数hash；解决真实dedup与模拟访问事件的映射。固定contrast配色、真实支持集和bootstrap单位。此步不需重拟合。

**第二步：先完成Fig.1–3纯行为。** 文章的行为主张应先成立，再由模型解释；若某个预期关系不稳定，修改问题和文字，不通过选择条件或换分箱强行得到单调曲线。

**第三步：从已有预测和模拟制作Fig.4–5。** 只抽取既有TEST预测和对应模拟任务，配对比较；补充TRAIN转移/路径频率基线。原目录保持不动，单独保存论文统计。检查模型是否同时复现次数、搜索及选择，而非只拟合一个均值。

**第四步：制作Fig.6并确定论证强度。** 漂移比较可直接使用现有结果；遗忘的强机制结论需要恢复实验和新的验证。如果这些尚未做，正文把遗忘写成敏感性分析，保留“不同机制存在可辨识性限制”。

只有需要回答新的机制优劣问题时，才另行开展匹配共享结构对照、重复训练seed、参数恢复或新session验证；这些不是把现有图重新排版就能完成的。当前多个候选的最佳epoch靠近1500上限，单seed结果不能保证优化稳定性。

### 8.3 写作顺序与结论模板

Introduction建议四段：①主动采样决定我们获得什么信息；②结构化多路径任务同时要求搜索、停止、选择；③既有研究分别或联合处理了这些问题，但本任务提供猴子、视觉清晰度和共享路径结构的组合检验；④列出本文三个可检验目标：行为结构、联合生成解释、跨条件共享机制。

Results按Fig.1→6写。Discussion先总结两猴共享规律，再解释个体/条件差异和模型失配，最后讨论机制可辨识性及新的实验预测。不要按代码开发或模型尝试的时间顺序写。

**目前稳妥的结论方向：**“猴子的采样、终止和路径选择表现出与视觉质量和已访问奖励结构有关的规律；Bayesian belief更新与路径扩散竞争提供了一个能够联合预测并生成这些行为的计算解释，同时仍存在个体差异、选择预测和记忆机制辨识的限制。”

只有完成上述待统计内容后，才能把其中每一个“有关”“能够”改写为有量化效应和区间支持的最终结论。无需预先承诺DDM一定击败非DDM，也无需承诺遗忘一定有益。

## 9. 核心文献目录

以下均链接至原论文DOI、出版者或作者机构版本；R02为会议论文，R15–16为方法文章，其他为原始研究。2026年论文按本次调研日期已正式发表。

1. **R01 — Solway, A., & Botvinick, M. M. (2015).** Evidence integration in model-based tree search. *Proceedings of the National Academy of Sciences, 112*, 11708–11713. [DOI](https://doi.org/10.1073/pnas.1505483112) · [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC4577209/)。最接近当前“路径作为竞争累积单元”的前作。
2. **R02 — Callaway, F., Yu, M., & Mattar, M. G. (2024).** Revealing human planning strategies with eye tracking. *Proceedings of the 46th Annual Meeting of the Cognitive Science Society*，会议论文。[机构论文页及全文](https://escholarship.org/uc/item/8sm0k8z2)。最接近用眼动揭示树搜索过程的分析框架。
3. **R03 — Callaway, F., Rangel, A., & Griffiths, T. L. (2021).** Fixation patterns in simple choice reflect optimal information sampling. *PLOS Computational Biology, 17*, e1008863. [论文全文](https://doi.org/10.1371/journal.pcbi.1008863)。借鉴生成分布与条件行为联合验证。
4. **R04 — Jang, A. I., Sharma, R., & Drugowitsch, J. (2021).** Optimal policy for attention-modulated decisions explains human fixation behavior. *eLife, 10*, e63436. [论文全文](https://elifesciences.org/articles/63436)。借鉴注意分配、信息精度和终止策略之间的联系。
5. **R05 — Krajbich, I., & Rangel, A. (2011).** Multialternative drift-diffusion model predicts the relationship between visual fixations and choice in value-based decisions. *Proceedings of the National Academy of Sciences, 108*, 13852–13857. [DOI](https://doi.org/10.1073/pnas.1101328108) · [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC3158210/)。多选项价值决策与眼动关系的经典实证模型。
6. **R06 — Towal, R. B., Mormann, M., & Koch, C. (2013).** Simultaneous modeling of visual saliency and value computation improves predictions of economic choice. *Proceedings of the National Academy of Sciences, 110*, E3858–E3867. [DOI](https://doi.org/10.1073/pnas.1304429110) · [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC3791693/)。提示搜索中视觉因素与价值因素需要区分。
7. **R07 — Horan, M., Daddaoua, N., & Gottlieb, J. (2019).** Parietal neurons encode information sampling based on decision uncertainty. *Nature Neuroscience, 22*, 1327–1335. [论文页](https://doi.org/10.1038/s41593-019-0440-1) · [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC6660422/)。猴子信息采样与决策不确定性的直接相关研究。
8. **R08 — Stewart, E. E. M., Ludwig, C. J. H., & Schütz, A. C. (2022).** Humans represent the precision and utility of information acquired across fixations. *Scientific Reports, 12*, 2411. [论文全文](https://www.nature.com/articles/s41598-022-06357-7)。支持将跨注视信息可靠性和效用作为可区分问题。
9. **R09 — Churchland, A. K., Kiani, R., & Shadlen, M. N. (2008).** Decision-making with multiple alternatives. *Nature Neuroscience, 11*, 693–702. [DOI](https://doi.org/10.1038/nn.2123) · [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC2453226/)。多选项条件下行为与真实神经活动共同约束累积解释。
10. **R10 — Tajima, S., Drugowitsch, J., Patel, N., & Pouget, A. (2019).** Optimal policy for multi-alternative decisions. *Nature Neuroscience, 22*, 1503–1511. [论文页](https://doi.org/10.1038/s41593-019-0453-9) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/31384015/)。用于界定最优多选项决策与当前经验race的区别。
11. **R11 — Drugowitsch, J., Moreno-Bote, R., Churchland, A. K., Shadlen, M. N., & Pouget, A. (2012).** The Cost of Accumulating Evidence in Perceptual Decision Making. *Journal of Neuroscience, 32*, 3612–3628. [DOI](https://doi.org/10.1523/JNEUROSCI.4010-11.2012) · [开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC3329788/)。停止的收益—成本理论背景。
12. **R12 — D’Ambrogio, S., Grohn, J., Khalighinejad, N., Mattar, M. G., Hunt, L., & Rushworth, M. F. S. (2026).** Interpretable abstractions of artificial neural networks predict behavior and neural activity during human information gathering. *Nature Neuroscience, 29*, 2036–2047；2026-06-26在线发表。[论文全文](https://www.nature.com/articles/s41593-026-02342-9)。借鉴从网络预测到可解释函数、再到外部验证的论证结构。
13. **R13 — Huys, Q. J. M., Eshel, N., O’Nions, E., Sheridan, L., Dayan, P., & Roiser, J. P. (2012).** Bonsai Trees in Your Head: How the Pavlovian System Sculpts Goal-Directed Choices by Pruning Decision Trees. *PLOS Computational Biology, 8*, e1002410. [论文全文](https://doi.org/10.1371/journal.pcbi.1002410)。用于约束“剪枝”这个术语的适用范围。
14. **R14 — Desender, K., Boldt, A., & Yeung, N. (2018).** Subjective Confidence Predicts Information Seeking in Decision Making. *Psychological Science, 29*, 761–778. [DOI](https://doi.org/10.1177/0956797617744771) · [作者机构版本](https://discovery.ucl.ac.uk/id/eprint/10076911/)。强调主观置信度与选择准确率并不等价。
15. **R15 — Wilson, R. C., & Collins, A. G. E. (2019).** Ten simple rules for the computational modeling of behavioral data. *eLife, 8*, e49547，方法文章。[论文全文](https://elifesciences.org/articles/49547)。参数恢复、模型恢复和生成检验的操作依据。
16. **R16 — Palminteri, S., Wyart, V., & Koechlin, E. (2017).** The Importance of Falsification in Computational Cognitive Modeling. *Trends in Cognitive Sciences, 21*, 425–433，方法/观点文章。[DOI](https://doi.org/10.1016/j.tics.2017.03.011) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/28476348/)。相对模型比较之外仍需检验生成行为与可证伪预测。

## 8. Fig.2–6 首轮实现与核查（2026-10-29）

已实现并运行 `scripts/paper/figures2_6/`：25个主 panels、5张组图，以及参考条件的 Fig.4D、Fig.5A 和 Fig.5B 分布统计表。输出在 `figures/paper/figure2/` 至 `figure6/`；逐panel图注和计算细节见同目录 caption 及脚本 README。源表、样本数、共同支持覆盖率、输入hash在 `data/paper/`。

实际统计口径补充：

- Fig.5只使用已有模拟中的7,545个TEST任务，每个模型三seed重复。真实及两种模拟都没有连续同节点访问；45,270个模拟重复中有1个遗忘模型重复被截断，明确报告并保留在分布尾部。此项已核查，不再是未执行检查。
- Fig.5C注意–选择效应用“偏左与偏右注视trial的、经任务左右最佳奖励差标准化的选择左侧概率差”，与前三列统一为概率差；未拟合额外logistic网络。
- Fig.6D采用回访后继续搜索时“下一目标尚未访问”的概率，控制condition、精确访问次数、深度和当前节点奖励。主图为全任务描述性检验，三源统一共同支持仅覆盖Xixi约15.2%、Yaya约36.5%的真实有关事件；TEST源表另存，不把这张图称为独立验证遗忘的证据。
- Fig.6C连接既有条件后验/模拟区间端点；真实终点时间为后验均值，图注明确不把连线解释为完整区间内部Brownian bridge。对停止时间后验先算比值再积分的完整平均漂移仍用于Fig.6B。
- 预测指标逐项与保存的TEST指标核对一致；188份读取的原数据、checkpoint、预测、模拟及缓存的SHA-256核对未变。没有新拟合、重新模拟或使用TEST调整模型。
- 原计划中参数恢复、共享方式一致的非DDM消融、额外训练seed等仍未实施；本轮图没有把这些实验画成已完成结果。共同支持之外不作外推，未匹配敏感性曲线尚未加入论文图。


### Fig.1修订：心理测量曲线（2026-10-29）

按当前用户要求，b加入四个contrast的颜色/点形图例；c改为每只猴子一张子图，横轴为真实最优与次优路径奖励差，纵轴为实际最优选择率，四条线代表四个mask contrast。精确整数分箱，不把gap≥3合并，不拟合sigmoid；n<20的格子仅保留源表，阴影为2,000次session-bootstrap 95%区间。当前gap=5每格只有4–10个trial，未画入主曲线。图形与计算位于`figure1/`现有脚本，统计新增`psychometric.csv`。f继续以平均访问次数为横轴，避免与d/e的contrast横轴重复。Fig.1展示行为表现，不是随训练日程的学习曲线。


### Fig.1正式采用左右子树心理测量曲线（2026-10-29）

用户确认后，正式panel c替换为左右子树选择曲线，并加入Xixi5/Yaya20 reference：每猴五条线，灰色reference独立于c1。横轴是左右最佳路径奖励的有符号差值，纵轴是选择左侧路径的概率；两参数logistic允许侧偏，点/区间来自真实数据。Mask使用配对session重采样，reference单独统计，Xixi reference使用bin内trial bootstrap。正式整图、独立panel和额外预览复用同一函数；数据统一为`data/paper/figure1/side_choice_*`。原最优–次优gap统计另存`optimal_by_reward_gap.csv`，不再用于正式c。


### Fig.1d增加累计Top2（2026-10-29）

正式panel d同时显示真实行为Top1与Top2。Top1为选择任一最优路径；Top2为所选奖励不低于八路径奖励的第二大值，包含Top1，第二名奖励并列路径均计入。实心/实线与空心/虚线区分两指标，颜色仍区分reference及四contrast；两者同样使用全部合法trial及95% bootstrap区间。源表新增top2、second_reward、top2_path_count，summary/session/contrast_effects同步增加累计Top2。存在第二名并列时，其随机选择基线不固定为25%。


### 无mask作为第五个呈现条件统一展示（2026-10-29）

用户说明reference实际为无mask版本。论文图1–6统一显示为No mask，并与四个masked contrast同列、同图例；去掉图1分隔线和参考点断线，按五条件顺序连线。图2/3真实行为曲线、图4跨条件汇总/校准、图5分布与条件效应均纳入No mask，图5A为2×5；原reference专用图片合并后删除。内部reference名称仅为数据标识，不改checkpoint或合并到c1。条件共同支持不足保留缺失，单session条件仍用trial bootstrap，不能伪造session重复。
