# Fig.6：固定位置转移之外，奖励如何调节探索

本图比较一阶转移、非DDM基准、joint F8-8无遗忘/有遗忘，展示四种探索策略能否再现猴子的行为规律。
主图不显示NLL、RMSE、MAE或综合模型排名。列为No mask和四个contrast，行为差异不跨条件平均。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/paper/figure6/analyze.py --device cuda
PYTHONPATH=src:. python scripts/paper/figure6/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper_figure6.py'
```

| Panel | 行为问题 | 横轴 | 纵轴 |
|---|---|---|---|
| a | 根节点奖励是否改变向下搜索？ | 刚看过的根节点奖励1–6 | 下一眼去该根任一直接子节点的概率 |
| b | 中层节点奖励是否改变继续下钻？ | 刚看过的中层节点奖励1–6 | 下一眼去该节点任一直接子节点的概率 |
| c | 节点奖励是否改变跨侧搜索？ | 刚看过的当前节点奖励1–6 | 下一眼去另一侧七节点子树的概率 |

每个panel两行分别Xixi/Yaya，五列分别No mask、1、0.25、0.125、0.0625。
三个panel依次对应图2c的第1、2、3列，纵轴均为0–100%绝对概率。
黑色点为真实、灰色点线为一阶模型、蓝色实线为无遗忘DDM、橙色虚线为有遗忘DDM、绿色点划线为非DDM。
图例在坐标内，只有a–c字母，不加说明性标题。原覆盖条件跨侧图和六模式绝对偏差移到补充图，不再占主图panel。

## 口径与解释

使用原7,545个TEST任务，不重新训练，不改划分或原自由模拟。
三个panel在相同真实继续探索state上评价四个模型的下一眼动作集合概率。
只统计确实存在下一眼的状态，不把终点虚构成继续。
每个点至少20个真实任务。重复state按事件计权，区间按任务/session聚类，不当成独立trial。

三个panel沿用真实六奖励共同step/node/revisit/side-coverage支持；目标权重只来自真实state。
bootstrap内共同重估支持及权重；匹配node后，一阶模型的奖励曲线为平线。
环境奖励仅用于描述已看节点；不把未来奖励直接输入决策读出，也不声称因果奖励效应。
不足20个任务的点缺失，不补0；Xixi No mask中层下钻奖励1只有18个任务。
真实和一阶预测的点估计与图2c一致；图2c用trial影响量t区间，本图用session bootstrap区间，不混用区间。

区间为2000次配对session聚类bootstrap百分位95%；单存储session数据按任务抽样。
区间条件于参数，不含参数重拟合不确定性。
本图能区分位置习惯与belief驱动探索，不能单独证明扩散STOP机制的必要性。
已查看过的TEST只作探索性内部比较；不预设DDM在所有指标上更好。
非DDM为五条件独立拟合（每条件1339参数），DDM为五条件联合拟合（1001/1002参数）；本图不能作为纯扩散机制消融。

## 补充图：覆盖条件跨侧与多步模式

`supplementary/switch_by_coverage_probabilities`保留原覆盖条件跨侧曲线：横轴是当前侧已经访问的不同节点数，不是奖励。
节点构成可以随coverage变化，所以一阶曲线也可以变化；只把它作为相同历史状态下的位置基准，不解释为coverage的因果效应。

`supplementary/sequence_patterns`保留六模式绝对偏差。对每个T>=3任务给定真实首点和T，各策略生成128条序列；模式按每序列是否至少出现一次统计，在任务内平均。
三个完整agent只运行原belief和注视策略，关闭STOP/choice；这不是完整agent的P(sequence|T)，也不是原自由模拟。
新序列在`data/paper/figure6/simulation/`独立保存，128个随机流逐任务与一阶模型一致，seed1234。
非DDM复用正式拟合参数，新生成相同口径的长度匹配样本；原转移/DDM样本与所有完整自由模拟不变。
六种模式允许重叠：连续下钻、兄弟比较、回退再选另一子节点、同侧换分支后下钻、跨侧后下钻、左右侧返回。
每个模型减去同一猴子的模式发生率后取绝对值，乘100表示百分点；零表示与猴子发生率完全一致。
六种模式与五条件分别保留，不汇总成RMSE或总体排名。绝对值不区分发生过多或过少，原始发生率仍在源表中。
每个配对bootstrap先分别计算模型与猴子发生率，再相减、取绝对值，最后求百分位区间。
不能对原有有符号区间的两个端点取绝对值，否则跨零时会得到错误区间。

重复模拟不增加独立任务数，区间条件于参数和已保存样本，不含参数重拟合不确定性。

## 文件

- 主图：`figures/paper/figure6/figure6_behavioral_explanation.{png,pdf,svg}`。
- 独立a/b/c：`panels/a_root_reward`、`b_middle_reward`、`c_cross_side_reward`。
- 主图a–c：`data/paper/figure6/comparison_curves.csv`；支持量：`comparison_support.csv`。
- 覆盖条件跨侧和六模式补充图：`comparison_behavior.csv`；各dataset逐state与逐trial数据仍在`comparison/<dataset>/`。
- 原NLL/RMSE版图移入`supplementary/historical_fit_scores/`，统计CSV留作历史，不进入主图。
- 更早的旧机制图在`supplementary/historical_shared_dynamics/`。

## 补充图：图2b指标的模型比较

`supplementary/search_organization_comparison.{png,pdf,svg}`为3行4列。
第一行复用图2b的一阶模型曲线、trial区间和原Holm星号；第二行为非DDM；第三行叠加无遗忘DDM实线/实心点、有遗忘DDM虚线/空心点。
四列依次为Xixi覆盖比例差、Xixi跨侧概率差、Yaya覆盖比例差、Yaya跨侧概率差；五色仍表示五条件。
同一指标的两猴、三行共用纵轴范围，以完整显示各模型区间。

覆盖为100×(真实不同节点数−128次模拟均值)/当前注视次数t，只用相同T>=t任务，显示前15眼。
三个完整agent沿用图6固定首点/T的探索策略样本，不使用原自由模拟的不同风险集，不重新拟合。
跨侧为相同真实继续探索state上实际动作减模型解析动作集合概率，按当前侧已看不同节点数分组。
正值表示真实覆盖更多或更常跨侧；越接近0表示该行为均值越接近。

此补充图三行均沿用图2b的trial口径：覆盖用配对trial差的95%t区间；跨侧按state计权、trial聚类CR1 SE，df=N−1。
它不使用主图的session bootstrap区间。每点至少20任务，模拟128次先在任务内平均。
第一行保留原170项Holm星号。非DDM与两种DDM共510个点统一Holm校正，包含两猴、五条件、两指标、所有x位置和结构性零差点；P<0.05显示一颗星。
非DDM每条件一行彩色星号；DDM每条件一对紧邻星号行：上排实心为无遗忘，下排空心为有遗忘；x坐标保持与检验点一致。
星号检验真实−模型均值是否为0，不是两个模型间差异；区间未校正，星号已校正，不能据无星证明等价。
所有区间条件于现有拟合参数及样本，不含重拟合不确定性。

数值表为`data/paper/figure6/comparison_search.csv`及各dataset的`comparison/<dataset>/search.csv`；
保存比例差、SE、区间及任务/事件数。运行analyze.py时，逐点验证一阶结果与图2b原表换算后完全一致。
原图2b、已有参数和原模拟保持不变；详细图注单独保存在补充图同目录。

`simulation.py`负责可复现的固定首点/T采样，`statistics.py`负责配对概率与区间，
`analyze.py`保留原数值审计并生成行为表，`plot.py`只读CSV画图；不修改src模型。

## 补充图：图2d六种模式的四模型版本

`supplementary/sequence_patterns_comparison.{png,pdf,svg}`为4行2列。
行依次为转移模型、非DDM、无遗忘DDM、有遗忘DDM；两列为Xixi/Yaya，五色仍表示五条件。
横轴沿用图2d的六种模式，纵轴为真实发生率减去模型发生率（百分点），八张子图共用纵轴范围。
正值表示猴子更常出现该模式，负值表示模型更常出现；本图保留方向，与原绝对偏差补充图并存。

每个T>=3 trial的真实0/1模式指标减去其128条模型序列的平均指标，再跨trial计算均值、SE和95%t区间。
重复模拟不增加独立样本量；检验为配对trial差值的双侧单样本t检验，df=N−1。
第一行保留图2d原60项Holm结果；后三行共180项统一Holm校正，显著时在区间外标同色星号。
星号检验残差是否为0，不是两个模型间的差异；不显著不表示模型等价。
本图与图2d都使用trial区间，不使用图6主图的session bootstrap区间。
沿用相同TEST任务、首点/T和已保存样本，关闭完整agent的STOP/choice，仅比较探索策略。

计算只读取`comparison/<dataset>/sequence_statistics.joblib`，保留所有既有结果：

```bash
PYTHONPATH=src:. python scripts/paper/figure6/analyze.py --patterns-only
PYTHONPATH=src:. python scripts/paper/figure6/plot.py --patterns-only
```

源表为`data/paper/figure6/comparison_patterns.csv`及各dataset的`patterns.csv`；
`pattern_comparison_sources.json`保存输入hash及检验口径，计算时逐项核对第一行与原图2d一致。
