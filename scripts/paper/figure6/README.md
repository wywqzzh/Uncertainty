# Fig.6：固定位置转移之外，猴子如何组织探索

本图比较一阶转移、joint F8-8无遗忘/有遗忘，展示猴子的具体行为规律，以及两个agent能否再现这些规律。
主图不显示NLL、RMSE、MAE或综合模型排名。列为No mask和四个contrast，行为差异不跨条件平均。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/paper/figure6/analyze.py --device cuda
PYTHONPATH=src:. python scripts/paper/figure6/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper_figure6.py'
```

| Panel | 行为问题 | 横轴 | 纵轴 |
|---|---|---|---|
| a | 当前一侧探索到什么程度后会换侧？ | 当前侧已经访问的不同节点数，包含根和当前节点 | 下一眼跨侧的概率 |
| b | 根节点奖励是否改变向下搜索？ | 刚看过的根节点奖励1–6 | 下一眼去该根任一直接子节点的概率 |
| c | 哪个模型更接近猴子的各类多步探索模式？ | 模型发生率减猴子发生率的绝对值，百分点，越小越好 | 图2预定的六类序列模式 |

每个panel两行分别Xixi/Yaya，五列分别No mask、1、0.25、0.125、0.0625。
a/b黑色点为真实、灰色点线为一阶模型、蓝色实线为无遗忘DDM、橙色虚线为有遗忘DDM。
c以猴子为共同参考，不再画黑点；灰色实心点、蓝色空心点、橙色空心点分别为三个模型的绝对偏差。
图例在坐标内，只有a–c字母，不加说明性标题。中层下钻、跨侧奖励曲线全部放入补充图，不能只展示有利结果。

## 口径与解释

使用原7,545个TEST任务，不重新训练，不改划分或原自由模拟。
a/b在相同真实继续探索state上评价三个模型的下一眼动作集合概率。
只统计确实存在下一眼的状态，不把终点虚构成继续。
a的节点构成可以随coverage变化，所以一阶曲线也可以变化；它是相同历史状态下的位置基准，不能把曲线斜率直接解释为coverage的因果效应。
每个点至少20个真实任务。重复state按事件计权，区间按任务/session聚类，不当成独立trial。

b沿用真实六奖励共同step/node/revisit/side-coverage支持；目标权重只来自真实state。
bootstrap内共同重估支持及权重；匹配node后，一阶模型的奖励曲线为平线。
环境奖励仅用于描述已看节点；不把未来奖励直接输入决策读出，也不声称因果奖励效应。
不足20个任务的点缺失，不补0。补充图保留所有中层下钻和跨侧曲线。

c对每个T>=3任务给定真实首点和T，各策略生成128条序列；模式按每序列是否至少出现一次统计，在任务内平均。
DDM只运行原belief和注视策略，关闭STOP/choice；这不是完整race的P(sequence|T)，也不是原自由模拟。
新序列在`data/paper/figure6/simulation/`独立保存，128个随机流逐任务与一阶模型一致，seed1234。
六种模式允许重叠：连续下钻、兄弟比较、回退再选另一子节点、同侧换分支后下钻、跨侧后下钻、左右侧返回。
每个模型减去同一猴子的模式发生率后取绝对值，乘100表示百分点；零表示与猴子发生率完全一致。
六种模式与五条件分别保留，不汇总成RMSE或总体排名。绝对值不区分发生过多或过少，原始发生率仍在源表中。
每个配对bootstrap先分别计算模型与猴子发生率，再相减、取绝对值，最后求百分位区间。
不能对原有有符号区间的两个端点取绝对值，否则跨零时会得到错误区间。

区间为2000次配对session聚类bootstrap百分位95%；单存储session数据按任务抽样。
重复模拟不增加独立任务数，区间条件于参数和已保存样本，不含参数重拟合不确定性。
本图能区分位置习惯与belief驱动探索，不能单独证明扩散STOP机制的必要性。
已查看过的TEST只作探索性内部比较；不预设两个DDM比一阶模型处处更好。

## 文件

- 主图：`figures/paper/figure6/figure6_behavioral_explanation.{png,pdf,svg}`。
- 独立a/b/c：`panels/`；中层和跨侧奖励曲线：`supplementary/`。
- a及c：`data/paper/figure6/comparison_behavior.csv`，包含共同任务数和配对区间。
- b及完整绝对发生率：`comparison_curves.csv`；各dataset的逐state与逐trial数据仍在`comparison/<dataset>/`。
- 原NLL/RMSE版图移入`supplementary/historical_fit_scores/`，统计CSV留作历史，不进入主图。
- 更早的旧机制图在`supplementary/historical_shared_dynamics/`。

`simulation.py`负责可复现的固定首点/T采样，`statistics.py`负责配对概率与区间，
`analyze.py`保留原数值审计并生成行为表，`plot.py`只读CSV画图；不修改src模型。
