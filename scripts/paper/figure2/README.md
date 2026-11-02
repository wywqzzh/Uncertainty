# Fig.2：完整探索序列的组织

主图 `figures/paper/figure2/figure2_exploration_process.{png,pdf,svg}`，四个单独 panels 在同目录 `panels/`。全部统计在 `data/paper/figure2/process/`。这是对真实行为的分析，不读取模型的潜在 belief 或证据来定义行为。

```bash
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/analyze.py
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper*.py'
```

使用 BayesianBrain 环境。默认 seed1234、每个留出 trial 128条一阶转移对照、1,000次 session bootstrap。独立脚本从原始处理后数据和现有划分重算；不重拟合、不改动六个主模型，也不重新生成其自由模拟。

## 四个 panels

| Panel | 内容 | 统计对象 |
|---|---|---|
| a | 两猴×五条件的14×14实际转移矩阵（2行5列） | 全部合法trial的相邻访问；纵轴当前节点、横轴下一节点；按行归一化，无平滑，十图统一0–1白—橙线性色标 |
| b | 三种连续操作相对一阶节点转移对照的发生率差 | TEST中T≥3的trial，每种片段是否至少出现一次；允许重叠 |
| c | 分支覆盖程度与转移方向；当前奖励与继续查看的关系 | 所有有后续访问的事件；匹配当前节点、次数、条件和访问历史，保留共同支持 |
| d | 两猴×五条件的过程概貌，以及更长历史提供的预测信息 | 入口、多步片段、回访率；另列二阶相对一阶节点表的留出NLL改善 |

## 编码与对照

Panel a使用全部合法trial的相邻节点计数：P(j|i)=N(i→j)/sum_k N(i→k)。不跨trial连接，不计终末节点之后的转移。无出发事件的行保留NaN并画灰色；有观察的行中未发生的转移为0。`observed_transitions.csv`保留count、source_count、source_trials和probability。图中细线区分根1–2、中层3–6和叶7–14。此描述性矩阵不替换下面TRAIN-only的对照表。

仅更新新增转移统计可运行 `analyze.py --transitions-only`，它读取已保存的全trial `visits.csv`；不会重新抽取128条对照，也不改变原有b–d统计。

两个根节点各自为区域R左={1}、R右={2}。另外四个区域为B3={3,7,8}、B4={4,9,10}、B5={5,11,12}、B6={6,13,14}。根节点不分配到其某条后代路径。当前分支的coverage为截至当前已访问过的不同节点数（1–3），重复访问不增加coverage。same_side_other包括返回本侧根节点，不要求访问对称位置。是否回访是目标的独立历史属性，不与转移方向并列成互斥类别。

三个预先指定的片段：相邻的根→其子→其孙；中层→其叶→其另一叶；将连续同区域访问压缩成bout后的A→B→A（A/B均非根）。不能只看深度1→2→3来判定一条连接路径。中途有根区域的bout会打断第三种片段。每trial可以同时包含多个片段，发生率不能相加当作策略份额。

一阶对照只用TRAIN估计14×14转移概率，对每个允许目标加0.5伪计数，禁止当前节点自转移及中心0。每个TEST trial固定真实首节点和长度，生成128条序列。这是条件于长度的序列统计对照，不预测停止。`control_trials.csv`保存逐trial真实/对照片段和Monte Carlo标准误；主图误差对任务/session配对重采样，不把128条对照当作128个独立任务。对照Monte Carlo标准误小于约0.19百分点；主CI不包含TRAIN转移参数的不确定性。

二阶对照为

\[
P_2(k\mid i,j)=\frac{n_{ijk}+K P_1(k\mid j)}{n_{ij\cdot}+K}.
\]

TRAIN估计计数；VALIDATION在K=5、20、100、∞中选择，完全相同分数时取更大K。TEST只在第3次及以后访问计算`[NLL_1-NLL_2]/#events`，正值表示改善。不使用最终T、最终choice、未来节点奖励作为输入。这是统计描述工具，不新增主模型结构，不能用它识别唯一的认知搜索算法。已有TEST此前被查看过，属于内部验证。

## 不确定性与支持

- 95% pointwise session bootstrap区间；Xixi5只有一个汇总session，改用trial bootstrap。未做多重比较校正，不能将全部格子的区间当作确认性显著性检验。
- coverage对照同时匹配condition、精确访问次数、当前node、是否回访、当前奖励组；保留Xixi25.4%、Yaya44.3%的分支内事件。不能外推到其余无共同支持的事件。
- reward对照匹配condition、精确访问次数、当前node、是否回访、coverage；按深度分开。根节点分析下一眼是否直接下钻；中/末层分析下一眼是否仍在当前分支。
- c使用匹配后的真实事件权重，并非五条件等权。根节点的奖励关联与中/末层的关联不强制同向。
- d前三种片段分母是T≥3的trial，入口分母T≥1，回访分母所有访问；CSV保留每项分母与区间。零访问trial不伪造入口。
- 分支bout长度分布包含终末bout；终末是trial停止处截断，不能作为主动离开分支。`bout_censoring.csv`另报全数据终末比例。

## 本次结果支持的描述

Masked条件大多从根节点进入（94.8%–96.1%），然后在分支内访问，并随着分支节点被看过而更多转移出去。Yaya无mask的入口分布不同，根入口仅22.8%，不能强行套用同一个固定起点。

Xixi masked条件的叶间连续转移比一阶对照多5.8–11.9百分点，但连接的根→中→叶片段未显示超出一阶对照的明确额外增加。Yaya的三个低contrast条件同时有更多连续下钻和叶间转移。两猴masked条件的短程A→B→A分支返回比一阶对照少。不能据此命名为纯深度优先搜索。

二阶历史在十个条件的留出预测中均优于一阶：Xixi改善0.027–0.142 nats/visit，Yaya改善0.118–0.205，描述性95%区间均为正。说明单一上一位置偏好并不充分，但不能排除访问阶段、session或其他未建模因素，也不单独证明某种记忆/规划算法。

## 补充检查与复现

`supplementary/`包括完整序列条带（每条件50trial）、分支bout分布、一阶14×14概率矩阵、原奖励下钻/换侧曲线及深度占比。原实际序列示例与搜索循环示意已移除，原c–e顺次改为b–d；TRAIN-only矩阵保留在补充图，与主图a的全trial实际矩阵区分。

`trials.csv`、`events.csv`、`visits.csv`、`branch_bouts.csv`保存逐trial/事件编码；`observed_transitions.csv`对应a，`motifs.csv`对应b，`turns.csv`对应c，`description.csv`、`scores.csv`对应d，`validation.csv`保存二阶对照的选模记录；`provenance.json`保存输入SHA-256。图注在主图目录。更新代码后重跑两条命令即可，原模型和模拟无需重新执行。
