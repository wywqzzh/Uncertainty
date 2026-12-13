# 猴子的探索与路径选择

统计与图保存在本目录的 `tables/` 和 `figures/`。PNG 用于预览，PDF 用于排版。图采用项目论文图的 183 mm 版宽、Liberation Sans 字体和图内图例。五个条件固定为 No mask、1、0.25、0.125、0.0625。条件色依次为灰、蓝、绿、橙、紫，圆点代表 Xixi，方点代表 Yaya。按奖励、层级或显著性着色的图使用各自图内图例。

## 图表索引

| 图 | 统计 | 对应表格 | 分析入口 |
|---|---|---|---|
| [01](figures/01_performance_and_reward_weights.pdf) | 最优率、得分率与三层奖励权重 | `performance.csv`、`choice_regression.csv`、`reward_weights.csv` | `analyze.py` |
| [02](figures/02_fixation_transitions.pdf) | 相邻注视转移 | `fixation_transitions.csv`、`fixation_transition_detail.csv` | `fixation_transitions.py` |
| [03](figures/03_child_fixation_history.pdf) | 子节点的注视历史与下一眼 | `child_fixation_points.csv`、`child_fixation_summary.csv` | `child_fixation_history.py` |
| [04](figures/04_fixations_and_choice.pdf) | 注视次数与最终路径选择，合并三层 | `fixations_and_choice.csv` | `fixation_choice.py` |
| [05](figures/05_fixation_count_by_contrast.pdf) | 注视次数及看向较高奖励的未访问子节点 | `fixation_count_trials.csv`、`fixation_count_summary.csv`、`fixation_count_tests.csv`、`higher_reward_child.csv` | `fixation_count.py` |
| [S01](figures/supplementary/S01_switching_target_depth.pdf) | 转向目标的树层级 | `switching_target_depth.csv` | `switching_depth.py` |
| [S02](figures/supplementary/S02_fixations_and_choice_depth_1.pdf)、[S03](figures/supplementary/S03_fixations_and_choice_depth_2.pdf)、[S04](figures/supplementary/S04_fixations_and_choice_depth_3.pdf) | 注视与最终选择，分别显示第一至第三层 | `fixations_and_choice.csv` | `fixation_choice.py` |

## 重画与复算

在项目根目录的 `BayesianBrain` 环境中从现有表格重画全部图。

```bash
PYTHONPATH=src:. python exploration/behavioral_performance/plot.py
```

要复算某项统计，在同样环境中把 `plot.py` 换成索引中的分析入口。默认 seed 为 1234，使用 2,000 次重采样计算逐点 95% 区间。多 session 条件按 session 重采样，只有一个存储 session 时按 trial 重采样。

## 计算口径

### 任务表现与奖励权重

图 01a、b 使用论文图 1 已存的全部合法 trial。最优率包含并列最优。得分率为实得总分除以各 trial 最高可得分之和，表中另有逐 trial 得分率的平均。

图 01c、d 在固定 TRAIN 上拟合八选一路径逻辑回归，固定 P1 截距为零。两种规格分别使用路径总奖励或三个层级的真实节点奖励，并使用相同的路径截距。系数表示原始奖励提高 1 分对路径 log-odds 的影响。VALIDATION 上的 Top‑1 和每 trial NLL 记录在 `choice_regression.csv`，两项增益均以正值表示分层模型更好。系数区间来自聚类 sandwich 标准误和 t 临界值。十个等权 Wald 检验与三十个单系数检验分别做 Holm 校正。

### 探索分布与转移

图 02 统计相邻有效注视之间的七类互斥转移。进入对侧的转移都归为跨侧，包括 `1→2`。每条转移的随机基准由出发节点决定，在其余 13 个节点上均匀分配。对实际类别指示值与随机概率之差做聚类双侧 t 检验，70 项统一作 Holm 校正。a、c 显示显著偏高的类别，b、d 显示其余类别。蓝、橙、灰分别表示高于随机、低于随机、不显著。图显示真实比例及其区间，随机基准与差值在表中。

### 子节点选择与转向

图 03 使用已存真实眼动中的直接子节点转移，A 是编号较小的子节点。以 A−B 的历史注视次数差分组，计数截止到当前这次注视。a 汇总全部事件。b 区分只看过 A、只看过 B 和两者均看过，并略微横移三组点。表格保留全部次数差，图显示 −4 到 4。每个点至少有 10 条事件和两个重采样单位。空分面表示没有符合门槛的点。

图 S01 使用已存真实眼动中目标为非直接子节点的转移。先按目标是首次注视还是回访分组，再统计该组中转向各层的比例，三层合计 100%。层级以树中心为参照。

### 注视与最终选择

图 04 和 S02–S04 使用固定 TRAIN 和 VALIDATION。一个观察单位是某个 trial 中的一个节点，所选路径上的节点记为入选。按实际奖励和探索期去重注视次数分组，未注视节点计为 0 次。合并图和三张逐层图都保留两只猴子与五个条件，显示 0–3 次注视。每点至少有 10 条节点记录和两个重采样单位，点按奖励略微横移。表中 `depth=0` 表示合并，`depth=1,2,3` 表示逐层，`events` 和 `chosen_nodes` 分别是节点记录数和入选数。图描述注视次数与入选比例的关联。

### 五个条件的注视次数

图 05 使用正式十份数据的全部合法 trial，保留零注视 trial。Yaya mask 仅保留 `reveal_radius=2.4`。去重前后的 processed 文件按 `trial_uid` 对齐，并核对逐条序列是否只合并了相邻重复节点。柱高用全量 trial 计算。每只猴子每个条件随机抽 120 个 trial 画散点，去重前后使用相同的抽样和抖动，seed 为 1234。纵向抖动最多 0.2 次，仅用于分开重叠的点。

每个分面单独对五个条件做 10 项双侧 Welch t 检验，以 trial 为单位，用 Holm 校正分面内的 10 个 p 值。图只标注横轴上相邻条件之间显著的结果，完整两两比较保存在 `fixation_count_tests.csv`。\*\*\*、\*\*、\* 分别表示校正后 p<0.001、p<0.01、p<0.05。统计检验以 trial 为单位，未对 session 聚类。

每个分面的右组按事件统计看向较高奖励子节点的比例。纳入下一眼落在当前节点的两个直接子节点之一，且两个子节点此前都未出现在该 trial 注视序列中的转移。trial 开始的中心点视为节点 0，其两个子节点为 1 和 2。合并全部层级，比较两个子节点各自的实际奖励，排除奖励并列的事件。表中同时记录比例、分子、分母、并列数和分母中的中心出发事件数。逐 trial 核对了去重前后的纳入事件，右组两排使用相同的统计结果。

### 仅保留统计表的分析

`fixation_depth.py` 复算每层每节点的平均探索注视次数。以论文图 1 的全部合法 trial 为分母，各层总注视次数分别除以层内节点数 2、4、8。回访和零注视 trial 均计入。结果保存在 `fixation_depth.csv`。

`continuation_policy.py` 复算子节点路径价值与下一眼的关系。用固定 TRAIN 和 VALIDATION 的 No mask、0.125 和 0.0625，筛选下一眼实际落在直接子节点的事件。No mask 使用真实奖励减 3.5，低 contrast 将尚未直接注视的节点记为 0。子节点价值为从该节点出发的最高路径总值，包含子节点本身。可加 `--all-node-rewards` 用真实奖励对照。表中保留等宽箱内的选择比例和以出发节点为固定截距的回归。低 contrast 另有控制子节点注视历史的回归，每种规格分别做 Holm 校正。
