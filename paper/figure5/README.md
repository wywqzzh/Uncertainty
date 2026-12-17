# 图 5　何时停止搜索，继续搜索时看哪里

[图 5 合图 PDF](../../figures/paper/figure5/figure5.pdf) · [PNG](../../figures/paper/figure5/figure5.png)

## a、b　合并四个 Mask 条件，控制探索进度

[A](../../figures/paper/figure5/a_stop_by_reward.png) · [B](../../figures/paper/figure5/b_stop_by_expected_reward.png) · [统计表](../../data/paper/figure5/)

每只猴子分别合并 c = 1、0.25、0.125、0.0625，排除 No mask。共 5,116 个验证任务，每个任务固定使用第 1 条闭环模拟轨迹。真实与模拟各自使用自己的注视历史和停止事件。从第一眼开始，每次注视后贡献一个决策点，直到本序列停止。只在最后一眼记一次停止。

- **A** 在至少看完一条路径的 27,114 个真实决策点中，按已完整看过的最高客观路径总奖励分箱。完整查看要求三个节点都曾被直接注视，顺序不限。
- **B** 在全部 41,619 个真实注视后决策点中，按主模型从当时历史推断的八条路径最高期望奖励分箱。模拟侧也沿每条模拟序列单独回放信念。A 和 B 的样本范围和纵轴刻度不同。

### A、B 的共同权重

[A 分层计数与权重](../../data/paper/figure5/a_stop_by_reward_strata.csv) · [B 分层计数与权重](../../data/paper/figure5/b_stop_by_expected_reward_strata.csv)

以每只猴子、每个面板为单位，按 contrast 和截至当前的注视次数 \(s=(c,t)\) 分层。只保留真实与模拟两侧各五个奖励组都有决策点的层。对来源 \(u\) 和奖励组 \(r\)，以 \(N_{u,s,r}\) 表示决策点数，\(D_{u,s,r}\) 表示停止次数。用各层中猴子的决策点总数确定权重，所有奖励组和两条曲线共用这些权重。

\[
w_s=\frac{\sum_r N_{\mathrm{monkey},s,r}}
           {\sum_{s'\,\mathrm{保留}}\sum_r N_{\mathrm{monkey},s',r}},
\qquad
\widehat P_{u,r}=\sum_{s\,\mathrm{保留}} w_s\frac{D_{u,s,r}}{N_{u,s,r}}.
\]

| 面板 | 被试 | 保留的层数 | 真实决策点（纳入 / 原有） | 模拟决策点（纳入 / 原有） |
|---|---|---:|---:|---:|
| A | Xixi | 36 | 10,234 / 10,385 | 10,246 / 10,444 |
| A | Yaya | 53 | 16,669 / 16,729 | 16,243 / 16,391 |
| B | Xixi | 39 | 16,434 / 18,806 | 16,645 / 19,130 |
| B | Yaya | 54 | 20,528 / 22,813 | 21,037 / 23,492 |

汇总表中的 estimate 是图上标准化后的停止概率，raw_estimate 是全部有效决策点的原始比例。分层表中被排除的层权重为零。误差线为按 session 配对的 10,000 次乘子 bootstrap 的 2.5% 和 97.5% 分位数（种子 1234）。Xixi 有 19 个 session，Yaya 有 24 个。每次为每个 session 独立生成一个均值为 1 的指数权重，同日所有条件、真实试次及其配对模拟共用它，再重新计算各层停止率和真实参考权重。正权重使稀疏层在每次重复中都有记录。控制进度后的关联仍不能说明奖励直接导致停止。

## c　三个 STOP 特征的逐条件贡献

[主图 C](../../figures/paper/figure5/c_certainty_gain.png) · [矢量 PDF](../../figures/paper/figure5/c_certainty_gain.pdf) · [统计与参数](../../data/paper/figure5/c_certainty_gain.csv)

分别分析 Xixi 和 Yaya 的 No mask 和四个 Mask 条件，共 7,540 个验证试次。用正式 Belief Search 模型沿猴子的真实注视历史回放各时刻的信念与注视策略。首次决策在中央注视之后，纳入零次注视试次，直到猴子实际停止。每个试次的停止损失为所有继续决策与最终停止决策的负对数似然之和。

每个条件的三根横柱分别表示策略加权节点确定性、已完成的注视次数和最大路径确定性。两种方法都冻结信念与注视策略，使用各自的完整 STOP 作为对照。

- **左列**固定所有权重，把待检验特征替换为该猴子、该条件全部训练决策点上的平均值。横轴为替换后的验证 NLL 减去完整模型的验证 NLL，按试次平均，单位为 nats/trial。
- **右列**在训练集分别重拟合完整 STOP 和每个删项 STOP，保留原有系数约束。横轴为验证集上的相对偏差减少量（Partial deviance explained），即 \(100(1-\mathrm{NLL}_{\rm full}/\mathrm{NLL}_{-i})\%\)。正值表示保留该项能改善停止预测。各项分母不同，不可相加。

每个条件在验证集进行 5,000 次配对 bootstrap，种子 1234。Xixi No mask 仅有一个 session 标识，按完整试次抽样，其余按 session 抽样。左列每次计算损失总差除以抽中的试次数，右列使用配对的损失总和计算比值。误差线为 95% 分位数区间，未计入重新训练的不确定性或多重比较校正。绝对值低于 0.0005 nats/trial 或 0.005% 的标签记为 ≈0 或 ≈0%。柱长保留原值。

两只猴子在五个条件下，策略加权节点确定性均带来最大的预测改善。该比较衡量给定模型表征下的预测贡献，不能单独证明因果作用。

### 补充图　15 类特征的验证集 CPD

[附图 PNG](../../figures/paper/figure5/supp/c_stop_cpd.png) · [矢量 PDF](../../figures/paper/figure5/supp/c_stop_cpd.pdf) · [统计表](../../data/paper/figure5/supp/c_stop_cpd.csv)

补充分析沿用 A、B 的四个 Mask 条件，从第一次注视后开始，仅分析真实行为。每只猴子合并四个条件，在训练集拟合包含搜索进度与历史、路径价值及确定性共 15 类特征的辅助逻辑回归，逐类删除并重拟合。价值和确定性按训练集标准化，对总损失采用 L2 惩罚（系数 0.01）。验证集纳入 Xixi 的 2,882 个试次和 18,806 个决策点，Yaya 的 2,230 个试次和 22,813 个决策点。

条件与步数交叉项从第 15 步起合并，删除时以公共截距替代。当前位置、完整路径数分别成组移除。第一层回访交互项单独检验，移除位置或回访主效应时仍保留。CPD 沿用主图右列的相对偏差减少量，按验证 session 配对抽样 5,000 次计算 95% 区间。由于特征集、条件合并方式和起始时刻不同，不能直接与主图数值比较。

## d　已有高价值、低熵路径时，还会继续搜索吗？

[图 D](../../figures/paper/figure5/d_policy_uncertainty.png) · [矢量 PDF](../../figures/paper/figure5/d_policy_uncertainty.pdf) · [汇总表](../../data/paper/figure5/d_policy_uncertainty.csv) · [逐层权重](../../data/paper/figure5/d_policy_uncertainty_strata.csv) · [各 session 计数](../../data/paper/figure5/d_policy_uncertainty_sessions.csv)

沿用 A、B 的四个 Mask 验证条件和每个任务一条闭环模拟轨迹。每次注视后重新找出期望总奖励最高的路径。保留其期望奖励 ≥ 11.5 且该路径总奖励分布的归一化熵 ≤ 0.5 的时刻。路径熵除以 log(16)，期望值并列时取并列路径的平均熵。两个条件须落在同一条路径上。这里的低熵阈值是本图的分析定义。无需直接看齐三个节点，也不要求该路径最终被选中。每条序列可以贡献多个决策点。

横轴为 14 个节点的归一化熵（除以 log(6)）按模型预测的下一眼注视概率加权的平均值。该策略只依赖截至当前的历史，终点也计算假如继续搜索时的策略。分组为 [0, 0.4)、[0.4, 0.6)、[0.6, 1]。三组在四个 contrast 中都有可比数据。真实侧和模拟侧各自沿本身的注视序列推断信念，纵轴分别来自猴子和模拟实际发生的停止事件。

沿用 A、B 的加权和 session 配对区间计算，分层时在 contrast 和已完成的注视次数之外增加最高期望奖励组 [11.5, 12.5) 或 ≥ 12.5。仅保留两侧三组均有记录的层。奖励组内仍允许连续价值和熵存在差异。Xixi 保留 38 层，纳入 1,474 / 1,992 个真实决策点和 1,333 / 1,949 个模拟决策点。Yaya 保留 49 层，纳入 2,347 / 3,559 个真实决策点和 2,089 / 3,322 个模拟决策点。

这个指标包含最佳路径本身的节点，也是主模型 STOP 的输入。它能描述真实停止行为与推断的不确定性的关联。模拟曲线反映主模型能否复现该关联，单凭此图无法判定猴子在核实当前路径还是检查替代路径。

## e、f　找到高价值路径后，下一眼看哪里？

[图 e　四类搜索构成](../../figures/paper/figure5/e_search_composition.png) · [图 f　搜索类别与随机注视基线](../../figures/paper/figure5/f_search_vs_chance.png) · [逐试次数据](../../data/paper/figure5/ef_search_events.csv) · [比例与随机基线](../../data/paper/figure5/ef_search_categories.csv)

两图共用四个 Mask 验证条件下的真实行为。用冻结的主模型沿真实注视历史回放信念，每个 trial 取第一次有路径同时满足以下两项的时刻。

1. 三个节点都已被直接注视，顺序不限。
2. 该路径的期望总奖励至少为 12.5，沿用 b 的最高分组下界。此阈值仅用于划分分析中的奖励组，主模型没有这个停止阈值。

e、f 不按熵筛选。表中 entropy 仅描述当时的路径总奖励归一化熵。不同于 d，e、f 要求直接看过路径上的全部节点。若同一时刻有多条路径达标，取其中期望奖励最高的路径作为目标。该批数据中目标和前两名竞争路径集合均唯一。回放时连续重复注视已合并，分析下一眼时将达标时刻对齐到该段的第一次原始注视，保留紧接着的重复注视。没有后续注视的 trial 不进入分母。每个 trial 最多贡献一次。Xixi 有 432 条，Yaya 有 488 条，目标路径熵中位数分别为 0.108 和 0.143。

### 竞争路径的选择

在首次达标时刻 \(t_0\)，读取相应猴子、相应条件的主模型 Choice 模块。用当时的节点信念和已拟合的三组层级权重，得到八条路径的评分及选择概率。

\[
S_p=\sum_{d=1}^3\left[\alpha_d\frac{\mu_{j_d}-3.5}{2.5}-\beta_d H_{j_d}\right],
\qquad \pi_p=\operatorname{softmax}(S)_p .
\]

这里 \(H_{j_d}\) 是节点奖励分布的归一化熵。排除当前目标路径后，按 \(\pi_p\) 从高到低取两条竞争路径。此处的概率表示假如现在做选择时模型对各路径的偏好。排序只用截至达标时刻的历史。逐试次表中的 competitor 按名次列出两条路径，p_choice_target、p_choice_top1、p_choice_top2 保留八条路径一起归一化的选择概率。

### e　互斥分类

| 分类 | 下一眼的落点 |
|---|---|
| Confirmation | 仅属于目标路径 |
| Alternative | 仅属于两条竞争路径的节点并集 |
| Shared | 同时属于目标和竞争路径 |
| Other | 两者均不属于 |

当下一眼落在共享节点时，额外检查一次后续注视。如果后续注视属于目标专属或竞争专属节点，按这一眼重新归类。若在共享节点上停止且最终选择目标路径，归入 Confirmation。其余情况仍为 Shared。图 e 的四类相加为 100%。逐试次表的 original 记录下一眼的原始类别，category 记录结合后续行为的类别。Xixi 的 89 条 Confirmation 中，87 条来自共享节点上停止后选择目标路径。分类包含最终选择，解读时应与单眼落点分开。

### f　搜索类别与随机注视基线

左右两图直接采用 e 中重新分配 Shared 后的 Confirmation 和 Alternative。分母包括该猴子的全部入选试次，含仍归为 Shared 和 Other 的试次。每条记录最多计入其中一根柱。误差线为按 session 聚类的真实比例 95% 置信区间，自由度为 session 数减一。

虚线表示条件随机注视基线。每个试次固定达标时刻的目标路径、两条竞争路径、实际剩余注视次数和最终选择。后续每眼独立地在 14 个节点中均匀抽取，允许重复。随机落点与真实落点共用 e 的分类规则。即使真实下一眼没有落在共享节点上，随机下一眼也可能落在共享节点上，因此每个试次都要判断是否还有下下一眼。

令 \(c,a,s\) 分别为目标专属、竞争专属和共享节点数除以 14。令 \(I\) 表示最终是否选择目标路径。逐试次随机概率可精确计算。

| 达标后剩余注视次数 | Confirmation | Alternative |
|---|---:|---:|
| 1 | \(c+sI\) | \(a\) |
| ≥ 2 | \(c+sc\) | \(a+sa\) |

每只猴子的基线为其各试次随机概率的均值。逐试次表中 stop_after_next 和 chose_target 记录条件，chance_confirmation 和 chance_alternative 记录随机概率。汇总表中 f 的 difference 为真实类别指示量减去对应随机概率的均值，差值的 95% 区间同样按 session 聚类，未作多重比较校正。

| 猴子 | Confirmation | 随机基线 | Alternative | 随机基线 |
|---|---:|---:|---:|---:|
| Xixi | 89/432（20.6%） | 12.4% | 147/432（34.0%） | 23.8% |
| Yaya | 37/488（7.6%） | 10.5% | 239/488（49.0%） | 25.5% |

该基线控制了实际剩余注视次数和最终选择，未控制空间转移偏好。图 f 和 e 来自同一批分类结果，不能视为两份独立证据。

## 复现

在仓库根目录运行以下命令。第一步生成 a、b、d 和补充分析使用的停止事件与来源表，已有匹配缓存时可跳过。下列绘图命令直接读取统计表。去掉指定命令的 `--plot-only` 可重新计算对应分析，c 和补充图只拟合 STOP 辅助回归，主模型始终冻结。

```bash
export PYTHONPATH=src:. MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m paper.figure5.stop_events
python -m paper.figure5.panels_ab --plot-only
python -m paper.figure5.panel_c --plot-only
python -m paper.figure5.panel_d --plot-only
python -m paper.figure5.search_categories --plot-only
python -m paper.figure5.supp.stop_cpd --plot-only
```

仅更新图 5 合图和正文合订本时，使用已有的六个面板 PDF。

```bash
PYTHONPATH=src:. python -c 'from paper.assemble import compose_figure5, assemble_album; compose_figure5(); assemble_album()'
```
