# 可观察行为比较 / Observable behavior comparison

这些指标直接比较真实与模拟的注视序列、选择和任务奖励，不调用模型的 belief、uncertainty、读出或 STOP 参数。客观分析不读取拟合 checkpoint。吻合表示模型复现了相应可观察关系，不表示内部机制唯一或获得因果证明。

本分析与模型内部状态分析按数据集统一归档到 `data/bayesian_dynamic_decision/<dataset>/`：`observable/` 保存客观指标，`model_based/` 保存模型指标，双方只保存 all 结果。两类图片与预测图统一位于 `figures/bayesian_dynamic_decision/<dataset>/`。总览见[机制比较](mechanism_comparison.md)。

## 数据与比较范围

- 真实数据取 `choice_valid=True`，按 `trial_uid` 严格配对模拟 trial，并检查模拟选择有效、双方 `node_values` 相同。沿用合法节点 `1..14` 和八条合法路径；重算全部路径收益，不使用缓存的 `is_optimal` 判断并列最优。
- 只使用所有配对有效 trial 的 `all` 结果，属于包含训练数据的描述性检查，不单独输出测试集机制统计。按 dataset 分别计算；当前 mask dataset 已按 contrast 拆分，脚本不另做 contrast 分层。`Xixi5_dedup`、`Yaya20_dedup` 没有 contrast 列，作为各自独立的任务条件展示，不与 mask 条件合并，也不声称控制了其 contrast。
- 使用现有 stochastic、seed `1234`、最多 `30` 次注视的模拟。这里 `T` 是各来源保存的序列长度，`t` 是其中的节点注视事件序号；真实 dedup 仅合并连续重复，非连续回访仍保留。
- 双方直接使用当前保存的注视序列；分析不对模拟结果事后去重。模拟若生成连续重复节点，它们仍计为生成的注视事件，不能据此推断真实数据的停留时长。
- “注视节点的真实奖励”和“完整注视路径”均为任务及访问记录的统计量。它们不表示奖励已被准确识别，也不排除周边视觉信息。

## 精简后的主图：五组指标、三张图

### 1. 停止：`3.1_stopping.png`

左图为完整注视次数分布：

\[
\widehat P(T=k)=\frac{\#\{T=k\}}{N}.
\]

每个整数长度独立显示，从 0 到双方最大保存长度，不合并尾部。分母是该来源全部配对 trial；下方 `Eligible n` 是分母 N，不是当前长度的频数。区间使用双方共享的 session bootstrap。模拟达到 30 次上限的长度保留并标注数量，不把它当成自主停止的证据。

右图为完整注视路径奖励与停止率。前 t 次注视的唯一节点集合包含某路径全部三个节点时，该路径计为完整注视；对这些路径取最大真实总收益，分为 `3–7`、`8–10`、`11–18`。控制精确 t、完整路径数量和当前节点编号，比较共同支持上的停止概率。完整路径可共享节点，不能将数量解释成独立证据数。

停止风险集包含所有到达当前状态的 trial，包括恰在该状态停止者；只使用当前及过去的访问记录。现有模拟未标记第 30 次注视后的自主/强制停止，因此双方条件停止统计只使用 t<30；达到上限的 trial 仍贡献此前状态。该奖励关系仅适用于至少完整注视一条路径的状态，不代表所有停止事件，也不表示奖励已被准确识别。

### 2. 搜索：`3.2_reward_guided_search.png`

仅使用 `1<=t<30` 且存在下一次注视的继续状态，将当前节点真实奖励分为 `1–2`、`3–4`、`5–6`。控制精确 t、当前节点编号、该节点是否首次访问。

- 下钻概率：下一眼进入当前节点的任意严格后代，不限直接子节点；分别显示深度 1、2。叶节点没有后代，删去其恒零面板。
- 换侧概率：下一眼进入另一侧一级根分支；分别显示深度 1、2、3。

共五个面板，保留深度差异，不混合不同层级的行为。下钻与换侧互斥，但不覆盖所有转移。

### 3. 选择：`3.3_choice.png`

左图为任务难度与最优选择率。路径真实收益为其三个节点奖励之和；所选路径收益等于八条路径的最大收益时计为最优，包括所有并列最优。横轴为最佳与第二名路径真实收益差，分为 `0 (tie)`、`1`、`2`、`3+`。使用全部配对 trial，不按注视历史筛选。

右图为全程注视—选择耦合。左右根分支节点集合互斥；横轴是左侧注视次数减右侧注视次数，回访计入次数；纵轴为最终选择左侧的概率。控制左右各自最佳路径的真实收益差，每侧最佳收益使用该侧全部四条合法路径，不要求曾注视这些路径。

横轴保留十七个等间隔整数分箱 `≤−8, −7, …, −1, 0, 1, …, 7, ≥8`，仅合并两端尾部。真实和模拟原始 trial 数均不少于 20 的分箱才参与共同支持匹配；稀疏箱保留刻度及 `raw_n`，均值/区间为空、匹配 `n=0`。匹配后 n<20 的点仍留空。支持范围和估计可能随分箱改变。

全程耦合可能包含选择准备或终末凝视，只表示行为关联。折线仅连接分箱估计，不插值生成样本、不强加 logistic 曲线；不能仅凭 S 形证明 DDM 或因果作用。

### 移出主图的内容

不再绘制经验停止 hazard、未控制步数的完整路径数量—停止率、节点/路径覆盖、下一眼是否访问新节点、regret、难度—长度及前两眼耦合。原来的五张图由上述三张主题图替换；底层 states/trials 明细及已计算的辅助统计继续保存在数据表中供追溯。模型拟合和模拟结果不受影响。

## Contrast 汇总图

`figures/bayesian_dynamic_decision/summary/3.1_contrast_summary.png` 是三行两列的跨条件汇总图：行依次是 Xixi BHV、Yaya BHV、Yaya MVB，左列为真实收益排名 top-1/top-2 路径选择率，右列为平均注视次数。横轴按 `0.0625, 0.125, 0.25, 1` 顺序等距展示四个条件；刻度下标注该批次各条件的配对 trial 数。黑色为真实、蓝色为模拟，左图实线/圆点为 top-1，虚线/方点为 top-2。

Top-1 要求所选路径真实总收益达到八条路径最高值；top-2 要求不低于第二大值，阈值处并列路径均计入。这是任务表现，不是模型概率 top-2 预测准确率。仅包含八份 mask 数据，Xixi5/Yaya20 不并入 contrast 条件。

每个猴子独立按 session bootstrap，跨 contrast、来源和指标共用 session 抽样，保留每个条件的 trial 加权分母，默认1000次、seed1234。图中为逐点95%区间，不包含重拟合和多模拟 seed 的变异。条件分别拟合，因此复现趋势不等于预测未见 contrast。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/contrast_summary.py
```

数据位于 `data/bayesian_dynamic_decision/summary/contrast_trials.csv`、`contrast_summary.csv`、`contrast_metadata.csv`，以group列区分三个批次。完整流程在默认八份 mask 模拟均存在时自动更新，并纳入已有的Yaya BHV模拟；尚无模拟的条件跳过。

## 标准化、样本量与区间

奖励分层和注视—选择耦合使用共同支持上的标准化。设 `s` 为真实/模拟来源、`g` 为比较组、`x` 为上述控制变量组合；只保留各来源、各比较组均有有效分母的 `x`，再使用同一套 pooled-risk 权重：

\[
\widehat\theta_{sg}=\sum_{x\in\mathcal C}w_x\,
\frac{y_{sgx}}{n_{sgx}},\qquad
w_x=\frac{\sum_{s,g}n_{sgx}}{\sum_{x'\in\mathcal C}\sum_{s,g}n_{sgx'}}.
\]

每个指标按其有效分母独立求支持和权重：停止用完整路径奖励可定义的风险状态，下一眼指标仅用 `t>=1` 且继续探索的状态，注视—选择用有效 trial。这使双方及各比较组在支持内具有相同的控制变量分布；不是逐 trial 匹配，也不保证未记录因素平衡。`raw_n` 表示匹配前有效分母，`n` 表示共同支持内保留分母；支持外不外推，无支持单元留空，不填零。

session 为重采样单位，双方共用每次抽样，进行 `1000` 次 bootstrap，seed 为 `1234`；每次重算共同支持和 pooled 权重，没有共同支持的 replicate 不参与区间，保留数记为 `bootstrap_valid`。图区间为逐点 95% percentile 区间，不包含重新拟合或多次模拟造成的变异。图中显示 eligible `n`（长度分布为全部 trial 分母，条件曲线为参与估计的状态/转移/trial 数），默认 `n<20` 隐藏估计和区间，少于两个 session 不画区间；完整估计与 `raw_n/n` 仍保存在 CSV。

## 能回答与不能回答的问题

固定精确注视步数后，奖励条件下的停止差异可检验“仅由注视步数决定停止”的简化解释。现有字段没有逐次注视起止时间或 duration，不能由这些曲线排除真实物理时间控制；`eye_sample_rate`、`reveal_hold_time` 也不能还原各次实际时长。

总体序列长度、覆盖、平均注视奖励和总体路径偏好吻合，可能来自边际分布匹配。任务价值条件曲线、条件搜索和注视—选择耦合增加了对联合行为的约束，但历史是主动选择出来的，未观测感知和准备过程仍可能造成关联。不得将这些统计量命名为主观 belief、已获取信息或已解决的不确定性。

## 运行与输出

在含 PyTorch 的 `BayesianBrain` 环境下，读取现有数据和模拟；不会重新拟合或重跑模拟：

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/mechanism/observable.py --datasets Xixi_mask_bhv-c0.0625_dedup
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot_observable.py --datasets Xixi_mask_bhv-c0.0625_dedup
```

仅生成 all 结果。计算脚本支持 `--result-dir`、`--simulation-dir`、`--output-dir`、`--bootstrap-samples`、`--seed`、`--policy`、`--simulation-seed` 和 `--max-fixations`。`--seed`控制bootstrap，模拟文件由后三项确定，默认stochastic、seed1234、上限30。绘图脚本支持 `--input-dir`、`--output-dir` 和 `--min-count`。

数据默认保存于 `data/bayesian_dynamic_decision/{dataset}/observable/`：

- `states.csv`：双方每个实际状态，包含风险集、访问历史和下一眼事件。
- `trials.csv`：重算的收益、gap、regret和左右注视差。
- `curves.csv`、`support.csv`：估计、区间、样本保留数及共同支持单元/权重。
- `metadata.csv`、`observable_metrics.joblib`：运行口径及上述各表的合集。

图片默认保存于 `figures/bayesian_dynamic_decision/{dataset}/`，客观部分为`3.1_stopping.png`、`3.2_reward_guided_search.png`、`3.3_choice.png`。跨条件综合图和表分别在两类正式根目录的`summary/`下。
