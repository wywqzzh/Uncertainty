# 机制比较：客观行为与模型内部状态

结果统一放在 `exploration/bayesian_dynamic_decision/mechanism_comparison/`，只保留两个并列部分：

```text
mechanism_comparison/
  README.md
  observable/                 客观行为指标，不调用模型 belief 或读出
    all/{data,figs}/<dataset>/
  model_based/                由拟合模型回放两类历史得到的指标
    all/{data,figs}/<dataset>/
```

每个数据集单独比较真实与 stochastic 模拟，只保留全部合法配对 trial 的 all 结果，含训练数据，属于描述性比较。拟合本身的训练、验证和测试划分不变。两部分的 trial_uid、合法选择筛选和任务设置一致。模型侧真实 belief 并非直接测量值，也由同一套拟合参数推断，因此不能单独作为内部机制已被验证的证据。

## 客观部分：三张图、五组指标

1. `1_stopping.png`：注视次数完整分布、完整注视路径奖励条件下的停止率。
2. `2_reward_guided_search.png`：按节点深度区分的奖励引导下钻和换侧。
3. `3_choice.png`：真实收益差与最优选择率、全程注视差与最终选择的耦合。

另有 `observable/all/figs/0_contrast_summary.png`：两行分别为两只猴子，两列比较真实与模拟的收益排名 top-1/top-2 和平均注视次数随 contrast 的变化。仅使用八份 mask 数据，不合并 Xixi15/Yaya20。

客观指标的分母、奖励匹配、等距分箱、停止上限和区间定义见[可观察行为比较](observable_behavior_metrics.md)。这部分保留现有计算及图片。

## 模型部分：四张图

### 1. Belief dynamics：`1_belief_dynamics.png`

左图为中心观察之后的累计节点熵减少量，右图为每次注视产生的熵变化：

\[
H_t=-\sum_{j=1}^{14}\sum_{v=1}^{6}b_{t,j}(v)\log b_{t,j}(v),\qquad
I_t=\frac{H_0-H_t}{14\log6},\qquad
\Delta I_t=I_t-I_{t-1}.
\]

横轴为已完成注视次数；t=0 已包含中心观察，单步变化在 t=0 未定义。它检验两类搜索历史在同一 belief 模型下是否产生类似的后验熵变化。单次更新的熵不保证下降，负变化保留。这不是猴子实际获得信息量的直接测量。

### 2. Relative path value：`2_relative_path_value.png`

以各来源最终选择的路径 y 作事后对齐：

\[
\mu_{t,p}=\sum_{j\in p}\sum_{v=1}^{6}v\,b_{t,j}(v),\qquad
D_{t,y}=\mu_{t,y}-\max_{q\ne y}\mu_{t,q}.
\]

左图按注视次数 t 对齐，右图按距保存终点的次数 t−T 对齐。零表示所选路径与最强竞争路径的后验均值相等。它描述最终选择是否逐渐获得价值支持；不是当前拟合的 choice logit，也不是 DDM 累积器。最终选择只用于统计对齐，不进入 belief 更新或预测输入。

### 3. Stop decomposition：`3_stop_decomposition.png`

STOP log-odds 精确分解为：

\[
z_t=\log\frac{P(\mathrm{stop}\mid b_t,t)}{P(\mathrm{continue}\mid b_t,t)}
=g_t+u(b_t),\qquad
u(b_t)=a_{\mathrm{stop}}(b_t)-a_{\mathrm{continue}}(b_t).
\]

左图按 t、右图按 t−T 对齐。颜色区分真实/模拟历史，线型区分总量、时间基线和 belief 项。该图用于判断模型是否主要靠时间项、belief 项如何变化；固定 t 的时间项在双方相等是定义决定的，不能当作独立拟合成功。

三条曲线均为实际到达对应位置的 trial 的平均值，且满足平均总 log-odds = 平均时间项 + 平均 belief 项。平均的是每个 trial 的 STOP 与 CONTINUE logit 之差，不是先平均停止概率再取 logit。零线对应单 trial 停止概率为 0.5，不表示平均停止概率必然为 0.5。

随机停止不要求 z_t≥0。模拟达到 max_fixations 的终点仍保留，图下注明数量，不将其解释为自主越界停止。

### 4. Conditional STOP diagnostics：`4_conditional_stop_diagnostics.png`

在相同已完成注视次数 t 下，将实际停止的 trial（T=t）和继续的 trial（T>t）分开：

\[
m_{\mathrm{stop}}(t)=\mathbb E[u(b_t)\mid T=t],\qquad
m_{\mathrm{continue}}(t)=\mathbb E[u(b_t)\mid T>t].
\]

左、中图分别展示真实与模拟历史的两组平均 belief 项，实线为停止、虚线为继续；下方显示各组 trial 数。两图使用相同纵轴范围。同一 t 的时间基线相同，因此该比较直接检验 belief 是否提供时间以外的区分信息。分组只用于事后诊断，不作为模型输入。

右图显示逐 t 的 AUC：随机抽取一个停止 trial 和一个继续 trial，停止 trial 的 belief 分数更高的概率，相同分数计 0.5：

\[
\operatorname{AUC}(t)=P(U_{\mathrm{stop}}>U_{\mathrm{continue}})
+\tfrac12P(U_{\mathrm{stop}}=U_{\mathrm{continue}}).
\]

不跨时间点合并 AUC；0.5 为机会水平，AUC 不是分类准确率。均值各组至少 n=20 才显示，AUC 要求两组分别达到此人数；右图下方显示较小组人数。缺少任一类时，AUC 和两组均值差保留为缺失值，不填成零。

本图两类历史均仅使用 t<max_fixations 的状态，避免将模拟上限的强制终点当作自主停止。区间使用全部配对 session 的共同 bootstrap 抽样；均值区间要求该组至少两个 session，AUC/均值差区间要求两组合计至少两个 session。bootstrap 重复缺少某组时，不用于该重复的两组比较。每个数据集的均值、差值、人数和 AUC 保存于 `stop_diagnostics.csv`，并收入 `mechanism_metrics.joblib`。

本图仍使用 all 的合法配对 trial，含训练数据，属于描述性诊断；模拟组的可分性也不能作为独立的机制验证。

## 样本量和区间

逐 state 表只包含 t=0..T，不包含 padding。每个位置使用实际到达该位置的 trial，按 trial 加权求均值；真实和模拟使用相同的 session 重采样，seed=1234，默认1000次，给出逐点95% percentile区间。少于两个 session 不显示区间，默认 n<20 不显示估计，但下方样本量和完整数值仍保留。

不同位置的 trial 组成不同，不能把汇总曲线解释为一条个体累积轨迹；两部分的区间均不包含重拟合或多次模拟带来的变异。

## 清理与保留

模型侧删除总体均值柱状图、重复的注视次数分布、原始转移矩阵、混合特征图和单 trial 示例。前三类客观内容由 observable 负责；混合特征均值及挑选示例不再作为主要机制证据。模型侧保存 trajectories、trajectory_summary、stop_diagnostics、metadata 四张表及其 joblib 合集。原根目录的 data/ 和 figs/ 清理，不保留两份输出。

## 单独运行

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/compute.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/observable.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot_observable.py
```

完整 run.py 仅生成两部分的 all 结果，不改变模型设置、不重新定义训练或模拟。
