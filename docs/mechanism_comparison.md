# 机制比较：客观行为与模型内部状态

当前唯一基准为43→14注视、28→8选择、28→16（tanh）→2停止，共1339参数，使用真实BHV布局。十份数据分别计算同一套指标，不混入旧结构或旧几何结果。

分析数据统一放在 `data/bayesian_dynamic_decision/<dataset>/`，图片与该数据集的预测图放在同一个 `figures/bayesian_dynamic_decision/<dataset>/` 文件夹：

```text
data/bayesian_dynamic_decision/<dataset>/
  observable/                           # 客观指标
  model_based/                          # 模型内部指标
figures/bayesian_dynamic_decision/<dataset>/
  3.1_stopping.png
  3.2_reward_guided_search.png
  3.3_choice.png
  4.1_belief_diagnostics.png             # 测试集belief诊断
  4.2_belief_dynamics.png
  4.4_stop_evidence.png
  4.5_conditional_stop_diagnostics.png
  4.6_single_trial_stop_evidence.png
```

每个数据集单独比较真实与stochastic模拟，只保留全部合法配对trial的all结果，含训练数据，属于描述性比较。拟合的训练、验证、测试划分不变。两部分的trial_uid、合法选择筛选和任务设置一致；原始和processed数据不改。

## 客观部分：三张图

这些指标直接使用任务奖励、注视序列和实际路径选择，不读取模型belief：

1. `3.1_stopping.png`：注视次数完整分布、完整注视路径奖励条件下的停止率。
2. `3.2_reward_guided_search.png`：按节点深度区分的奖励引导下钻和换侧。
3. `3.3_choice.png`：真实收益差与最优选择率、全程注视差与最终选择的耦合。

另有 `figures/bayesian_dynamic_decision/summary/3.1_contrast_summary.png`：三行依次为Xixi BHV、Yaya BHV、Yaya MVB，两列比较真实与模拟的收益排名top-1/top-2和平均注视次数随contrast的变化。使用三个批次共十二份mask数据，各批次独立统计，不合并Xixi5/Yaya20。分母、奖励匹配、等距分箱与截断定义见[客观行为指标](observable_behavior_metrics.md)。

## 模型部分：四张图

### 1. Belief dynamics：`4.2_belief_dynamics.png`

左图为中心观察之后的累计节点熵减少量，右图为每次注视产生的熵变化：

\[
H_t=-\sum_{j=1}^{14}\sum_{v=1}^6b_{t,j}(v)\log b_{t,j}(v),\qquad
I_t=\frac{H_0-H_t}{14\log6},\qquad \Delta I_t=I_t-I_{t-1}.
\]

横轴为已完成注视次数；t=0已包含中心观察，单步变化在t=0未定义。单次更新的熵不保证下降，负变化保留。这不是猴子实际获得信息量的直接测量。

### 2. Belief-driven STOP：`4.4_stop_evidence.png`

STOP只读取28维节点统计，不读取时间：

\[
a_t=W_2\tanh(W_1[\mu_t,\nu_t]+b_1),\qquad
z_t=a_{t,\mathrm{stop}}-a_{t,\mathrm{continue}},\qquad h_t=\sigma(z_t).
\]

上排为绝对STOP log-odds，下排为每一眼更新的贡献：

\[
\Delta z_t=z_t-z_{t-1},\qquad z_t-z_0=\sum_{k=1}^t\Delta z_k.
\]

左右分别按t、t−T对齐。上排零对应单个state的停止概率0.5；下排大于零表示该次belief更新提高停止倾向，小于零表示降低。所有变化均来自belief；没有时间分解、参考prior归零或额外累积器。t=0增量未定义；零注视trial保留其中心state，但不产生注视增量。

曲线为实际到达相应位置的trial的log-odds或增量均值，不是先平均概率再取logit。平均log-odds为零不保证平均停止概率为0.5。终点对齐是事后诊断，平均曲线也不保证单个trial单调。随机停止不要求z≥0；保存的上限终点不解释为自主停止。

### 3. Conditional STOP diagnostics：`4.5_conditional_stop_diagnostics.png`

在相同已完成注视次数t下，将停止trial（T=t）和继续trial（T>t）分开：

\[
m_{\mathrm{stop}}(t)=E[z_t\mid T=t],\qquad
m_{\mathrm{continue}}(t)=E[z_t\mid T>t].
\]

左、中图分别为真实和模拟历史的两组平均STOP log-odds及人数。它检验相同注视次数下belief是否提供停止/继续的区分信息；分组标签不作为网络输入。

右图为逐t的AUC：

\[
\mathrm{AUC}(t)=P(Z_{\mathrm{stop}}>Z_{\mathrm{continue}})+\tfrac12P(Z_{\mathrm{stop}}=Z_{\mathrm{continue}}).
\]

0.5为机会水平；AUC不是预测准确率，不跨t混合计算。均值各组至少n=20才显示，AUC要求两组分别达到此人数。缺少任一类时，AUC和两组均值差保留缺失值，不填零。两类历史均只使用t<max_fixations的state，避免将强制上限终点当成自主停止。

### 4. Single-trial STOP trajectories：`4.6_single_trial_stop_evidence.png`

按真实注视次数排序并将合法配对trial分成三个等人数段，每段用固定seed1234随机选两例，不根据STOP分数、是否单调或预测是否正确筛选。六个子图分别显示同一个任务下真实与模拟眼动历史对应的逐步STOP log-odds；各图共享坐标范围。标题提供session、trial_uid和两种历史的长度，放大标记表示保存的终点，模拟在上限处的终点可能是强制截断。样本不足时每段显示所有可用trial。

横轴为已完成注视次数，t=0已完成中心观察；纵轴与4.4上排相同，为绝对STOP log-odds。零表示单个state的停止概率0.5，真实或随机停止不要求跨过零。此图不平滑、不平均、不再对log-odds求累积和；它展示belief更新如何改变单trial的停止倾向，不代表额外的DDM累积器。CLI的`--example-seed`可更换抽样，图上记录实际seed。

### 跨条件的平均STOP轨迹

`summary/4.1_mean_stop_evidence.png`采用三行三列排布：列依次为Xixi、Yaya MVB、Yaya BHV，第一行为真实与模拟叠加，第二行仅真实，第三行仅模拟，共用坐标范围和图例。各列显示五个条件：参考数据及c=1、0.25、0.125、0.0625。颜色区分条件，实线表示真实历史，虚线表示模拟历史，第一行每列共十条平均轨迹，第二、三行每列各五条。Xixi参考为Xixi5，两组Yaya共享Yaya20参考，参考数据不指定为某个mask contrast。

纵轴与4.4左上一致，为每个已完成注视次数下所有实际到达该步的trial的STOP log-odds均值，不是平均概率的logit。n<20的均值不显示，样本量可在各数据集的4.4查看；为避免十条曲线的区间互相遮挡，此综合图不画置信区间，各数据集的4.4仍保留区间。

## 数据、样本量和区间

逐state表只包含t=0..T，没有padding。每个位置按trial加权，真实与模拟使用相同的session重采样，seed1234，默认1000次，给出逐点95%percentile区间。少于两个session不显示均值区间，n<20不显示估计；条件比较的bootstrap若缺少某组，该重复不进入两组比较。

模型侧保存 `trajectories.csv`、`trajectory_summary.csv`、`stop_diagnostics.csv`、`metadata.csv` 及其joblib合集。STOP字段为stop_log_odds、stop_increment、stop_probability；不保留已删除时间模型的零占位列。

两类历史的belief都由同一模型推断，不能单独作为猴子内部机制已被验证的证据。不同位置的trial组成会变化；session区间不包含重拟合或多次模拟的变异。模拟侧的条件可分性也不是独立的机制验证。

## 单独运行

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/compute.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/observable.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot_observable.py
```

run.py统一生成全部数据集的预测、模拟、综合图和这两部分all机制分析。
