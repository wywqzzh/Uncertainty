# 均值−路径熵选择与可接受度 STOP

本模块只保留均值−路径熵选择模型。`AcceptanceGainModel`、文件路径与已保存的
`bayesian-dynamic-decision-acceptance-choice-v1` schema、参数键保持不变。
可接受度仍用于 STOP 及假想观测规划，不再提供可接受度 choice 分支。

## 计算

节点 belief 有共享可学习遗忘率 r，真实观察包含中心及周边信息。注视读出仍为
14个均值、14个归一化节点熵、15维上一位置 one-hot，经43→14线性映射后 softmax。

每条路径的三个六类节点分布精确卷积为16类路径奖励分布 D，奖励支持为3..18：

\[
\mu_p=\sum_R R D_p(R),\qquad
H_p=-\frac{\sum_R D_p(R)\log D_p(R)}{\log16},\qquad
\pi_p=\operatorname{softmax}_p((\mu_p-\lambda_H H_p)/\tau_c).
\]

每个已知条件有一个接受阈值 A_c，平滑尺度 δ 跨条件共享：

\[
q_p=\sum_R D_p(R)\sigma((R-A_c)/\delta),\qquad
 a_p=\log q_p-\log(1-q_p).
\]

实现分别计算 q 及其补数，避免接近1时的消减误差。A_c=3+15 sigmoid(raw_A_c)，
δ=.05+softplus(raw_delta)，两者联合学习。单条件回放快照使用相应的标量 A_c。

\[
G_j=\sum_oP(o\mid b,j)\max_pq_p(b^{j,o}_{next})-\max_pq_p(b),\qquad
G=\sum_jP(\mathrm{fixation}=j\mid b)G_j,
\]
\[
C=1-\min_jH^{node}_j,\qquad
h=\sigma\{b_{stop}+\alpha\max_pa_p-\beta G+\eta(C-.5)\}.
\]

假想观测先遗忘，只更新中心节点，枚举14×6种可能观测；概率来自当前belief。
只计算24个受影响path-node槽，无采样、不读取隐藏奖励、不detach。G保留符号。
真实观测仍更新周边；节点熵除以log6。alpha、beta、eta、lambda_H、tau_c为正。
P(continue)=1-h，P(stop,choose p)=h*pi_p。没有时间项、独立STOP网络或扩散。

## 拟合和保留结果

Xixi五条件联合拟合，636参数、float64。只有gamma和A_c按条件区分，其余参数共享。
冻结合法trial随机划分；seed1234、每条件batch128、Adam .001、clip5，1000epoch、
patience1000、每5轮验证。五条件等权；loss为注视CE/(M*TRAIN平均次数)、完整停止
时刻NLL/M、choice CE/M之和，加.01*mean(gamma)。仅VALIDATION预测NLL选择epoch。

结果在`exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy/`。
最佳995轮：验证注视60.03%、整体STOP89.16%、终点STOP57.16%、choice59.18%、
预测NLL3.99848。三seed配对验证模拟次数W=.23429、TV=.08810，无截断。
TEST未打开；这是单训练seed的验证探索。未遮罩A接近18，不直接解释为心理期望奖励。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/analyze.py --validation-only --device cuda
```

`validation_simulation.py`提供已有checkpoint的配对验证模拟；`chosen_reward.py`和
`diagnose_path_stop.py`分析当前保留模型。共用分析函数继续供统一路径评分模型使用。
重画不优化参数、不改变划分；原始数据和processed数据不随模型清理修改。
