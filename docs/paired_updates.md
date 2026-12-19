# 采样更新和期望更新的配对实验

比较同一眼动、停止和选择策略下两种贝叶斯更新方法。Xixi 使用 Xixi5 和 BHV，Yaya 使用 Yaya20 和 MVB。每只猴子的 No mask、contrast 1 分别拟合，0.25、0.125、0.0625 一起拟合。每个设置在每只猴子上保存三份权重。两组模型都用单位损失权重，各有 6 份拟合。

## 验证入口

[实验表](../configs/experiments/registry.yaml)中，模型 12 从 `exploration/paired_belief_updates_unit/sampled_depth/` 读取，模型 15 从 `data/fits/belief_search/` 读取。两个模型分别根据各自的验证集综合分数选择最优轮次。

```bash
python scripts/run.py --model-id 12 --dry-run
python scripts/verify.py --model-id 12 15
python scripts/verify.py --model-id 12 15 --replay
```

完整回放按原设备核对模型 12 的逐项预测与模拟，以及模型 15 的正式验证预测和 Tree＋History 的配对事件数。训练协议见[初值和配置](../src/uncertainty/experiments/paired.py)和[训练入口](../src/uncertainty/training/paired.py)。

## 观测和记忆

每个节点的信念为 6 类分布。中心观察后的状态记作 t=0，之后每次有效注视递增 1。有效位置为 1 到 14。初始均匀分布为 U，记忆保持率为 r，更新前先取 b⁻ = r b + (1−r) U。D 为任务几何中的最远距离。给定真实节点值 v，观测到 o 的概率为

\[
 w_c(d)=(1-d/D)^{\gamma_c},\qquad Q_c(o\mid v,d)=(1-w_c)/6+w_c\mathbf1[o=v].
\]

全部条件固定 q_near=1、a_far=0。最远距离的正确概率为 1/6。图中 q(1) 表示相距一条树边时观测正确的概率。对每个可能的 o，后验为
\(b^o(v)\propto b^-(v)Q_c(o\mid v,d)\)。

- **采样更新**。训练时每个 trial 使用 8 条独立的感知历史。每条历史在每一眼对每个节点抽取一个 o，继承本条历史的后验。每个 epoch 重新抽样。离散抽样的梯度使用得分函数估计和排除本条历史的基线。
- **期望更新**。每一步对六个后验按 \(Q_c(o\mid v_{true},d)\) 加权得到一个后验向量，传给下一步。先平均后验，再计算熵。该方法不对随机历史的行为概率取平均。

## 共同的决策读出

节点和路径熵分别除以 log(6) 和 log(16)。路径分布由同一路径三个节点的分布卷积得到。注视策略为 14 个节点均值 (μ−3.5)/2.5、14 个节点熵、15 维当前位置 one-hot 输入的无偏置线性层和 softmax。路径 \(p=(j_1,j_2,j_3)\) 的选择得分为
\[
S_p=\sum_{d=1}^3\left[\alpha_d\frac{\mu_{j_d}-3.5}{2.5}-\lambda_d H_{j_d}\right].
\]
每层共享一对正权重，八条路径的得分经 softmax 得到选择概率。停止概率为

\[
 h_t=\sigma\left(b_c+\eta_{N,c}\left[\sum_j\pi_t(j)(1-H_{t,j})-.5\right]
 +\eta_{P,c}\left[1-\min_p H_{t,p}-.5\right]+\beta_c t\right).
\]

π 为预测的注视策略。两项确定性系数为正，时间斜率 β 下限为 0.000001。三个低 contrast 各自使用一套 γ 和四项 STOP 参数，记忆、眼动和选择参数共享。独立组 614 个参数，联合组 624 个。

## 拟合和验证

每条历史的初始权重相同。每一步先混合停止概率。若行为为继续，则按各历史的继续概率更新权重，再混合注视概率，并按实际注视的概率推进权重。终点先按停止概率更新权重，再混合路径概率。以下 h、π、P 均为如此得到的条件概率。对长度 T、选择 y 的 trial，训练损失为

\[
 -\sum_{t<T}\left[\log(1-h_t)+\log\pi_t(i_{t+1})/\bar T_{train,c}\right]
 -\log h_T-\log P(y\mid\mathrm{STOP},T).
\]

零次注视只计终点两项。忽略 padding。每个条件每步 128 条，条件等权，按最大训练集计算每轮步数。Adam 学习率 0.001，梯度范数上限 5，seed 1234，训练 1000 轮。第 1 轮、之后每 5 轮以注视 NLL/事件、停止时刻 NLL/trial 和选择 NLL/trial 的和选最小值，条件等权。采样模型选轮使用固定 64 条历史，最终验证使用两个独立随机种子各 1024 条历史，合并后再条件化。两次评估的分数可能有差异。

历史验证集闭环模拟只提供每个验证 trial 的奖励布局。每个布局模拟 128 次，每次按模型生成一条历史，先判断停止，再决定下一眼或选择路径。到第 30 次注视仍未停止时标为截断，计数为 30。注视次数分布的总变差距离为真实与模拟各次数概率之差的绝对值之和的一半。均值汇总对五个条件等权。
