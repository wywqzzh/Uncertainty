# Uncertainty 尺度与 \(\beta_u\) 的补偿关系

## 1. 决策点上的 uncertainty contrast

对拟合 seed \(s\)，设：

- \(n=1,\ldots,N\) 表示 trial；
- \(t=1,\ldots,T_n\) 表示 trial \(n\) 中实际产生 fixation 预测的决策点；
- \(i=1,\ldots,14\) 表示候选节点；
- \(\sigma_{snti}\) 表示对应节点的 belief uncertainty。

首先计算一个决策点上 14 个节点的平均 uncertainty：

\[
\bar{\sigma}_{snt}
=
\frac{1}{14}\sum_{i=1}^{14}\sigma_{snti}.
\]

该决策点的节点间 uncertainty 方差为：

\[
R_{snt}^{2}
=
\frac{1}{14}
\sum_{i=1}^{14}
\left(\sigma_{snti}-\bar{\sigma}_{snt}\right)^2.
\]

这里的 \(R_{snt}^{2}\) 是 **14 个节点的 \(\sigma\) 值之间的方差**，不是某个节点 belief 本身的方差 \(\sigma_i^2\)。

## 2. Seed 级别的 \(C_s\)

将一个 seed 的所有有效决策点汇总：

\[
C_s
=
\sqrt{
\frac{
\displaystyle\sum_{n=1}^{N}\sum_{t=1}^{T_n}R_{snt}^{2}
}{
\displaystyle\sum_{n=1}^{N}T_n
}
}.
\]

等价地：

\[
C_s
=
\sqrt{
\frac{
\displaystyle
\sum_{n=1}^{N}\sum_{t=1}^{T_n}\sum_{i=1}^{14}
\left(\sigma_{snti}-\bar{\sigma}_{snt}\right)^2
}{
\displaystyle 14\sum_{n=1}^{N}T_n
}
}.
\]

因此，\(C_s\) 是所有预测决策点上 uncertainty contrast 的 pooled RMS。它表示：

> 在 seed \(s\) 下，一个典型决策点的 14 个候选节点通常具有多大的 uncertainty 差异。

若所有节点的 uncertainty 相同，则 \(C_s=0\)。此时 uncertainty 即使整体很大，也不能改变节点之间的相对选择。

当前统计对每个决策点等权，因此 fixation 较长的 trial 会贡献更多决策点。这与 exploration NLL 对每次 fixation 预测累加的权重一致。

## 3. 为什么 \(C_s\) 可以用于判断补偿

在当前 `raw` 模式下，uncertainty 对节点 \(i\) 的 exploration score 贡献为：

\[
S_{u,i}=\beta_u\sigma_i.
\]

softmax 不受所有节点共同增加一个常数影响，因此真正影响节点相对概率的是：

\[
S_{u,i}^{\mathrm{centered}}
=
\beta_u\left(\sigma_i-\bar{\sigma}\right).
\]

所以 uncertainty score 的典型有效尺度可以写成：

\[
E_s=|\beta_{u,s}|C_s.
\]

如果不同拟合通过 \(\beta_u\) 抵消 uncertainty 尺度变化，则 \(E_s\) 应保持稳定：

\[
|\beta_{u,s}|C_s\approx E.
\]

于是：

\[
|\beta_{u,s}|\approx\frac{E}{C_s},
\]

并且在 log-log 坐标中：

\[
\log|\beta_{u,s}|
=
\log E-\log C_s.
\]

精确尺度补偿因此具有三个特征：

1. \(C_s\) 与 \(|\beta_{u,s}|\) 呈严格反向关系；
2. log-log 回归斜率接近 \(-1\)；
3. \(E_s=|\beta_{u,s}|C_s\) 的跨 seed 变异接近 0。

Spearman 相关为 \(-1\) 只能说明完全单调反向，不能单独证明精确补偿。只有它与斜率 \(-1\)、稳定的 \(E_s\)、相近的 likelihood 和预测结果同时出现时，才构成有力的补偿证据。

当前结果见：[beta_u 与 sigma contrast 补偿图](../figures/descriptive_identifiability_expected/exploration_beta_u_sigma_contrast_compensation.png)。

## 4. 解释边界

\(C_s\) 概括的是 uncertainty 的整体节点间尺度。即使 \(E_s\) 非常稳定，也不能保证每个 trial、时间点和节点上的完整向量

\[
\beta_{u,s}\left(\sigma_{snti}-\bar{\sigma}_{snt}\right)
\]

完全一致。进一步验证需要直接比较这些完整 uncertainty-logit 向量或相应的 fixation 概率分布。
