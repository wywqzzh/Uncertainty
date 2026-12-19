# 图 4b　视觉条件与探索阶段的分支偏好

[正式图](../../figures/paper/figure4/b_behavior_softmax.png) · [系数与置信区间](../../data/paper/figure4/regression/coefficients.csv)

## 数据与分组

与图 4e 使用同一批真实 Mask 任务、同一套事件定义和二选一 Softmax 回归。对每只猴子分两组拟合，图上仅展示探索阶段的系数。每次从父节点直接注视任一子节点计一次，包含第一层到第二层、第二层到第三层的转移。

| 猴子 | c = 1 | 低对比度（0.25、0.125、0.0625 合并） |
|---|---:|---:|
| Xixi | 10,813 | 37,777 |
| Yaya | 10,602 | 36,094 |

## 回归

对每组的探索和选择阶段同时建模。所有截距和斜率都与阶段交互，允许两阶段分别估计。给定下一眼进入两个子节点之一，探索阶段的方程为

\[
\log\frac{P(L)}{P(R)}
= b_{p,c}+\beta_V Z(\Delta r)+\beta_N Z(\Delta N)+\beta_D Z(\Delta D).
\]

- Reward 为左减右的实际奖励差。
- Less visited 为右减左的直接访问次数差，只计到本次转移发生之前。正系数表示下一眼偏向此前较少访问的一侧。
- Downstream reward 为左侧候选节点的最高孩子奖励减去右侧候选节点的最高孩子奖励。比较第二层节点时使用各自的第三层孩子。比较第三层节点时原始差为零。这一项的斜率由比较第二层节点的事件识别。
- 每个父节点与对比度组合有独立截距。与图 4e 一致，按猴子汇集四个 Mask 条件、两个阶段的真实事件计算各变量的均值和总体标准差，两组使用相同尺度。

误差条为按记录场次聚类的双侧 95% 置信区间，采用自由度为场次数减一的 t 分位数。三列横轴刻度不同。区间用于描述各组系数，组间差异需另行检验。

## 重绘

在项目根目录运行 `PYTHONPATH=src:. python -m scripts.figure4.sibling_regression`。脚本按数据集和阶段核对图 4e 的事件数及向左次数。仅重绘时运行 `PYTHONPATH=src:. python -c "from scripts.figure4.sibling_regression import render; render()"`。
