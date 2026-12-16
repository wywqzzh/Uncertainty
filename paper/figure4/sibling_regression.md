# Figure 4b · 兄弟节点之间的注视方向

[回归系数](../../figures/paper/figure4/b_sibling_probit.png) · [统计表](../../data/paper/figure4/drafts/sibling_choice/regression/coefficients.csv)

使用 Panel A 的四个 Mask 验证条件，合并第二层和第三层。只分析下一眼从父节点进入其直接子节点的转移，每次转移等权。左右以沿树从上一级走向该父节点时的方向定义。若连续多次注视同一父节点，来向取进入这段注视前的最近不同位置。起始位置为中心。Panel B 只展示两只猴子的真实注视行为。

对每只猴子分别拟合 Probit 回归。因变量为下一眼是否进入左子节点。两个自变量均取左减右，不分箱。

- Reward 为两个子节点实际奖励之差。
- Unvisited 为两个子节点未访问指标之差。仅左侧未访问记为 1，仅右侧未访问记为 −1，访问状态相同记为 0。

每个父节点和 contrast 的组合有独立截距，另控制上一位置是否在左子节点、是否在右子节点，以及上一位置到左、右子节点的距离差。

横轴为自变量每增加该猴子样本的一个标准差，Probit 线性预测值的变化。横线为按 session 聚类的稳健 95% 置信区间，使用自由度为 session 数减一的 t 分布。正系数分别表示更倾向于查看奖励较高或尚未访问的子节点。该分析以已经向下探索为条件，不能直接推断猴子使用了信念熵。

## 其他分析

统计表还保留模拟数据、信念回归及访问状态控制结果，不纳入 Panel B。信念回归使用后验期望奖励差和归一化节点熵差，控制分析再加入四种访问状态的分类变量，以两侧都未访问为参考。模拟使用对应猴子真实数据的标准化尺度，每个验证任务的 128 次模拟归于原 session。

统计表中 difference 为真实减模拟。按 session 对齐两次回归的影响量后相减，保留同一批任务带来的相关性。每个来源及配对差值分别进行 Holm 校正，原行为和信念回归两只猴子共 8 项，补充分析共 4 项。回归是探索性分析，反映给定已向下探索时的选择关联。访问状态与熵差高度相关，单独的正熵系数无法确定猴子是否专门利用熵指导探索。

使用 `PYTHONPATH=src:. python -m paper.figure4.sibling_regression` 重新计算并出图，依赖 Panel A 的 sources.csv 和冻结的验证数据及模拟。

仅从现有系数表重绘 Panel B 可运行 `PYTHONPATH=src:. python -c "from paper.figure4.sibling_regression import render; render()"`。
