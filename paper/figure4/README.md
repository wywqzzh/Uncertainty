# 图 4　价值和不确定性如何引导探索与选择？

[完整合图](../../figures/paper/figure4/figure4.pdf) · [双页版](../../figures/paper/figure4/figure4_print.pdf)

## 正文

图中 Monkey 表示真实行为，Belief 表示主模型在相同任务上的单次闭环模拟。a、d 的曲线为分组 Probit 拟合。a 按是否访问区分节点，d 按累计访问次数比较节点。b、e、f 使用二选一 Softmax 回归。e、f 的青绿色和紫色分别表示探索与选择，灰色表示选择系数减去探索系数。

- [a　兄弟节点之间的注视方向](../../figures/paper/figure4/a_sibling_comparison.png)。上下两行分别为 Xixi、Yaya。左两列按实际奖励差与访问状态分组，右两列按模型推断的期望奖励差与熵差分组。每组并列展示真实行为和闭环模拟。分析合并四个 Mask 条件下的全部试次，仅纳入从父节点直接进入第二层或第三层子节点的转移。局部左右以从上一级走向父节点的方向为准。点为分箱比例，误差条为按 session 重采样的 95% 区间，曲线由未分箱的差值拟合。真实与模拟各自使用当时的注视历史。
- [b　真实行为回归](../../figures/paper/figure4/b_behavior_softmax.png)。上排为 Xixi，下排为 Yaya。三列依次为即时奖励差、较少访问和下游奖励差。沿用 e 的回归和标准化尺度，分别对 c = 1 和三个低对比度合并组拟合，仅展示探索阶段系数及按场次聚类的 95% 置信区间。三列横轴范围不同。[回归方法](sibling_regression.md)
- [c　注视敏感度](../../figures/paper/figure4/c_sibling_weights.png)。左侧为[价值敏感度](../../figures/paper/figure4/c_value_weights.png)，右侧为[不确定性敏感度](../../figures/paper/figure4/c_entropy_weights.png)。每组上排为 Xixi，下排为 Yaya，两列分别为 c = 1 和三个低对比度的联合拟合。矩阵的行表示注视目标层，列表示信息来源层。两组共用 −8 到 +8 的对称色标，蓝色为负，白色为零，红色为正。[计算方法](sibling_weights.md)
- [d　最终路径的分支选择](../../figures/paper/figure4/d_choice_comparison.png)。布局与 a 一致。每条最终路径提供第二层和第三层两个分叉，纵轴为选择局部左侧的概率。左两列比较停止时左右子节点的累计直接注视次数，两侧都看过时也可以有次数差。右两列按停止时的期望奖励差和归一化熵差分组，熵差绝对值不超过 0.02 视为相近。真实和模拟分别使用各自的完整注视历史和最终路径。34,107 个 Mask 试次提供 68,214 个真实分叉。每个任务固定使用第一条闭环模拟轨迹，共提供 68,214 个模拟分叉，按原始记录场次整体重采样。横轴的分箱中心与 a 对齐。
- [e　猴子行为](../../figures/paper/figure4/e_behavior.png) 与 [f　模拟行为](../../figures/paper/figure4/f_simulation.png)。[合图](../../figures/paper/figure4/ef_density.png)展示两个阶段的行为 Softmax 系数和选择减探索的差值。真实与模拟各使用 34,107 个 Mask 任务，分别有 95,286 和 91,692 次向下探索。每个任务均提供两次最终分叉选择。

### 跨阶段回归

每只猴子的真实行为与模拟行为各拟合一次二选一 Softmax。以选择局部左侧为正，奖励差为左减右，访问次数差为右减左，后者为正表示左侧看得更少。探索只计下一眼发生前的访问，选择使用停止时的全部访问。另控制两侧下游最高叶奖励之差，叶节点的下游差为零。每个父节点与条件组合有独立截距，全部系数和截距均允许随阶段变化。

每只猴子以真实行为的两个阶段合并计算均值和标准差，同一尺度应用于模拟行为。曲线用按原始场次聚类的标准误作 t 近似，阴影为逐项 95% 置信区间。星号检验选择减探索，两只猴子、两种来源和两个指标共八项检验统一做 Holm 校正。星号不代表猴子与模型之间的差异。[分叉计数](../../data/paper/figure4/softmax/counts.csv) · [系数与区间](../../data/paper/figure4/softmax/coefficients.csv)

## 补充图

[图 4d 细分版](../../figures/paper/figure4/supp/d_choice_width1.png) · [PDF](../../figures/paper/figure4/supp/d_choice_width1.pdf) · [分组计数和区间](../../data/paper/figure4/supp/d_choice_width1.csv)

横轴从 −5 到 5，每分一组，保留原始分叉及访问次数、熵差分类。实际奖励差按整数分组，期望奖励差按最近整数分组，恰好在半分处取偶数。空心点表示少于 20 个分叉，空组不画点。仅一个场次或观测比例为 0 或 1 的组不画误差条。曲线沿用正文基于未分箱差值拟合的 Probit 系数。按正文规则合并两端后，逐组核对分叉数与选择左侧的次数。

[分层奖励引导](../../figures/paper/figure4/supp/by_level.png) 对比真实和模拟中下一眼选择较高奖励子节点的比例。左列在第一层分叉处比较第二层节点，要求后代尚未直接访问，并匹配两侧最高叶奖励。右列在第二层分叉处比较两个尚未直接访问的叶节点。匹配后不足 20 个真实事件时留空。误差条为配对 bootstrap 的逐点 95% 区间。

## 重绘

在项目根目录运行 `PYTHONPATH=src:. python -m scripts.figure4.panels`，从[已有统计表](../../data/paper/figure4/)绘制六个正文面板和补充图。真实行为的[跨阶段分叉表](../../data/paper/figure4/phases/)供图 4d 和正文中间箱统计使用。需要更新统计时，按下列顺序运行。输入为已有轨迹和冻结的主模型。

```bash
export PYTHONPATH=src:.
python -m scripts.figure4.phase_comparison
python -m scripts.figure4.sibling_simulation
python -m scripts.figure4.terminal_choice --device cpu
python -m scripts.figure4.supp.choice_bins
python -m scripts.figure4.stage_behavior
python -m scripts.figure4.sibling_regression
python -m scripts.figure4.search
python -m scripts.figure4.panels
python -c 'from scripts.assemble import compose_figure4, assemble_album; compose_figure4(); assemble_album()'
```
