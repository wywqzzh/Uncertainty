# 图 4　价值和不确定性如何引导探索方向？

## 正文

- [a　兄弟节点之间的注视方向](../../figures/paper/figure4/a_sibling_comparison.png)。上下两行分别为 Xixi、Yaya。左两列按实际奖励差与访问状态分组，右两列按模型推断的期望奖励差与熵差分组。每组并列展示真实行为和闭环模拟。分析合并四个 Mask 验证条件，仅纳入从父节点直接进入第二层或第三层子节点的转移。局部左右以从上一级走向父节点的方向为准。点为分箱比例，误差条为按 session 重采样的 95% 区间，曲线由未分箱的差值拟合。真实与模拟各自使用当时的注视历史。
- [b　真实行为回归](../../figures/paper/figure4/b_sibling_probit.png)。两只猴子共用坐标轴，展示实际奖励差和未访问指标差的标准化 Probit 系数及 95% 置信区间。[回归方法](sibling_regression.md)
- [c　探索权重](../../figures/paper/figure4/c_sibling_weights.png)。上排为价值，下排为熵。三列分别对应 No mask、c = 1 和三个低 contrast 的联合拟合。L1 ← L3 表示第三层输入对第一层兄弟节点相对注视倾向的影响。横线连接零与点估计。[计算方法](sibling_weights.md)

## 补充图

[分层奖励引导](../../figures/paper/figure4/supp/by_level.png) 对比真实和模拟中下一眼选择较高奖励子节点的比例。左列在第一层分叉处比较第二层节点，要求后代尚未直接访问，并匹配两侧最高叶奖励。右列在第二层分叉处比较两个尚未直接访问的叶节点。匹配后不足 20 个真实事件时留空。误差条为配对 bootstrap 的逐点 95% 区间。

## 重绘

在项目根目录运行 `PYTHONPATH=src:. python -m paper.figure4.panels`。该入口只读取现有统计表，输出三个正文 PNG 和一个补充 PNG。正文统计表沿用 [sibling_choice](../../data/paper/figure4/drafts/sibling_choice/) 的保存路径，补充图读取 [estimates.csv](../../data/paper/figure4/estimates.csv)。可用 `--tables` 和 `--output` 指定输入与输出目录。
