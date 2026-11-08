# Fig.6：一阶转移、Non-DDM与DDM的探索解释能力

当前主图和全部补图只比较Transition、Non-DDM、DDM与真实行为。DDM使用joint F8-8的原有遗忘拟合，r为学习结果。
Non-DDM替代原无遗忘DDM的蓝色实线，DDM保留橙色虚线；Transition灰色点线、真实黑色散点。图例不再使用记忆模式名称。

| 主panel | 横轴 | 纵轴 |
|---|---|---|
| a | 当前根节点奖励1–6 | 下一眼访问直接子节点的概率 |
| b | 当前中层节点奖励1–6 | 下一眼访问直接子节点的概率 |
| c | 当前节点奖励1–6 | 下一眼访问另一侧七节点子树的概率 |

每panel为2×5：两猴×五条件。相同真实继续探索历史上的条件预测，只比较实际有下一眼的状态，终末不伪造继续。六奖励在相同step/node/revisit/side-coverage支持内标准化，目标权重来自真实数据。原概率、支持和2,000次配对session/task bootstrap95%区间不变，每点至少20任务；缺失不填0。
Non-DDM按条件独立拟合，DDM跨条件共享，因此比较的是完整策略，不是扩散的孤立消融。

## 补充图

| 文件 | 布局/指标 |
|---|---|
| switch_by_coverage_probabilities | 2×5，相同真实state下覆盖程度与跨侧概率，三种策略叠加 |
| sequence_patterns | 2×5，六模式发生率与猴子的绝对偏差，三策略错位点区间，越小越接近 |
| search_organization_comparison | 2×4，上Transition，下Non-DDM/DDM叠加；图2b的覆盖比例差及跨侧差 |
| sequence_patterns_comparison | 3×2，Transition、Non-DDM、DDM三行；图2d六模式有符号差 |

图2b/d类补图使用真实首点和T固定的128次探索序列，不调用STOP/choice，不是完整自由agent。重复先在trial内平均，coverage残差为100*(U_real-mean(U_model))/t。跨侧残差在相同真实state计算，再按trial聚类。图6主panel同样是条件预测，与图4的完整自由模拟不同。
搜索和模式残差保留原配对trial95%t区间及全部校正决策：Transition家族分别170/60；拟合agent家族仍为原510/180，包含不再展示的历史模型。不会因删去曲线缩小家族而提高显著性。星号检验残差=0，不检验模型间差异；不显著不代表等价。
绝对模式偏差在每次配对bootstrap内先相减再取绝对值，不能先取绝对值再平均trial。其区间与上述trial-t补图不同。

```bash
PYTHONPATH=src:. python scripts/paper/figure6/plot.py
PYTHONPATH=src:. python scripts/paper/figure6/plot.py --patterns-only
```

只读`data/paper/figure6/comparison_*.csv`及图2既有统计。原数据、模型、原模拟和统计表保留不变，不训练或生成新序列。
主图`figures/paper/figure6/figure6_behavioral_explanation.*`；同名独立panels、补图、图注及manifest在相应子目录。旧论文无遗忘可视化清理，不删除模型复现记录。
