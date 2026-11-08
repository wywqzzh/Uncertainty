# Fig.4：真实行为与两种完整自由agent

只比较真实、Non-DDM与DDM。DDM为原有遗忘joint F8-8，r保留训练值；不画单独无遗忘版本。Non-DDM使用原每条件独立拟合的1339参数基准。
每个agent仅给定任务奖励，自行生成首眼、后续注视、STOP和choice，不提供真实注视、T或choice。配对任务为同一批7,545个TEST trial。
复用Non-DDM的seed1234及DDM的三个seed1234–1236；重复先在任务内平均，不增加独立任务数。

| Panel | 内容 |
|---|---|
| a | 2×5注视次数PMF：猴子行，五条件列；包含零次、尾部和截断 |
| b | 两猴各一个轴，各source自身T≥k风险集中的节点覆盖数 |
| c | 2×3，六奖励水平下的根下钻、中层下钻、跨侧 |
| d | 两猴各一个轴，已完整访问路径的最高实际奖励与自主STOP概率 |
| e | 两猴各一个轴，五条件的Top1/Top2奖励质量叠加 |

Non-DDM为实线，DDM为虚线，真实为散点。图例统一Non-DDM/DDM，不以记忆模式命名。条件色和猴子点形沿用图1–3。e用深/浅灰区分Top1/Top2，横轴已表示条件，不再重复配色。

## 保持原有统计

不修改参数、模拟、TEST划分、原CSV及其区间。c/d继续使用原较大比较的共同支持和真实目标权重；隐藏模型不重新定义支持。每点至少20任务，不填补缺失。完整路径指三个节点均曾访问，不要求相邻。强制截断不算自主STOP，但其次数及choice保留。
Top1包括所有并列最优，Top2为奖励不低于第二大值，包含Top1及并列。它们不是预测猴子选择的准确率。
区间仍为已有配对session/task bootstrap。奖励残差补图只展示两模型，星号保留原537项Holm家族的校正结果，不因删线而缩小检验家族。星号检验真实−模型是否为0，不检验模型间差异。

```bash
PYTHONPATH=src:. python scripts/paper/figure4/plot.py
PYTHONPATH=src:. python scripts/paper/figure4/plot.py --reward-residuals-only
```

仅读已有`data/paper/figure4/freerun_*.csv`。主图`figures/paper/figure4/figure4_generative_behavior.*`；独立panels、残差补图、图注及manifest同步更新。原数值表保留，不重新拟合或模拟。
