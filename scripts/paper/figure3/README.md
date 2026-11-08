# Fig.3：Non-DDM与DDM的条件预测

当前论文只显示Non-DDM与DDM。DDM使用joint F8-8有遗忘checkpoint，记忆保持率r由原训练学习；不固定r、不重新拟合。不再显示无遗忘DDM。
Non-DDM仍为原1339参数、每条件独立拟合的模型，不新增遗忘参数或改变参数含义。

## Panels

| Panel | 当前布局与内容 |
|---|---|
| a | 1×2，Xixi/Yaya；两模型叠加，预测第1–10次注视Top1 |
| b | 一个轴，两猴、两模型的整体STOP/continue准确率 |
| c | 一个轴，两猴、两模型对实际路径选择的Top1预测 |
| d | 2×1，Xixi/Yaya；两模型叠加相对TRAIN一阶转移模型的注视准确率增益，次数2–10 |
| e | 2×1，Xixi/Yaya；两模型的五条件观测函数叠加 |

Non-DDM接替原无遗忘DDM的实线、实心样式；DDM使用虚线、空心样式。图例只写Non-DDM与DDM。灰/蓝/绿/橙/紫为No mask/1/0.25/0.125/0.0625，圆/方为Xixi/Yaya。图例在轴内，panel字母后无标题。主图183×220mm。

## 统计口径

相同7,545个TEST任务；真实历史条件预测，不是自由生成。每步至少20个任务，padding不计，整体STOP分母为所有有效state数。选择目标是猴子实际选择，与图4奖励质量不同。0.5停止阈值不调整。
增益先在相同任务/次数上计算命中之差，再对差值bootstrap，不能相减独立区间。第一眼不进入增益，一阶模型不预测STOP/choice。
均值和已有2,000次session/task聚类95%区间保持原样；观测函数是参数点估计。Non-DDM独立条件拟合与DDM跨条件共享不是纯扩散机制消融。
原CSV仍保留历史模型的数值，绘图只选择明确模型键；不得通过修改标签复用其他模型曲线。补充loss和trial示例同样只显示两模型，架构/共享示意仅说明DDM。

## 运行与输出

```bash
PYTHONPATH=src:. python scripts/paper/figure3/plot.py
```

只读`data/paper/figure3/`已有分析，不重新训练、回放或生成模拟。
主图`figures/paper/figure3/figure3_model_and_prediction.*`；单独panel在`panels/`，补图在`supplementary/`。图注及manifest与当前布局同步。
