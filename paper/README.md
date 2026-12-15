# 新论文图

每张图按编号组织代码、统计表和输出图片。当前图稿包括[图 1 的行为问题与布局](figure1/README.md)和[图 2 的信念引导搜索模型](figure2/caption.md)。[早期故事大纲](story.md)保留原先的顺序，当前版本把模型介绍提前到图 2。

| 位置 | 用途 |
|---|---|
| `paper/figure1/` | 图的设计、分析和绘图代码 |
| `data/paper/figure1/` | 从正式数据生成的统计表、样本量与来源记录 |
| `figures/paper/figure1/` | 正式 panel a–e，每张保留 PNG、PDF 和 SVG |
| `paper/figure2/` | 模型回放、验证统计、绘图代码与英文图注 |
| `data/paper/figure2/` | 观测曲线、示例信念、决策概率和验证准确率 |
| `figures/paper/figure2/` | [图 2 合图](../figures/paper/figure2/figure2.pdf)和 a–d 单图，各有 PNG、PDF 和 SVG |
| 各目录下的 `supp/` | 补充图代码、统计表和 PNG 图片 |

真实行为来自 [任务数据](../docs/task.md)。后续模型分析使用 [正式拟合](../data/fits/README.md) 与 [验证集模拟](../data/simulation/README.md)。旧论文的代码和产物保留在本地 `bak/`。
