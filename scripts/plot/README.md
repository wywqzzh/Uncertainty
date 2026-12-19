# 论文绘图

在项目根目录使用 BayesianBrain 环境。绘图只读取已保存的统计表、固定任务几何和样式。数据缺失时按[分析说明](../analysis/README.md)单独准备，绘图不会调用分析、回放模型或重新评估测试集。

```bash
export PYTHONPATH=src:. MPLBACKEND=Agg
# 在临时目录预览单幅图，包含合图和对应补充图
export UNCERTAINTY_PAPER_FIGURES="$(mktemp -d)"
python -m scripts.plot 3
# 重绘全部并生成 figures_1-5.pdf
python -m scripts.plot
# 仅从已生成的面板 PDF 重新拼版
python -m scripts.plot.assemble
```

默认读取 `data/paper/figureN/`，写入 `figures/paper/figureN/`。用 `UNCERTAINTY_PAPER_DATA` 指定其他输入目录，用 `UNCERTAINTY_PAPER_FIGURES` 指定输出目录。只重绘一幅图不会改写合订本。更新正式图前确认输出位置，幻灯片继续引用相同文件名。

| 图号 | 面板与入口 |
|---|---|
| [1](figure1/) | a 任务结构、b 流程、c–d 行为表现、e 分叉选择，补充图放在 supp |
| [2](figure2/) | panels 读取观测曲线、示例信念和冻结预测，绘制 a–d |
| [3](figure3/) | panels 统一绘制 a–c 模型比较、d–g 模拟对照和补充图 |
| [4](figure4/) | panels 绘制分箱曲线、回归系数、敏感度与跨阶段比较 |
| [5](figure5/) | a、b、d 共用停止回归图，c 为消融，e、f 为后续搜索，supp 包含 CPD 与无 STOP 监督的验证 |

独立实验的诊断图不计入论文合订本。其目录由 `UNCERTAINTY_STOP_DATA` 和 `UNCERTAINTY_STOP_FIGURES` 指定，命令见[补充实验](../analysis/figure5/supp/without_stop_loss/README.md)。
