# 研究脚本

在项目根目录使用 BayesianBrain 环境。拟合入口按模型组织，论文分析按图号组织。模型实现和训练算法在 [src/uncertainty](../src/uncertainty/)，各图的研究问题和统计口径见[论文图目录](../paper/README.md)。

## 拟合与验证

| 入口 | 用途 |
|---|---|
| [fit/formal.py](fit/formal.py) | Belief-Guided Search 与 Hybrid 的拟合及配对验证 |
| [fit/history_choice.py](fit/history_choice.py)、[fit/history_stop.py](fit/history_stop.py) | 图 3 的两个历史对照 |
| [fit/no_stop.py](fit/no_stop.py)、[fit/no_stop.sh](fit/no_stop.sh) | 图 5 去掉 STOP 损失的[补充实验](../analysis/stop_without_stop_loss/README.md)，分别用于单次和批量运行 |
| [fit/one.py](fit/one.py)、[fit/batch.py](fit/batch.py) | 单次任务入口和共用的批量调度器，按注册编号、猴子和训练组执行 |
| [run.py](run.py)、[verify.py](verify.py) | 注册模型清单、批量调度及回放校验 |

使用 `python scripts/benchmark.py --model-id 12 15 17` 比较冻结权重下的 GPU 批次耗时，包含前向、反向和学习率为零的更新。

下列命令只查看任务或验证已有拟合。

```bash
python scripts/run.py --list
python scripts/run.py --model-id 15 --dry-run
python scripts/fit/formal.py --verify-only
python scripts/fit/history_choice.py --verify-only
python scripts/fit/history_stop.py --verify-only
```

五个参考模型各有一个拟合入口，可在命令后加 `--help` 查看参数。

| 参考模型 | 入口 |
|---|---|
| 1 非 DDM | [legacy/baseline/fit.py](legacy/baseline/fit.py) |
| 2 有遗忘 F8-8 DDM | [legacy/diffusion/fit.py](legacy/diffusion/fit.py) |
| 12 K=8 采样更新 | [legacy/sampled_depth/fit.py](legacy/sampled_depth/fit.py) |
| Value STOP | [legacy/value_stop/fit.py](legacy/value_stop/fit.py) |
| Best Path STOP | [legacy/best_path_stop/fit.py](legacy/best_path_stop/fit.py) |

## 论文图

在根目录用 `python -m` 运行绘图模块，例如 `python -m scripts.figure4.panels`。下表列出正文绘图入口。默认输出到 `figures/paper/figureN/`，部分命令也会更新 `data/paper/figureN/` 中的统计表。

| 图 | 分析与绘图 | 正文模块 |
|---|---|---|
| 1 任务与行为 | [figure1](figure1/) | `scripts.figure1.panel_a`、`panel_b`、`panels_cd`、`panel_e` |
| 2 模型与预测 | [figure2](figure2/) | `scripts.figure2.panels` |
| 3 模型比较与行为复现 | [figure3](figure3/) | `scripts.figure3.panel_a`、`panel_b`、`panel_c`、`panels_dg` |
| 4 探索与选择 | [figure4](figure4/) | `scripts.figure4.panels`，重算步骤见[图 4 说明](../paper/figure4/README.md) |
| 5 停止与后续搜索 | [figure5](figure5/) | `scripts.figure5.panels_ab`、`panel_c`、`panel_d`、`search_categories`，按[图 5 说明](../paper/figure5/README.md)分别加 `--plot-only` |

每行后续模块沿用第一个模块的目录前缀。共用的图形样式、样本选择、准确率和 AUC 统计放在 [shared](shared/)。运行 `python -m scripts.assemble` 从已有面板 PDF 生成合图与合订本。

图 2d 和图 3a–c 重绘使用冻结预测表。[prediction_tables.py](prediction_tables.py) 涉及独立的 TEST 评估，须单独授权，日常绘图无需运行。

## 其他流程

[预处理](preprocess.py)、[数据转换](data/)、[正式模拟](simulate_formal.py)、[评估](evaluate.py)和[通用分析](analyze.py)保留原入口。图外的独立实验及历史模型分析见 [analysis](../analysis/)。
