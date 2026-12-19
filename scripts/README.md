# 研究脚本

在项目根目录使用 BayesianBrain 环境。拟合入口按模型组织，论文分析按图号组织。模型实现和训练算法在 [src/uncertainty](../src/uncertainty/)，各图的研究问题和统计口径见[论文图目录](../paper/README.md)。

## 数据预处理

[预处理流程与运行示例](preprocessing/README.md)

| 步骤 | 脚本 | 用途 |
|---|---|---|
| 1 | [step1_extract_fixations_and_trials.py](preprocessing/step1_extract_fixations_and_trials.py) | 从 MAT 提取注视序列，整理试次并合并连续重复注视 |
| 2 | [step2_plot_fixation_detection.py](preprocessing/step2_plot_fixation_detection.py) | 可选，查看单次眼动检测和节点匹配 |
| 3 | [step3_generate_trial_splits.py](preprocessing/step3_generate_trial_splits.py) | 生成划分并核对训练、验证 ID 指纹 |
| 4 | [step4_summarize_datasets.py](preprocessing/step4_summarize_datasets.py) | 汇总各数据集的筛选、去重和划分数量 |

## 拟合与验证

| 入口 | 用途 |
|---|---|
| [fit/formal.py](fit/formal.py) | Belief-Guided Search 与 Hybrid 的拟合及配对验证 |
| [fit/history_choice.py](fit/history_choice.py)、[fit/history_stop.py](fit/history_stop.py) | 图 3 的两个历史对照 |
| [fit/no_stop.py](fit/no_stop.py)、[fit/no_stop.sh](fit/no_stop.sh) | 图 5 去掉 STOP 损失的[补充实验](../analysis/stop_without_stop_loss/README.md)，分别用于单次和批量运行 |
| [fit/one.py](fit/one.py)、[fit/batch.py](fit/batch.py) | 单次任务入口和共用的批量调度器，按注册编号、猴子和训练组执行 |
| [run.py](run.py)、[verify.py](verify.py) | 注册模型清单、批量调度及回放校验 |



下列命令只查看任务或验证已有拟合。

```bash
python scripts/run.py --list
python scripts/run.py --model-id 15 --dry-run
python scripts/fit/formal.py --verify-only
python scripts/fit/history_choice.py --verify-only
python scripts/fit/history_stop.py --verify-only
```

## 参考模型的重新拟合

下列命令使用[单任务入口](fit/one.py)做小样本训练检查，不保存拟合。移除 `--smoke-test` 即按原协议训练，默认设备可改为 `--device cuda`。

```bash
python scripts/fit/one.py --model-id 1 --monkey xixi --group Xixi15_dedup --device cpu --smoke-test
python scripts/fit/one.py --model-id 2 --monkey xixi --group joint --device cpu --smoke-test
python scripts/fit/one.py --model-id 12 --monkey xixi --group c1 --device cpu --smoke-test
```

| 编号 | 分组 | 新结果目录 |
|---|---|---|
| 1 | 每个数据集一份，含 Yaya BHV 补充数据 | `data/fits/baseline/` |
| 2 | 每只猴子五条件联合，组名为 `joint` | `data/fits/diffusion/` |
| 12 | 每只猴子分为 `no_mask`、`c1`、`low` | `data/fits/model12/` |

`python scripts/run.py --model-id 12 --dry-run` 预览整批任务。去掉 `--dry-run` 启动训练。模型 1、2 同理。默认验证 `python scripts/verify.py --all` 仅核对 15、17。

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

[数据预处理](preprocessing/README.md)和[正式模拟](simulate_formal.py)保留独立入口。另保留[参数恢复](../analysis/parameter_recovery/)、[刺激形状检查](../analysis/visualization/shape_similarity.py)及[去掉 STOP 损失的补充实验](../analysis/stop_without_stop_loss/)。
