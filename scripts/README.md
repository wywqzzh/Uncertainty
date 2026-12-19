# 研究脚本

在项目根目录使用 BayesianBrain 环境。拟合入口按模型组织，论文分析按图号组织。模型实现和训练算法在 [src/uncertainty](../src/uncertainty/)，各图的研究问题和统计口径见[研究方法](../docs/methods.md)和[图片说明](../docs/图片说明.md)。

## 数据预处理

[预处理流程与运行示例](preprocessing/README.md)

| 步骤 | 脚本 | 用途 |
|---|---|---|
| 1 | [step1_extract_fixations_and_trials.py](preprocessing/step1_extract_fixations_and_trials.py) | 从 MAT 提取注视序列，整理试次并合并连续重复注视 |
| 2 | [step2_plot_fixation_detection.py](preprocessing/step2_plot_fixation_detection.py) | 可选，查看单次眼动检测和节点匹配 |
| 3 | [step3_generate_trial_splits.py](preprocessing/step3_generate_trial_splits.py) | 生成划分并核对训练、验证 ID 指纹 |
| 4 | [step4_summarize_datasets.py](preprocessing/step4_summarize_datasets.py) | 汇总各数据集的筛选、去重和划分数量 |

## 拟合与验证

[拟合入口与运行示例](fit/README.md)列出五组模型和统一核验命令。第 1、2 步拟合主模型和 Hybrid，第 3、4 步拟合图 3 的历史对照，第 5 步拟合图 5 的无 STOP 补充模型。

下列命令列出注册任务，并只读回放论文的 42 份拟合。

```bash
python scripts/fit/fit_batch.py --list
python scripts/fit/step6_verify_model_fits.py --paper --replay
```

## 参考模型的重新拟合

下列命令使用[单任务入口](fit/fit_single_model.py)做小样本训练检查，不保存拟合。移除 `--smoke-test` 即按原协议训练，默认设备可改为 `--device cuda`。

```bash
python scripts/fit/fit_single_model.py --model-id 1 --monkey xixi --group Xixi15_dedup --device cpu --smoke-test
python scripts/fit/fit_single_model.py --model-id 2 --monkey xixi --group joint --device cpu --smoke-test
python scripts/fit/fit_single_model.py --model-id 12 --monkey xixi --group c1 --device cpu --smoke-test
```

| 编号 | 分组 | 新结果目录 |
|---|---|---|
| 1 | 每个数据集一份，含 Yaya BHV 补充数据 | `data/fits/baseline/` |
| 2 | 每只猴子五条件联合，组名为 `joint` | `data/fits/diffusion/` |
| 12 | 每只猴子分为 `no_mask`、`c1`、`low` | `data/fits/model12/` |

`python scripts/fit/fit_batch.py --model-id 12 --dry-run` 预览整批任务。去掉 `--dry-run` 启动训练。模型 1、2 同理。默认验证 `python scripts/fit/step6_verify_model_fits.py --all` 仅核对 15、17。

## 模拟、分析与绘图

[正式模拟](simulation/simulate_formal.py)使用已冻结的模型。默认生成验证任务轨迹，完整选项见[模拟说明](../data/simulation/README.md)。

| 论文图 | 分析与保存数据 | 从统计表绘图 |
|---|---|---|
| 1 任务与行为 | [分析](analysis/figure1/) | [绘图](plot/figure1/) |
| 2 模型与预测 | [分析](analysis/figure2/) | [绘图](plot/figure2/) |
| 3 模型对比与行为复现 | [分析](analysis/figure3/) | [绘图](plot/figure3/) |
| 4 探索与选择 | [分析](analysis/figure4/) | [绘图](plot/figure4/) |
| 5 停止与后续搜索 | [分析](analysis/figure5/) | [绘图](plot/figure5/) |

[图片说明](../docs/图片说明.md)汇总正文和补充图的统计口径，另见[分析顺序](analysis/README.md)和[绘图命令](plot/README.md)。只改图形时运行 `PYTHONPATH=src:. python -m scripts.plot 图号`，不必重新计算统计量。图 2d、3a–c 复用冻结预测表，重新评估 TEST 需要单独授权。

[独立研究](additional/README.md)包含[参数恢复](additional/parameter_recovery/)、[刺激形状相似性](additional/shape_similarity/analyze.py)和[眼动质量检查](additional/eye_quality/check_quality.py)。[去掉 STOP 损失的补充实验](analysis/figure5/supp/without_stop_loss/)归入图 5。
