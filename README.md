# Categorical exploration model

本仓库当前只维护一个主线模型：`src/uncertainty/bayesian_dynamic_decision/` 中的贝叶斯动态决策模型。任务几何、数据验证和眼动处理工具保留在 `src/uncertainty/task/` 与 `src/uncertainty/eye_tracking.py`。

## 目录

```text
data/raw/                               MATLAB 原始数据
data/processed_eye/                     当前拟合使用的眼动 joblib 数据
src/uncertainty/task/                   15个位置、8条路径与 TrialBatch 验证
src/uncertainty/bayesian_dynamic_decision/         贝叶斯动态决策模型
scripts/data/                           数据处理与条件拆分
scripts/descriptive/bayesian_dynamic_decision/  local/linear/MLP 拟合、画图和综合比较
docs/                                   任务说明与可微模型文档
exploration/bayesian_dynamic_decision_* 当前拟合结果和图
figures/shape_similarity/               形状图与视觉混淆矩阵依据
tests/                                  当前主线模型、任务和数据处理测试
bak/                                    保留备份，Git 忽略
```

## 当前模型

贝叶斯动态决策模型使用 PyTorch 实现，可以端到端优化。主线模型联合优化三类参数：

1. belief 更新中的观测参数 `q_near`、`a_far`、`gamma`；
2. 眼动 readout 参数，支持 `local`、`linear`、`mlp`；
3. 终点路径选择 readout 参数。

模型使用六类别节点 belief，无遗忘更新。每个 trial 可以有不同 fixation 长度，训练 loss 使用 mask 忽略 padding。MLP readout 可选注入 `PathInformation`，基于当前 belief 和中心观测核计算局部 VOI/IG 特征。

## 拟合与画图

使用 conda 环境中的 Python，并设置 `PYTHONPATH=src`：

```bash
conda activate uncertainty
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit.py   --readout mlp   --datasets Xixi_mask_bhv-c0.0625_dedup   --output-dir exploration/bayesian_dynamic_decision_mlp   --device cuda

PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/plot.py   --datasets Xixi_mask_bhv-c0.0625_dedup   --result-dir exploration/bayesian_dynamic_decision_mlp   --figure-dir exploration/bayesian_dynamic_decision_mlp/figs   --device cuda
```

三种 readout 的综合比较图：

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/compare_readouts.py   --output-dir exploration/bayesian_dynamic_decision_readout_comparison
```

当前综合图读取以下结果目录：

- `exploration/bayesian_dynamic_decision_local/`
- `exploration/bayesian_dynamic_decision_linear/`
- `exploration/bayesian_dynamic_decision_mlp/`

## 数据处理

旧数据处理脚本仍保留，用于从原始 MAT 文件生成 joblib：

```bash
PYTHONPATH=src python scripts/data/process_dataset_eye.py all
PYTHONPATH=src python scripts/data/split_mask_dataset.py Xixi_mask_8 --data-dir data/processed_eye
```

不要在模型代码中写死本地数据路径。拟合脚本中的数据集路径集中定义在 `scripts/descriptive/bayesian_dynamic_decision/common.py`。

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

测试覆盖当前可微模型、path information、任务几何、眼动处理和数据处理脚本。旧 NumPy/Numba categorical 模型、benchmark readout 和 switch calibration 已移除。
