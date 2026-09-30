# Categorical exploration model

本仓库当前只维护一个主线模型：`src/uncertainty/bayesian_dynamic_decision/` 中的贝叶斯动态决策模型。任务几何、数据验证和眼动处理工具保留在 `src/uncertainty/task/` 与 `src/uncertainty/eye_tracking.py`。

## 目录

```text
data/raw/                               MATLAB 原始数据
data/processed/                         当前拟合使用的 joblib 数据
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
3. DDM-style STOP drift 与停止边界参数；
4. 终点路径选择 readout 参数。

模型使用六类别节点 belief，无遗忘更新，并在每个 belief state 上计算非负 STOP drift；drift 在 trial 内累积成 evidence，并通过可学习边界和 temperature 转成停止概率。每个 trial 可以有不同 fixation 长度，训练 loss 使用 mask 忽略 padding；STOP 使用完整 stopping-time likelihood。MLP readout 可选注入 `PathInformation`，基于当前 belief 和中心观测核计算局部 VOI/IG 特征。

八路径联合停止—选择版本另外提供 `JointCommitmentModel`：八条路径的可接受度扩展状态为 51 维，同一组八维证据经 `max` 决定停止概率、经 `softmax` 决定路径选择概率。它有当前状态读出和显式增量累积两个模式。首轮拟合使用 `scripts/descriptive/bayesian_dynamic_decision/fit_joint.py`，比较图使用同目录下的 `plot_joint.py`；旧模型及其 checkpoint 继续可用。

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit_joint.py --device cuda --max-workers 3
```

`fit_joint.py` 分别搜索两种模式的 15 个整数阈值。拟合结束后，对选中模型和旧基准各运行 `simulate.py`，统一使用随机策略、seed `20260926` 与 `max_fixations=30`，再运行 `plot_joint.py`。命令行细节见各脚本的 `--help`。

可学习阈值实验固定软阈值宽度为 1，联合拟合共享期望阈值，并与去掉八个可接受度特征的 43 维模式 A 做同设置对照。结果单独保存，运行方式：

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit_joint_threshold_ablation.py --device cuda --max-workers 2
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/plot_joint_threshold_ablation.py
```

## 模拟执行

拟合后的模型可以作为完整 agent 闭环执行一个 trial：

```python
from uncertainty.bayesian_dynamic_decision import load_fitted_model, simulate_trial

model, geometry, result = load_fitted_model("exploration/bayesian_dynamic_decision_linear/data/Xixi15_dedup/Xixi15_dedup_seed-1234.joblib")
sim = simulate_trial(model, node_values, geometry, max_fixations=8, policy="deterministic")
```

`policy` 可选 `deterministic` 或 `stochastic`；`max_fixations` 到达后会强制进入路径选择。

也可以直接把拟合参数应用到每个数据集的合法路径 trial，输出仍是同名字段的 processed-style joblib：

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/simulate.py \
  --datasets Xixi15_dedup \
  --result-dir exploration/bayesian_dynamic_decision_linear \
  --policy deterministic \
  --max-fixations 8
```

脚本默认读取 `choice_valid=True` 的 trial，不使用 train/test split；结果保存到 `exploration/bayesian_dynamic_decision_linear/simulations/<policy>_maxfix-<n>_seed-<seed>/data/<dataset>/<dataset>.joblib`。

## 拟合与画图

使用 conda 环境中的 Python，并设置 `PYTHONPATH=src`：

```bash
conda activate uncertainty
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit.py   --readout mlp   --datasets Xixi_mask_bhv-c0.0625_dedup   --output-dir exploration/bayesian_dynamic_decision_linear   --device cuda

PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/plot.py   --datasets Xixi_mask_bhv-c0.0625_dedup   --result-dir exploration/bayesian_dynamic_decision_linear   --figure-dir exploration/bayesian_dynamic_decision_linear/figs   --device cuda
```

终版拟合结果目录：

- `exploration/bayesian_dynamic_decision_linear/`

三种 readout 的综合比较脚本仍保留在 `scripts/descriptive/bayesian_dynamic_decision/compare_readouts.py`，需要对应 readout 结果目录时再运行。

## 数据处理

当前只保留一个数据处理脚本，用于从原始 MAT 文件生成 joblib：

```bash
PYTHONPATH=src python scripts/data/process_dataset.py all
PYTHONPATH=src python scripts/data/split_mask_dataset.py Xixi_mask_8 --data-dir data/processed
```

不要在模型代码中写死本地数据路径。拟合脚本中的数据集路径集中定义在 `scripts/descriptive/bayesian_dynamic_decision/common.py`。

## 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

测试覆盖当前可微模型、path information、任务几何、眼动处理和数据处理脚本。旧 NumPy/Numba categorical 模型、benchmark readout 和 switch calibration 已移除。
