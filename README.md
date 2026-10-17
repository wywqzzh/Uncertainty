# 贝叶斯动态决策模型

主线模型位于 `src/uncertainty/bayesian_dynamic_decision/`，使用 PyTorch 联合训练 Bayesian belief、注视、停止和最终路径选择。

- 注视/选择保留 `local`、`linear`、`mlp` 三种读出，当前最佳结果使用 linear。
- STOP 统一使用 28 维节点均值与熵的独立 MLP，并加上可学习时间基线。
- fixation CE、完整停止时刻 NLL、choice CE 的系数均为 1；保留 gamma 与时间表平滑正则。
- 数据、padding、时间索引、几何设置和参数边界见[中文模型文档](docs/bayesian_dynamic_decision_model.md)与[英文模型文档](docs/bayesian_dynamic_decision_model_en.md)。

## 目录

```text
data/raw/                               原始 MATLAB 数据
data/processed/                         预处理数据
src/uncertainty/task/                    几何和 trial 验证
src/uncertainty/bayesian_dynamic_decision/ 模型、参数加载和模拟
scripts/data/                           数据处理
scripts/descriptive/bayesian_dynamic_decision/
  run.py                                完整执行入口
  fit.py                                单 seed 联合拟合
  plot.py                               单模型诊断图
  simulate.py                           生成模拟数据
  compare_readouts.py                    综合图，跳过缺失结果
  common.py                             数据路径、默认配置与指标
  mechanism/                            数据集内真实/模拟行为对比
exploration/bayesian_dynamic_decision/   当前保留的 linear 结果
tests/                                  模型、任务及数据处理测试
bak/                                    保留备份，Git 忽略
```

## 拟合、绘图与模拟

服务器当前可用的 PyTorch 环境为 `BayesianBrain`：

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda
```

默认数据为 `Xixi_mask_bhv-c0.0625_dedup`，使用 seed 1234、原 session 划分、batch 128、最多 1500 epoch、patience 100。已有拟合结果默认跳过，随后更新图与机制分析。使用 `--overwrite` 重新拟合和模拟；`--smoke-test` 只运行小规模拟合，不写结果。

单独执行：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --readout linear --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/plot.py --device cpu
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/simulate.py --max-fixations 30 --policy stochastic
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/compute.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/compare_readouts.py
```

拟合支持 `--datasets`、`--max-workers`。local/MLP 默认保存到各自的 `exploration/bayesian_dynamic_decision_local/`、`exploration/bayesian_dynamic_decision_mlp/`，不会覆盖当前 linear 结果。当前仅保留 Xixi c0.0625 的最佳拟合；十份 dedup 源数据均保留。

加载模型并执行单个 trial：

```python
from uncertainty.bayesian_dynamic_decision import load_fitted_model, simulate_trial

path = "exploration/bayesian_dynamic_decision/data/Xixi_mask_bhv-c0.0625_dedup/Xixi_mask_bhv-c0.0625_dedup_seed-1234.joblib"
model, geometry, result = load_fitted_model(path)
sim = simulate_trial(model, node_values, geometry, max_fixations=30, policy="stochastic", seed=1234)
```

模拟默认使用全部 `choice_valid=True` trial 的相同任务设置。数据保存为 processed-style joblib；机制统计在每个文件内配对比较，不跨数据集汇总。结果统一分为 `mechanism_comparison/observable/all/`（客观指标）与 `mechanism_comparison/model_based/all/`（模型内部指标），每部分三张主题图；见[机制比较说明](docs/mechanism_comparison.md)。

## 原始数据处理

```bash
PYTHONPATH=src:. python scripts/data/process_dataset.py all
PYTHONPATH=src:. python scripts/data/split_mask_dataset.py Xixi_mask_8 --data-dir data/processed
```

原始数据、预处理数据及 `bak/` 保留。拟合输出、图片与缓存不提交 Git。

## 验证

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```
