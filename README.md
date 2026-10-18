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

当前仅保留 `exploration/bayesian_dynamic_decision/` 这一套基准结果：10 个数据集各一份拟合、一份随机模拟，以及预测诊断、综合图和两类机制分析。独立 choice 和 readout 搜索的实验输出已删除，相关实验代码保留。结果索引见[基准结果说明](exploration/bayesian_dynamic_decision/README.md)。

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

拟合支持 `--datasets`、`--max-workers`。`--choice-readout node_mlp` 将路径选择改为独立的节点28→16（tanh）→8网络，不读取位置 one-hot 或时间，结果单独保存到 `exploration/bayesian_dynamic_decision_choice_node_mlp/`；`--choice-readout node_linear` 使用同样28维输入直接映射到8（无隐藏层或输出 bias），单独保存到 `exploration/bayesian_dynamic_decision_choice_node_linear/`；默认 `shared` 保留原基准。local/MLP 默认保存到各自的 `exploration/bayesian_dynamic_decision_local/`、`exploration/bayesian_dynamic_decision_mlp/`，不会覆盖当前 linear 结果。十份 dedup 源数据均保留。

注视/选择结构搜索使用 `model.decision_readouts` 独立配置43→14注视读出与28→8选择读出，STOP固定为独立28→16→2＋时间基线，所有参数联合训练。候选包括不同宽度/激活的MLP、残差、位置交互、逐节点二次特征及均值/熵分支；完整列表与公式见[中文模型文档](docs/bayesian_dynamic_decision_model.md#注视与选择读出的分阶段搜索)。脚本在 `scripts/descriptive/bayesian_dynamic_decision/readout_search/`，输出仅写入 `exploration/bayesian_dynamic_decision_readout_search/`。

搜索先用seed 1234初筛18组，再交叉验证前2个非基准注视与前2个非基准选择候选，每组最多500 epoch/patience 100；基准和两个入围组合再用2345、3456、4567三个新seed各自从初始化训练，最多1500 epoch/patience 100。搜索只按validation选优，结构确定前不评估test；该test曾在历史实验中查看，因此最终结果属于探索性比较。完整调度与结果汇总：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/readout_search/run.py --stage all --workers 3 --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/readout_search/analyze.py
```

`analyze.py`只读取已有结果，输出 `summary.csv`、初筛验证指标、候选学习曲线和已保存的最终test图/CSV；误差线为新seed间样本标准差，seed 1234单列。结果尚未完成时也可汇总当前初筛，不触发训练或test评估。单个配置可执行：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/readout_search/train.py \
  --config CONFIG.json --output OUTPUT.joblib --device cuda --max-epochs 500 --patience 100
```

默认从同名 `.resume.pt` 恢复最后模型、Adam和随机状态；提高 `--max-epochs` 可续训。joblib保存验证最佳模型，`--fresh` 才从初始化重训。原有linear与独立choice实验目录保持独立。

完整调度可选加 `--cpu-workers 15`，在GPU任务外并行运行单线程CPU拟合，默认不启用。`all/finalize` 在完成已有结果汇总后，为基准和两组入围结构的三个新seed模型各模拟5次，使用12个CPU worker；模拟上限为30次注视。

`readout_search/monitor.py` 可检查进程、日志、拟合和模拟进度，将快照保存到实验目录的 `monitoring/latest.json` 和 `history.jsonl`。可由服务器定时器每30分钟调用；常规检查只记录，异常、阶段切换或完成时通过 `codex queue` 唤醒指定会话，全部完成后停止定时器。当前实验已结束，定时监控已停止，监控输出随搜索结果删除。

搜索分析同时导出逐seed/汇总的 information_criteria CSV、模块参数量、完整行为NLL及参数量—验证表现Pareto图。AIC/BIC公式仅使用训练集原始序列似然与训练trial数，计入全部可学习标量；当前加权目标、正则、早停及参数冗余不满足经典MLE信息准则条件，故列为checkpoint参考分数，不能直接解释为Bayes factor或模型后验概率。不会因此改动正在执行的选模或拟合；完整口径见模型文档。

加载模型并执行单个 trial：

```python
from uncertainty.bayesian_dynamic_decision import load_fitted_model, simulate_trial

path = "exploration/bayesian_dynamic_decision/data/Xixi_mask_bhv-c0.0625_dedup/Xixi_mask_bhv-c0.0625_dedup_seed-1234.joblib"
model, geometry, result = load_fitted_model(path)
sim = simulate_trial(model, node_values, geometry, max_fixations=30, policy="stochastic", seed=1234)
```

模拟默认使用全部 `choice_valid=True` trial 的相同任务设置。数据保存为 processed-style joblib；机制统计在每个文件内配对比较，不跨数据集汇总。结果统一分为 `mechanism_comparison/observable/all/`（三张客观指标图）与 `mechanism_comparison/model_based/all/`（四张模型内部指标图，含同时间点停止/继续诊断）；见[机制比较说明](docs/mechanism_comparison.md)。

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
