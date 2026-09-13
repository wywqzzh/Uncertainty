# 历史受控实验与保留读出

本目录保留已完成实验的划分、结果评价及必要回放。
正式 categorical 拟合入口为 `scripts/descriptive/categorical/fit_multiseed.py`，
模型仅选择 `local / linear / mlp`，详见 `docs/categorical_readout_cleanup.md`。

## 保留的入口

- `baseline/`：受控实验的原线性基线和观测参数训练。
- `readout/fit.py`：仅允许 R4（全局线性）和 R5（小型MLP）的历史协议训练。
- `readout/evaluate.py`、`readout/plot.py`：读取既有实验格式，包括已退役的候选。
- `transfer/`：保留的跨条件与跨被试验证协议。
- `choice/`：最终路径选择的独立拟合、评价与图，不改变眼动belief。
- `common.py`、`compare.py`：固定划分、结果读取及综合评价。

历史网络训练仍按原协议使用Torch/Adam和验证集选择。
正式统一拟合明确使用其YAML中的优化器；两者不是同一次实验，也不自动互相覆盖。

## 已退役的入口

删除 R1--R3、B1--B3的新训练入口，以及 observation、sensitivity、latent_belief
专用实验脚本和多内部历史实现。已有结果、图片及历史报告不删除。
旧choice实验依赖的观测变体数学仅保留在
`src/uncertainty/benchmarks/observation_replay.py` 中，不再作为正式模型配置。

## 信息边界

保留三折按session前推的原协议：A训练、V选参、D开发评分。
不重新把已查看的旧测试集称为新盲测，不在本次代码清理中重新拟合或评价真实数据。
历史数字、预算和限制见 `docs/categorical_belief_prediction_experiment_results.md`。
