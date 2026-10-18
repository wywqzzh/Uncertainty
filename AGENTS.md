# AGENTS.md

本仓库只维护节点级 categorical exploration 的贝叶斯动态决策主线模型。修改以简洁、可复现和数值正确为准。

`src/uncertainty/bayesian_dynamic_decision/` 是唯一主线模型，使用 PyTorch 实现，采用组合式面向对象设计，维护无遗忘 belief 与 `local`、`linear`、`mlp` 三种注视/选择读出。STOP 统一为独立 28→16→2 MLP 加可学习时间基线，使用完整停止时刻 likelihood。观测参数、眼动决策参数、停止决策参数和路径选择参数始终联合训练。

旧 NumPy/Numba/JIT 模型、独立/加权 STOP、仅时间 STOP、路径特征和 VOI/IG 分支及相关脚本、测试已清理。不要恢复这些历史分支。

Choice 可单独设置 `choice_readout="node_mlp"`：14个节点均值与14个归一化熵，经独立28→16（tanh）→8网络选择路径，不读位置 one-hot 或时间，不共享 STOP 参数。默认 `shared` 保留原注视/选择配置及旧 checkpoint。实验结果单独写入 `exploration/bayesian_dynamic_decision_choice_node_mlp/`，不覆盖基准。

`choice_readout="node_linear"` 将同样的28个节点特征直接线性映射到8条路径，无隐藏层或输出 bias，224个权重从零初始化。结果保存到独立的 `exploration/bayesian_dynamic_decision_choice_node_linear/`，其余结构及联合 loss 不变。

读出搜索通过 `model.decision_readouts={"fixation": {...}, "choice": {...}}` 独立配置注视43→14与选择28→8，实验脚本放在 `scripts/descriptive/bayesian_dynamic_decision/readout_search/`，结果仅写入 `exploration/bayesian_dynamic_decision_readout_search/`。候选含 linear、MLP、线性加非线性残差、belief/位置分支、rank-4位置交互、逐节点二次特征，以及选择的均值/熵分支和熵门控。此模式 STOP 隐藏层始终固定16，选择始终不读位置或时间，所有观测与决策参数联合训练；旧配置与 checkpoint 保留兼容。

搜索仅按 validation 的 fixation NLL/事件＋stopping-time NLL/trial＋choice NLL/trial 选优，不评估 test。初筛18组seed 1234最多500 epoch/patience 100，再将前2个注视与前2个选择交叉；基准和两个入围组用2345、3456、4567三个新seed从初始化训练至最多1500 epoch/patience 100。单job的 `.resume.pt` 保存最后模型、Adam与NumPy/PyTorch随机状态，可继续提高epoch上限；joblib保留验证最佳模型。候选定义与数值公式见中英文模型文档。

搜索入口为 `readout_search/run.py`；`analyze.py`仅汇总已有指标，输出验证筛选图、学习曲线与已有test结果。新seed误差线是seed间样本标准差，seed 1234单列；test曾在历史实验中查看，因此最终比较仍为探索性结果。

## 开发原则

1. 恪守 KISS，避免不必要的抽象、防御和兼容层。
2. 分析以当前任务、文档、代码和可验证数值为依据；发现不一致应明确说明。
3. 仅在任务可清晰拆分且有收益时采用多 agent，由主 agent 整合结果。
4. 贝叶斯动态决策模型放在 `src/uncertainty/bayesian_dynamic_decision/`；CLI、文件读写和实验配置放在 `scripts/`。

## 项目结构

```text
src/uncertainty/
  task/geometry.py                 15个位置、8条路径与几何特征
  task/validation.py               TrialBatch及输入验证
  eye_tracking.py                  眼动序列提取工具
  bayesian_dynamic_decision/belief.py         观测核和 Bayesian belief 更新
  bayesian_dynamic_decision/data.py           TrialBatch 到 torch tensor 的转换
  bayesian_dynamic_decision/model.py          fixation/stop/choice readout 与联合 loss

scripts/data/
  process_dataset.py               当前唯一眼动提取流程，MAT合并、清洗，保存原始与去重序列
  split_mask_dataset.py            按mask数量及线宽拆分

scripts/descriptive/bayesian_dynamic_decision/
  run.py                           拟合、绘图、模拟和机制分析
  fit.py                           单 seed 拟合 local/linear/MLP
  plot.py                          单模型诊断图
  compare_readouts.py              三种 readout 综合比较图
  common.py                        数据路径、配置和结果读写

docs/
  bayesian_dynamic_decision_model.md 当前中文模型文档
  bayesian_dynamic_decision_model_en.md 当前英文模型文档
  task.md                          任务说明
  eye_movement_processing.md       眼动处理说明
```

## 当前结果目录

- `exploration/bayesian_dynamic_decision/`

仅保留这一套基准结果，包含 10 个数据集各一份 seed 1234 拟合与随机模拟，以及预测诊断、综合图和 `all` 机制分析。独立 choice 和 readout 搜索仅保留实现，实验输出已清理；不要将实验配置的默认输出路径误认为已有结果。

拟合结果保存为 `data/<dataset>/<dataset>_seed-1234.joblib`，图片保存在对应实验目录下的 `figs/`。

## 运行和验证

使用服务器当前含 PyTorch 的 conda `BayesianBrain` 环境：

```bash
conda activate BayesianBrain
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit.py   --readout linear --datasets Xixi_mask_bhv-c0.0625_dedup   --output-dir exploration/bayesian_dynamic_decision   --device cuda --smoke-test
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

## 数值与数据约定

1. 模型张量使用 `torch.float64`。
2. 外部节点编号始终为1..14；中心为几何索引0，有效 fixation 不能为0。
3. `node_values` 长度14；`chosen_path` 为长度3的合法路径；不擅自改变路径顺序或几何定义。
4. trial 可以不等长，loss 必须用 mask 忽略 padding。
5. 文件操作使用 `pathlib.Path`；随机过程暴露 seed。
6. 修改模型数学、参数边界、损失或任务定义时，同步文档和对应数值测试。

## 保护范围与完成标准

- 原始数据 `data/raw/` 不随模型清理修改；处理结果写入 `data/processed/`。
- `bak/` 保留且由 Git 忽略；不提交缓存、临时文件或拟合输出。
- 不在模型代码中写死本地路径。
- 交付前运行相关测试，检查脚本帮助信息和文档一致，说明无法执行的验证。
