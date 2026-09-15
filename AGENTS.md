# AGENTS.md

本仓库只维护节点级 categorical exploration 的贝叶斯动态决策主线模型。修改以简洁、可复现和数值正确为准。

`src/uncertainty/bayesian_dynamic_decision/` 是唯一主线模型，使用 PyTorch 实现，采用组合式面向对象设计，维护无遗忘 belief 与 `local`、`linear`、`mlp` 三种读出。观测参数、眼动决策参数和路径选择参数始终联合训练。MLP 可注入独立 `PathInformation` 模块，以局部六分支精确计算 VOI/IG；关闭后为基础模型。

旧 NumPy/Numba/JIT 组合模型、固定 belief 对照模型、switch calibration、旧 C/native path MI kernel 以及对应脚本和测试已清理。不要恢复这些历史分支。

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
  bayesian_dynamic_decision/model.py          eye/choice readout 与联合 loss
  bayesian_dynamic_decision/path_information.py  VOI/IG 路径信息

scripts/data/
  process_dataset.py               MAT合并、清洗，保存原始与去重序列
  process_dataset_eye.py           当前眼动提取流程
  split_mask_dataset.py            按mask数量及线宽拆分

scripts/descriptive/bayesian_dynamic_decision/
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

- `exploration/bayesian_dynamic_decision_local/`
- `exploration/bayesian_dynamic_decision_linear/`
- `exploration/bayesian_dynamic_decision_mlp/`
- `exploration/bayesian_dynamic_decision_readout_comparison/`

拟合结果保存为 `data/<dataset>/<dataset>_seed-1234.joblib`，图片保存在对应实验目录下的 `figs/`。

## 运行和验证

使用 conda 的 `uncertainty` 环境：

```bash
conda activate uncertainty
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit.py   --readout mlp --datasets Xixi_mask_bhv-c0.0625_dedup   --output-dir exploration/bayesian_dynamic_decision_mlp   --device cuda --smoke-test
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

- 原始数据 `data/raw/` 和处理后的 `data/processed*` 不随模型清理修改。
- `bak/` 保留且由 Git 忽略；不提交缓存、临时文件或拟合输出。
- 不在模型代码中写死本地路径。
- 交付前运行相关测试，检查脚本帮助信息和文档一致，说明无法执行的验证。
