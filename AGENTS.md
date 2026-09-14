# AGENTS.md

本仓库只维护节点级 categorical exploration 模型。修改以简洁、可复现和数值正确为准。

`scripts/descriptive/sequence/` 另保留基线与 MLP/GRU 决策对照。网络核心在
`src/uncertainty/benchmarks/recurrent.py`，输入使用固定 categorical belief。
已删除路径关注、时长调节观测和 categorical 联合选择训练；不要恢复这些历史分支。
网络联合眼动/选择训练与基线独立终点 readout 仍保留。运行与冻结结果约定见该目录 README。

`src/uncertainty/differentiable/` 是独立的 PyTorch 可微 categorical 模型，采用组合式面向对象设计，
维护无遗忘 belief 与 linear/MLP/local 读出，观测和决策参数始终联合训练。
MLP 可注入独立 `PathInformation` 模块，以局部六分支精确计算 VOI/IG；关闭后原模型可复现。
实验脚本位于 `scripts/descriptive/differentiable/`。这是独立实现，不恢复旧 categorical 分支。

## 开发原则

1. 恪守 KISS，采用现有面向过程风格，避免不必要的抽象、防御和兼容层。
2. 分析以当前任务、文档、代码和可验证数值为依据；发现不一致应明确说明。
3. 仅在任务可清晰拆分且有收益时采用多 agent，由主 agent 整合结果。
4. JIT 核心数学放在 `src/uncertainty/categorical/`，可微版本放在 `src/uncertainty/differentiable/`；
   CLI、文件读写和实验配置放在 `scripts/`。

## 项目结构

```text
src/uncertainty/
  task/geometry.py                 15个位置、8条路径与几何特征
  task/validation.py               TrialBatch及输入验证
  categorical/generative.py        belief、policy、评分、回放和模拟
  categorical/fitting.py           配置、特征缓存、梯度与优化
  categorical/path_information.py  路径互信息及本地内核接口
  categorical/node_mi.c            批量互信息内核
  categorical/switch_calibration.py 动态switch参数校准

scripts/data/
  process_dataset.py               MAT合并、清洗，保存原始与去重序列
  split_mask_dataset.py            按mask数量及线宽拆分

scripts/descriptive/categorical/
  fit_multiseed.py                  多起点拟合与单任务保存
  fit_experiment_pool.py            跨配置、数据集统一进程池
  plot_diagnostics.py               参数、预测、belief及观测诊断
  plot_dataset_comparison.py        多数据集综合图
  analyze_prediction_errors.py      错误案例分析
  plot_switch_rates.py              换侧统计

docs/
  categorical_exploration_model.md  数学与模型设置
  task.md                          任务说明
```

## 当前配置和结果

无遗忘配置：
`scripts/descriptive/categorical_entropy_static_normalized.yaml`，
结果根目录为 `exploration/categorical_class01_static_norm/`。

遗忘配置：
`scripts/descriptive/categorical_entropy_static_normalized_forgetting.yaml`，
结果根目录为 `exploration/categorical_class01_static_norm_forget/`。

每次拟合只保存一个
`data/<dataset>/<dataset>_seed-<seed>.joblib`，
图片保存在实验根目录下的 `figs/`。
不保存额外 summary CSV、JSON 或日志。
不同配置使用独立结果目录，已有结果按保存配置回放。

## 运行和验证

使用 conda 的 `uncertainty` 环境：

```bash
conda activate uncertainty
python scripts/data/process_dataset.py all
python scripts/descriptive/categorical/fit_multiseed.py \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup --smoke-test --max-workers 1
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"
```

正式拟合使用外层 seed 进程池，单进程 Numba、BLAS、OpenMP 单线程。
关闭 JIT 调试使用 `NUMBA_DISABLE_JIT=1`。smoke test 不保存正式结果。

## 数值与数据约定

1. 使用 `numpy.float64`，保留必要的 shape、范围和有限值校验，以及 softmax/log/exp 稳定性保护。
2. 外部节点编号始终为1..14；中心为几何索引0，有效 fixation 不能为0。
3. `node_values` 长度14；`chosen_path` 为长度3的合法路径；不擅自改变路径顺序或几何定义。
4. 文件操作使用 `pathlib.Path`；随机过程暴露 seed。参数范围与固定值从 YAML 读取。
5. 修改模型数学、参数边界、损失或任务定义时，同步文档和对应数值测试。测试调用真实实现，不复制脚本逻辑。

## 保护范围与完成标准

- 原始数据 `data/raw/` 不随模型清理修改；处理结果写入 `data/processed/`。
- `bak/` 保留且由 Git 忽略；不提交缓存、临时文件或拟合输出。
- 不在模型代码中写死本地路径，也不在未经确认时改变中文文档的理论定义。
- 交付前运行相关测试，检查配置、帮助信息和文档一致，说明无法执行的验证。
- 清理旧代码不能损坏当前 categorical 拟合、回放、模拟、画图和保留的数据。
