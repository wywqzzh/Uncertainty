# 代码结构与迁移

在仓库根目录运行 `python scripts/run.py --list` 查看 17 个三阶段模型的编号和现有权重。完整的模型对照表见 [README](../README.md)。一阶转移、树搜索和冻结参数的辅助分析单独保留。

## 一次拟合如何运行

1. [命令入口](../scripts/fit.py)接收模型编号、猴子、训练组和设备。[实验表](../configs/experiments/registry.yaml)给出更新方式、Choice 参数化和损失权重。[任务调度](../src/uncertainty/experiments/jobs.py)解析一份参数对应哪些条件。批处理调用相同入口，最多三个独立进程。
2. [数据层](../src/uncertainty/data)把处理后的合法 trial 转为张量。训练和验证 ID 按冻结顺序校验。十个主数据集有 [ID 摘要](../configs/trial_splits.json)，Yaya BHV 补充批次沿用各自存档划分。新拟合还保存训练和验证的节点奖励、注视、长度、路径和 ID 的内容摘要。
3. [观测和记忆](../src/uncertainty/belief)从中心观察开始更新信念。[决策层](../src/uncertainty/decision)计算注视、STOP 和路径选择。[模型层](../src/uncertainty/models)负责组合及持有参数，保留原权重键。采样分支独立递推每条感知历史，使用 [历史似然](../src/uncertainty/training/likelihood.py)计算条件概率。
4. [训练](../src/uncertainty/training)按模型分别处理单条件、条件平衡联合优化和多链 CUDA Graph。归一化、训练权重、验证选轮、随机流及各分支的运算顺序沿用原协议。共享部分包括批次采样、状态保存和基础损失。[加速内核](../src/uncertainty/kernels)独立于模型定义。
5. [评估](../src/uncertainty/evaluation)负责给定真实注视历史的预测与评分。[模拟](../src/uncertainty/simulation)只接收任务布局，闭环生成下一眼、停止时刻和路径。验证模拟与原任务按 ID 配对。
6. [分析](../analysis)读取表格、模拟和权重，输出行为指标和模型对比。旧论文的绘图代码和图片分别归档在本地 `bak/paper/` 和 `bak/figures/paper/`，统计数据归档在 `bak/data/paper/`。核心包不导入绘图代码。

## 修改代码时的定位

| 原位置 | 当前实现 |
|---|---|
| `scripts/data/process_dataset.py`、`uncertainty.eye_tracking` | [预处理](../src/uncertainty/data/preprocessing.py)、[眼动提取](../src/uncertainty/data/eye_tracking.py) |
| `bayesian_dynamic_decision/belief.py`、`sensory_update.py` | [观测核](../src/uncertainty/belief/observation.py)、[递推](../src/uncertainty/belief/recursion.py)、[期望更新](../src/uncertainty/belief/expected.py)、[采样](../src/uncertainty/belief/sampled.py) |
| `path_rewards.py`、`decision_features.py` | [路径分布](../src/uncertainty/belief/path.py)、[统计量](../src/uncertainty/belief/statistics.py)、[两项确定性](../src/uncertainty/decision/stop.py) |
| `model.py`、`joint_race.py`、`adaptive_race.py` | [基准](../src/uncertainty/models/baseline.py)、[联合 DDM](../src/uncertainty/models/joint_race.py)、[扩散竞争](../src/uncertainty/models/diffusion.py) |
| `path_confidence.py`、`path_entropy_choice.py`、`node_path_choice.py` | [后验选择](../src/uncertainty/models/posterior.py)、[路径选择](../src/uncertainty/models/path_choice.py)、[深度和节点权重](../src/uncertainty/models/node_choice.py) |
| `paired_updates.py`、`scripts/descriptive/paired_updates/` | [模型](../src/uncertainty/models/bayesian.py)、[配置](../src/uncertainty/experiments/paired.py)、[训练](../src/uncertainty/training/paired.py)、[验证](../src/uncertainty/evaluation/validation.py) |
| `common.py`、`joint_training.py` | [数据](../src/uncertainty/data/datasets.py)、[工厂](../src/uncertainty/models/factory.py)、[文件](../src/uncertainty/experiments/artifacts.py)、[联合训练](../src/uncertainty/training/trainer.py) |
| `tree_history_search/`、`transition.py` | [树搜索](../src/uncertainty/models/tree_search.py)、[树搜索分析](../analysis/behavior/tree_search.py)、[一阶转移](../src/uncertainty/models/transition.py) |
| `scripts/descriptive/behavior_comparison/`、`scripts/paper/` | [七项行为比较](../analysis/comparison/behavior)、旧论文图 1–6 归档在本地 `bak/paper/` |

## 结果和复现

- [数据集](../configs/datasets.yaml)、[几何](../configs/task.yaml)、[模型](../configs/models)和[训练](../configs/training)分别配置。[加载器](../src/uncertainty/config.py)为每次调用提供独立副本，改变一次运行的配置不会改动后续任务。
- 归档路径供已有论文和验证复现使用。新训练输出见 [data/fits](../data/fits/README.md)。新入口不覆盖存档。在同一新目录重复提交时，调度器检查模型身份、训练设置和最佳 epoch。新拟合的最佳权重和训练状态分别保存。
- [回放入口](../src/uncertainty/experiments/replay.py)用原有设备和随机流检查缓存。DDM 选轮时使用 193 个空间网格点和 48 阶求积，历史归档后来通过数值审查加密为 385 和 96。验证评分使用原选轮网格，闭环模拟使用审查后的网格。权重相同。
- `scripts/evaluate.py` 和 `scripts/simulate.py` 默认读取登记路径。模型 17 只在正式目录 `data/fits/hybrid/` 保存，其他编号默认使用原归档。显式传入 `--input data/fits` 可指向新拟合。模拟每次为每个布局生成一条轨迹，`--limit` 只适合快速检查。要精确复现归档的 128 次批量模拟，应运行 `scripts/verify.py --model-id 13 --replay`。不同分支在触及步数上限时的处理保持历史定义，分析时检查 `truncated`。
- `scripts/plot.py --recompute` 复现已有验证模拟上的七项比较，包含模型 4–6、8–16。单次模拟文件不会替换这个比较使用的原缓存。历史论文作图命令会写入各自的正式结果目录。默认回归检查不重绘论文图，也不评估 TEST。
- 旧包 [bayesian_dynamic_decision](../src/uncertainty/bayesian_dynamic_decision) 仅保留导入转发。已有类的导入路径、权重 schema 和参数名保持兼容。历史 CLI 只保留必要的委托入口。其他脚本使用新的模块路径，例如 `python -m analysis.behavior.tree_search --help`。


## 检查、恢复和评估

### 模型身份

训练复用以请求的模型、任务配置、数据选择、条件顺序、初始化、训练超参数及种子为准。新文件记录实际 TRAIN 和 VALIDATION 输入内容的 SHA-256，以及最佳权重的 SHA-256。校验包括权重键、形状、精度、有限值、参数量、历史长度、逐轮编号和最优验证分数。DDM 审查加密时保留原训练配置，回放只允许预定的网格变化。

已有 92 份归档早于输入指纹机制。只读核查使用可用的配置、划分、权重和历史验证记录，完整回放再比对验证指标或缓存。没有指纹的文件不能作为新实验已完成的依据。程序不会向归档补写指纹。

### 训练中断

| 编号 | 可恢复状态 | 保存时机 |
|---|---|---|
| 1 | `<dataset>_seed-<seed>.training.pt` | 每轮结束 |
| 2–6 | `training_state.pt` | 验证轮及正常退出时 |
| 7–17 | `progress.pt`，完成后移至 `last.pt` | 首轮、每 25 轮、手动停止和末轮 |

训练状态包含当前权重、Adam、随机数状态、训练历史和验证最优权重。早停模型另存判断早停所需的分数与轮次。采样模型保存独立的感知随机流。恢复从最近一次成功写入的轮次继续，崩溃时尚未写入的轮次会重新计算。

1. 在该拟合目录创建 `STOP` 可请求在轮末安全停止。停止后保留断点，续训前移除 `STOP`。批处理将提前停止的任务报告为未完成。即使启动时带有 `--finalize-test`，提前中断也不会进入最终评估。
2. 单任务沿用原模型编号、分组、设备、总轮数和输出目录，在 `scripts/fit.py` 命令后加 `--resume`。批处理 `scripts/run.py` 自动检测完整状态。总轮数是原计划的上限。
3. 若只剩 `.progress.joblib` 或配置、输入、权重校验失败，程序拒绝续训。保留现场，在独立目录建立新实验。已完成最终评估的结果禁止续训。

### 数据与图

`load_dataset` 保留完整的划分标识，默认仅构造非 TEST 子集。调用者需要显式指定 `subsets_to_load` 才会构造 TEST。绘制观测函数时直接从任务配置创建几何。

基准单数据集绘图 `analysis.prediction.baseline` 和汇总 `analysis.parameters.baseline` 默认使用 validation。单数据集在图根目录下按 `<subset>/<dataset>/` 隔离，汇总 CSV 与图片一起写入汇总根目录下的 `<subset>/`。标题和表格绑定所选划分。历史正式图目录保持只读。

统一训练和验证命令不做 TEST 评估。获得明确授权后，基准入口 `uncertainty.training.baseline` 的 `--finalize-test` 可加载同一输出目录下已经选定的权重，无需重训。重复请求复用已保存的最终指标。DDM 仍须通过全部条件数值审查后才能最终评估。模型 3–17 的统一工作流止于验证。
