# 代码结构与迁移

在仓库根目录运行 `python scripts/fit/fit_batch.py --list`。正式三阶段模型 15 和 17 各有六份拟合。1、2、12 是可选的重拟合任务，清理后显示为零份属于正常状态。

## 一次拟合如何运行

1. [命令入口](../scripts/fit/fit_single_model.py)接收模型编号、猴子、训练组和设备。[实验表](../configs/experiments/registry.yaml)给出更新方式、Choice 参数化和损失权重。[任务调度](../src/uncertainty/experiments/jobs.py)解析一份参数对应哪些条件。批处理调用相同入口，最多三个独立进程。
2. [数据层](../src/uncertainty/data)把处理后的合法 trial 转为张量。训练和验证 ID 按冻结顺序校验。十个主数据集有 [ID 摘要](../configs/trial_splits.json)，Yaya BHV 补充批次沿用各自存档划分。新拟合还保存训练和验证的节点奖励、注视、长度、路径和 ID 的内容摘要。
3. [信念](../src/uncertainty/models/belief.py)从中心开始更新节点价值分布，提供期望更新、采样、熵、归一化和路径卷积。[BayesianSearch](../src/uncertainty/models/bayesian.py) 的 `forward` 计算给定历史下的三项分布，`loss` 处理变长序列、终点与多链似然。`readout` 也供逐步模拟使用。
4. [训练](../src/uncertainty/training)按模型分别处理单条件、条件平衡联合优化和多链 CUDA Graph。归一化、训练权重、验证选轮、随机流及各分支的运算顺序沿用原协议。共享部分包括批次采样、状态保存和基础损失。[加速内核](../src/uncertainty/kernels)独立于模型定义。
5. [评估](../src/uncertainty/evaluation)负责给定真实注视历史的预测与评分。[模拟](../src/uncertainty/simulation)只接收任务布局，闭环生成下一眼、停止时刻和路径。验证模拟与原任务按 ID 配对。
6. [逐图分析与绘图](../scripts/README.md)按图号组织，[分析](../scripts/analysis/README.md)产出统计表，[绘图](../scripts/plot/README.md)只消费表格及固定任务几何。分析工具和绘图样式分别位于各自的 `shared/`。图 5 补充分析随图 5 管理。各图的统计口径见[图片说明](图片说明.md)。参数恢复、形状相似性和眼动质量检查归入[独立研究](../scripts/additional/README.md)。

## 代码调用约定

- `jobs(number, monkey, group)` 从配置枚举任务。`job.path()` 定位默认训练输出，`job.path(root)` 定位自定义输出。参考模型的 `job.archive` 只标识历史保护路径，不表示文件存在。加载重新拟合的参考模型时向 `load_job` 传入训练输出根目录。
- `Belief.forward` 用完整观测矩阵做期望更新，`Belief.sequence` 处理固定端点的期望或采样更新。路径概率通过 `path_distribution(beliefs, model.path)` 计算。三个预计算张量沿用原来的权重键。
- 非 DDM 与扩散模型的训练直接调用 `joint_loss(model, outputs, batch, train_mean_length)`。联合扩散模型和单条件视图都由 `DiffusionRace` 实现，后者由 `condition_snapshot` 提取。
- 批量行为模拟返回 `fixations`、`lengths`、`choice`、`truncated` 四个 NumPy 数组。到达步数上限时，12、15、17 未停止的试次保留 −1，1、2 保留强制选择。DDM 的完整证据分析沿用八字段存档，设置 `record_states=False` 时只生成行为。

## 核心文件

| 工作 | 入口与边界 |
|---|---|
| 任务与试次 | [几何](../src/uncertainty/task/geometry.py)提供合法候选和父节点。[试次](../src/uncertainty/task/trials.py)提取真实转移，排除首眼、填充和当前位置。图 2d 与 3c 在相同候选上排名 |
| 主模型与 Hybrid | [初始化、拟合和选轮](../src/uncertainty/training/bayesian.py)复用同一训练流程。[历史策略](../src/uncertainty/models/history.py)仅改变 Hybrid 的下一眼分布，STOP 读取它自己的策略 |
| 历史对照 | [独立训练](../src/uncertainty/training/history.py)分别拟合选择与停止，[评分](../src/uncertainty/evaluation/metrics.py)统一处理准确率、NLL 与 AUC |
| 参考模型 | [非 DDM](../src/uncertainty/models/baseline.py)和[联合 DDM](../src/uncertainty/models/diffusion.py)独立构建，共用原始信念特征与目标函数。[首次越界求解](../src/uncertainty/models/first_passage.py)单独维护 |
| 结果核对 | [权重与断点](../src/uncertainty/training/checkpoint.py)、[完整性](../src/uncertainty/training/integrity.py)、[单模型及配对回放](../src/uncertainty/evaluation/verification.py) |

## 结果和复现

- [数据集](../configs/datasets.yaml)、[几何](../configs/task.yaml)、[模型](../configs/models)和[训练](../configs/training)分别配置。[加载器](../src/uncertainty/config.py)为每次调用提供独立副本，改变一次运行的配置不会改动后续任务。
- 新训练输出见 [data/fits](../data/fits/README.md)。重复提交时先核对训练设置、最佳轮次和输入指纹。已有正式结果及历史保护目录不得覆盖。
- [验证入口](../scripts/fit/step6_verify_model_fits.py)使用 `--all` 配对检查两种三阶段模型，`--paper` 同时检查 History Choice、History STOP 和无 STOP 模型。`--replay` 额外逐项对比三阶段验证预测。
- 图 5 补充模型 `GazeChoice` 在 [bayesian.py](../src/uncertainty/models/bayesian.py)，[训练与权重加载](../src/uncertainty/training/belief_without_stop.py)和[后续分析](../scripts/analysis/figure5/supp/without_stop_loss/)分开。
- [正式模拟](../scripts/simulation/simulate_formal.py)只使用正式模型及相同的验证任务。已有输出可用 `--output` 指定新的目录复核。
- [命令行脚本](../scripts/README.md)负责参数解析。[批量调度](../scripts/fit/fit_batch.py)调用[单任务入口](../scripts/fit/fit_single_model.py)，通过 [jobs.py](../src/uncertainty/experiments/jobs.py) 选择模型并分派训练。[records.py](../src/uncertainty/experiments/records.py) 核对任务身份、判断复用条件并加载已选权重。[paths.py](../src/uncertainty/paths.py) 统一生成基准、扩散和验证结果路径，保护历史目录。训练代码不依赖实验注册表或调度模块。模型 12、15、17 的三层选择与单位损失权重固定，加载时仍校验归档配置。
- 参考模型 2 的[数值检查](../src/uncertainty/evaluation/diffusion_audit.py)只读取验证集。检查全部条件相对加密网格的预测差异及尾部质量。任何条件缺失或未通过都不能进入最终评估。


## 预测、评分与复核

- [预测](../src/uncertainty/evaluation/prediction.py)按真实历史回放。模型 1、2 只评分时省去信念轨迹的 CPU 副本，分析调用 `predict` 仍默认返回完整信念。12、15、17 的选轮和最终回放沿用各自的随机流，保留张量精度和缓存字段。
- 模型 12、15、17 的 `model.predict` 和 `replay` 返回同一种字典，按 `fixation_log_probabilities`、`stop_log_probabilities`、`choice_log_probabilities`、`ess` 取值。张量留在原设备上，直到计算 NumPy 指标或导出结果。
- [评分](../src/uncertainty/evaluation/metrics.py)中，`fixation_metrics` 从首眼开始计算全部有效注视。`matched_transitions` 从第二眼开始，在排除当前位置的 13 个候选中重新归一化。两者使用相同的稳定排序。`stop_events` 提取截至停止时刻的有效决策，供 ROC-AUC、I/D AUC 和论文重采样使用。
- [实验记录](../src/uncertainty/experiments/records.py)中的 `stored_scores` 读取不同格式的已存分数。[核验](../src/uncertainty/evaluation/verification.py)中的 `verify_predictions` 核对试次、标签、概率和重新计算的指标。配对核验先检查数据身份，再用同一份记录回放。

## 检查、恢复和评估

### 模型身份

训练复用以请求的模型、任务配置、数据选择、条件顺序、初始化、训练超参数及种子为准。新文件记录实际 TRAIN 和 VALIDATION 输入内容的 SHA-256，以及最佳权重的 SHA-256。校验包括权重键、形状、精度、有限值、参数量、历史长度、逐轮编号和最优验证分数。DDM 审查加密时保留原训练配置，回放只允许预定的网格变化。

部分历史归档早于输入指纹机制。只读核查使用可用的配置、划分、权重和历史验证记录，完整回放再比对验证指标或缓存。没有指纹的文件不能作为新实验已完成的依据。程序不会向归档补写指纹。

### 训练中断

| 编号 | 可恢复状态 | 保存时机 |
|---|---|---|
| 1 | `<dataset>_seed-<seed>.training.pt` | 每轮结束 |
| 2 | `training_state.pt` | 验证轮及正常退出时 |
| 12、15、17 | `progress.pt`，完成后移至 `last.pt` | 首轮、每 25 轮、手动停止和末轮 |

训练状态包含当前权重、Adam、随机数状态、训练历史和验证最优权重。早停模型另存判断早停所需的分数与轮次。采样模型保存独立的感知随机流。恢复从最近一次成功写入的轮次继续，崩溃时尚未写入的轮次会重新计算。

1. 在该拟合目录创建 `STOP` 可请求在轮末安全停止。停止后保留断点，续训前移除 `STOP`。续训会在加载权重前核对 Adam 参数组、参数编号及各参数的步数和动量，缺失或多出的状态会中止恢复。批处理将提前停止的任务报告为未完成。提前中断不会触发最终评估。
2. 单任务沿用原模型编号、分组、设备、总轮数和输出目录，在 `scripts/fit/fit_single_model.py` 命令后加 `--resume`。批处理 `scripts/fit/fit_batch.py` 自动检测完整状态。总轮数是原计划的上限。
3. 若只剩 `.progress.joblib` 或配置、输入、权重校验失败，程序拒绝续训。保留现场，在独立目录建立新实验。已完成最终评估的结果禁止续训。

### 数据与图

`load_dataset` 保留完整的划分标识，默认仅构造非 TEST 子集。调用者需要显式指定 `subsets_to_load` 才会构造 TEST。绘制观测函数时直接从任务配置创建几何。

绘图从已有面板、统计表或正式缓存读取数据。训练与常规验证不打开 TEST。重建锁定的测试预测表需要单独授权。
