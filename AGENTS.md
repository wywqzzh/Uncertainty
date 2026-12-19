# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

## 当前保留范围

[实验注册表](configs/experiments/registry.yaml)保留 15 和 17 共 12 份正式三阶段拟合。编号 1、2、12 的 22 个任务只用于可选重拟合，旧归档不再提供。用 `python scripts/fit/fit_batch.py --list` 查看。保持原编号，不恢复已删除实验、旧 checkpoint 入口和历史对比流程。

- 论文主模型 15 Belief-Guided Search 和 17 Hybrid 分别读取 `data/fits/belief_search/` 和 `data/fits/hybrid/`。History Choice、History STOP、去掉 STOP 损失的补充分析和正式模拟单独管理。
- 参考模型为 1 非 DDM（含 Yaya BHV 补充批次）、2 有遗忘 F8-8 DDM、12 K=8 采样更新。保留共享观测器、扩散决策模型和独立首次越界求解器。
- 12、15、17 每只猴子 No mask 与 c=1 分别拟合，三个低 contrast 联合拟合。固定 q_near=1、a_far=0，STOP 使用两项确定性和正时间系数，按深度加权选择，终点 STOP 和选择的损失权重为 1。15、17 用期望更新，17 用自身的 Tree＋History 策略预测眼动并计算 STOP 的策略权重。
- 已删除独立一阶转移和独立 Tree＋History，不恢复其拟合器、权重或模拟入口。保留 Hybrid 的 185 个注视参数及配置标识 `tree_history`。主模型与 Hybrid 独立验证，配对比较须先核对 15 和 17 的划分、输入指纹与试次顺序。计算真实转移使用 `task/trials.py` 的 `transition_events`，从第二眼开始在排除当前位置的 13 个目标上稳定排序。正式模拟保留原随机流，15 用第一个，17 用第三个。

保留权重、配置、划分、缓存预测、模拟和图保持原值；不重拟合或读取TEST。
原始与processed数据、历史bak、正式论文图与补充图、当前幻灯片 `docs/slides/` 不改写。
节点均值(mu-3.5)/2.5，路径均值(mu_path-10.5)/7.5；两项STOP公式不变。
无遗忘DDM的旧代码和数据此前已删除，已有历史对比图和slides仍保留。

## 模型与数据约定

核心在 `src/uncertainty/`，信念更新和路径分布集中在 `models/belief.py`，三阶段决策及似然在 `models/bayesian.py`，Hybrid 策略与历史对照在 `models/history.py`。模型不导入训练、实验调度、分析或脚本。按功能组织文件，避免为单个公式拆文件、只转发调用的兼容层、只有字段的包装类及模拟命令行参数对象。不依赖已删除的旧包。配置在 `configs/`，正式拟合入口在 `scripts/fit/`，参考模型也使用 `scripts/fit/fit_single_model.py` 或 `scripts/fit/fit_batch.py`，正式模拟在 `scripts/simulation/`，论文分析和绘图分别在 `scripts/analysis/` 和 `scripts/plot/`。

- 同一机制的不同条件、参数个数和固定端点通过配置表达。单条件回放使用标量 γ，联合模型和按条件索引的模型使用 γ 向量，即使该组只有一个条件也保留向量维度。
- `Belief` 统一处理观测、记忆、更新、统计和特征。路径分布用 `path_distribution` 计算，保留 `path.*` 三个固定张量的键与精度。模型 1、2 的训练直接调用 `joint_loss(model, outputs, batch, train_mean_length)`。
- 依赖方向为 `experiments/ → training/ → models/`。训练代码不导入实验调度或注册表。`experiments/jobs.py` 负责登记和分派任务，`experiments/records.py` 负责按任务核验、加载和判断复用。`training/checkpoint.py` 负责权重、结果和断点读写，`training/integrity.py` 只校验状态、配置与训练历史。归档保护和通用路径规则统一放在 `paths.py`。
- 实验设置使用注册表字典。`jobs()` 直接枚举模型、猴子和数据组，`Job.path()` 负责路径生成。不从权重路径反推任务。
- 批量行为模拟返回 NumPy 数组字典，键为 `fixations`、`lengths`、`choice`、`truncated`。保留各模型原有的截断规则与随机数顺序。DDM 完整状态仍用八字段 `BoundarySimulation`，磁盘字段 `choices` 保持不变。只有需要轨迹时才记录完整状态。

实际BHV几何：末端边水平/垂直，预处理、模型、模拟共用make_geometry(scale, layout="bhv")。
外部有效fixation为1..14，中心为几何索引0，不进入有效fixation序列。
node_values长度14，chosen_path为任务定义的长度3合法路径，不改编号及路径顺序。
仅用choice_valid=True的trial拟合；模拟与机制分析使用同一批合法配对任务。
trial长度不同，padding必须mask；零次注视只训练STOP和choice。

正式十份数据为Xixi BHV四contrast、Yaya MVB四contrast、Xixi15与Yaya20。Xixi No mask 使用 Xixi15 的 15 个场次。参数恢复实验保留原数据版本。
Yaya BHV四份是补充批次，不替换MVB。No mask/reference是第五个独立条件，不与c1合并。
seed1234，合法trial汇集后随机70/15/15划分，Yaya mask仅reveal_radius=2.4。
训练不读取真实未来注视、最终长度或选择；lengths只用于mask和定位终点。
TEST不选epoch或调整机制；原始及processed数据、bak不随模型清理修改。

## 可选非 DDM 基准

无遗忘14×6 categorical belief；先中心观察，再按真实历史更新。
注视43→14线性：14均值、14归一化节点熵、15上一位置one-hot。
STOP独立28→16(tanh)→2，隐藏有bias、输出无bias，不读时间/位置。
choice终点28→8线性，无输出bias、零权重初始化。共1339参数、float64，全部联合优化。
loss=注视CE/(batch大小×TRAIN平均次数)+完整停止时刻NLL/trial+choice CE/trial+.01gamma。
无类别权重、时间项或margin。Adam lr.001、batch128、clip5、最多1500轮、patience100。
验证分数为注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial；已有结果默认跳过。
随机模拟seed1234、max_fixations30；只输入奖励设置，闭环生成注视、STOP和choice。

## 可选联合 F8-8

使用同一个 `DiffusionRace` 和 `Belief` 构造联合模型与单条件视图。保留 `FirstPassageRace` 求解器、概率参数化和 `bayesian-dynamic-decision-joint-contrast-race-v1` 格式。
每猴五条件共享q_near、a_far、注视43→14、分数28→8(tanh)→8(tanh)→8、边界及rho；
只有五gamma按条件不同，另共享可学习记忆保持率r。参数1002，float64。
v_t=s_t-rho*s_(t-1)，初始前分数0；扩散尺度固定1、无泄漏，跨路径/区间共享可学习固定正边界。
首次越界同时决定STOP与路径；区间长度1不代表真实一秒。
每次Adam更新五条件各128 TRAIN等权，较小条件用完重洗牌，epoch更新数依最大TRAIN量计算。
训练从配置和冻结划分初始化，独立于基准权重；默认1500轮、patience100、每5轮验证。
loss沿用完整停止时刻与choice似然，gamma正则.01mean(gamma)；验证NLL等权选epoch。

保留模型的权重键、注册顺序、数值精度和正式结果。扩散模型的条件视图只用于回放或模拟，不独立拟合或保存。保留首次越界数学测试与 `evaluation/diffusion_audit.py` 的验证集网格检查。193/48 训练网格对 769/96 参考网格核验，必要时统一加密一次，不改参数或选中轮次。所有条件通过后仍须用户单独授权才能评估 TEST。

[独立研究](scripts/additional/README.md)下的 `parameter_recovery/`、`shape_similarity/`、`eye_quality/` 分别负责参数恢复、刺激形状相似性和 Yaya MVB 眼动质检。保留其代码、测试、原结果目录和人工标注。正文和补充图的流程不依赖这些模块。保留图 5 去掉 STOP 损失的拟合、统计和绘图依赖。不要因参考模型没有归档而自动启动拟合。

## 论文拟合入口

- [拟合脚本](scripts/fit/README.md)按步骤编号。第 1、2 步分别拟合 15、17，各六份。第 3、4 步独立拟合 History Choice 六份和 History STOP 十份。第 5 步只拟合注视和选择，种子 1234 覆盖六组，1235 和 1236 仅覆盖两只猴子的 c1、low，共十四份。各自支持 `--verify-only`。
- 第 5 步的 `GazeChoice` 在 `models/bayesian.py`，训练与冻结权重加载在 `training/belief_without_stop.py`。后续统计在 `scripts/analysis/figure5/supp/without_stop_loss/`，诊断图在 `scripts/plot/figure5/supp/without_stop_loss/`。参数恢复独立运行。
- 第 6 步 `scripts/fit/step6_verify_model_fits.py --all` 仅配对核验 15、17。`--paper` 覆盖全部 42 份论文拟合。默认只读，缺失结果不得触发训练。只有显式指定 `--write-summary` 并完成配对回放才更新三阶段汇总。

## 新实验的结果保护

- 已有归档只读，新训练写入 `data/fits/`。禁止把没有数据指纹的旧权重当作新实验的续训状态。新任务复用前核对 schema、配置、划分、训练与验证数据指纹、权重、选轮历史。
- `scripts/fit/fit_batch.py` 根据完整训练状态自动续训，单任务使用 `scripts/fit/fit_single_model.py --resume`。手动停止在运行目录创建 STOP。恢复前移除 STOP，保留原参数、设备和总轮数。仅有权重时不得自动从头训练。
- `load_dataset` 默认不构造 TEST 子集。基准预测图和汇总默认 validation，按 train、validation、test 分目录。不得因绘图而触发 TEST 评估。只有获得用户明确授权才运行最终评估。
- 训练流程修改时，用合成数据检查连续训练和断点恢复一致，运行 `python scripts/fit/step6_verify_model_fits.py --all`。有原设备时运行 `python scripts/fit/step6_verify_model_fits.py --paper --replay` 核对验证预测，并在临时目录单独重放验证模拟。独立历史对照及完整验证模拟的检查见 [拟合核验](scripts/fit/README.md)和[模拟说明](data/simulation/README.md)。性能对照保持设备、cuBLAS 配置、批次与随机流一致。

## 论文分析与绘图

`docs/` 只保留[研究方法](docs/methods.md)、[论文正文](docs/story.md)、[图片说明](docs/图片说明.md)和[幻灯片](docs/slides/README.md)。任务定义、信念模型、对照模型和逐图统计以实现为准，修改筛选、参数、损失、模拟或推断时同步更新研究方法。正文陈述研究问题和结果，图片说明记录图注、样本与面板入口。

复现命令随对应脚本维护。参考模型的[扩散求解](src/uncertainty/models/diffusion_race.md)、[采样更新](scripts/fit/README.md#sampled)和独立的[参数恢复实验](scripts/additional/parameter_recovery/README.md)分别随实现或实验目录维护。

- [统计分析](scripts/analysis/README.md)按 `scripts/analysis/figureN/step序号_功能.py` 组织。样本筛选、模型回放、统计检验、回归、区间与重采样均在分析端完成。只保存数据，不导入绘图模块。
- [绘图](scripts/plot/README.md)按 `scripts/plot/figureN/` 组织。只读统计表和固定任务几何，生成面板、合图和合订本。不加载模型、试次、模拟或运行分析，不改写统计表。两边的补充内容分别放在本图的 `supp/`，复用代码分别放在各自的 `shared/`。共同路径和条件顺序在 `scripts/paper.py`。
- 只有单独授权后才可用 `scripts.analysis.shared.prediction_tables --evaluate-test` 在新目录生成图 2d 与图 3a–c 的配对表。重画仅使用冻结表。全量行为分析与全量模拟会涉及留出任务，清理与回归核对时不运行。
- 回归检查用 `UNCERTAINTY_PAPER_FIGURES` 指向临时目录再运行 `python -m scripts.plot`。重算允许的统计时另设 `UNCERTAINTY_PAPER_DATA`。无 STOP 损失补充实验的统计与诊断图分别用 `UNCERTAINTY_STOP_DATA` 和 `UNCERTAINTY_STOP_FIGURES` 隔离。

## 开发与验证

KISS；避免不必要抽象、防御与兼容层。路径用pathlib，随机过程暴露seed。
清理前后保留模型的权重、回放、loss、模拟和指标必须数值一致，不重拟合或重新打开TEST。
数学、loss或任务定义变更同步文档与数值测试。交付运行相关测试、CLI帮助与smoke-test。
不提交缓存、临时文件或拟合输出；不自动提交现有工作区。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/fit/fit_single_model.py --model-id 1 --monkey xixi --group Xixi15_dedup --device cpu --smoke-test
PYTHONPATH=src:. python scripts/fit/fit_single_model.py --model-id 2 --monkey xixi --group joint --device cpu --smoke-test
PYTHONPATH=src:. python scripts/fit/fit_single_model.py --model-id 12 --monkey xixi --group c1 --device cpu --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

## 清理约束

保留模型批量/单步回放、loss、固定seed模拟须与清理前一致。
不得按文件名误删共用模块；不自动提交，不重拟合，不重新打开TEST。
