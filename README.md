# Uncertainty

猴子主动探索、停止和路径选择任务的贝叶斯动态决策模型。

## 新论文

[论文图目录](paper/README.md) · [图 1 任务与探索行为](paper/figure1/README.md)

## 正式拟合

主模型为 **信念引导搜索模型（Belief-Guided Search）**，眼动基线为 [Tree＋History](docs/tree_history_search.md)。主模型通过期望更新形成节点奖励信念，依据价值和不确定性引导探索，以确定性和注视次数判断停止，按树的三层分别加权价值与熵来选择路径。实验注册编号为 15，终点 STOP 和选择损失权重均为 1。

**混合基线（Hybrid，编号 17）** 只用当前位置和访问历史预测下一眼，维护与主模型相同的奖励信念，按自己的注视策略加权节点确定性。三个阶段联合训练，独立估计全部参数。详见[模型定义和比较口径](docs/hybrid.md)。

两只猴子分别拟合 No mask、c=1、低对比度联合组（0.25、0.125、0.0625），每个模型有六套参数。三种模型使用相同的训练和验证 trial，保留历史归档。

```bash
conda activate BayesianBrain
python scripts/fit_formal.py --workers 3 --device cuda
python scripts/fit_formal.py --verify-only --device cuda
```

第一条 Python 命令并行运行主模型、混合基线和 CPU 树模型，复核已有拟合并生成[正式验证汇总](data/fits/README.md)。第二条只读回放。两条命令均不评估 TEST。

## 正式模拟

运行 `python scripts/simulate_formal.py` 可在 [data/simulation/](data/simulation/README.md) 生成三种模型的验证轨迹，每个任务各 128 次。主模型和混合基线给定奖励布局自主探索、停止和选择。可以用 `--hybrid-only` 仅补充混合基线。Tree＋History 只固定真实注视长度，第一眼从训练集分布抽取，随后依据模拟历史生成。已有模拟可指定新的 `--output` 目录复现。

## 模型与结果

当前三阶段模型有 **17 种设置、98 份拟合**。编号区分更新方式、选择读出和损失权重。一阶转移和[树搜索基线](docs/tree_history_search.md)单独统计。历史归档和冻结部分参数的 STOP 分析不计入拟合数。

| 编号 | 模型或更新方式 | 选择 | 终点 STOP 与选择权重 | 拟合份数 |
|---|---|---|---:|---:|
| 1 | 非 DDM 基准 | 28→8 线性 | 1 | 14 |
| 2 | 有遗忘 F8-8 DDM | 首次越界 | 1 | 2 |
| 3 | 最优路径后验概率 | 后验概率直接读出 | 1 | 4 |
| 4–6 | 标准期望更新 | 路径、深度、节点 | 1 | 12 |
| 7 | 固定观测端点的期望更新 | 路径 | 2 | 6 |
| 8–10 | K=8 采样更新 | 路径、深度、节点 | 2 | 18 |
| 11–13 | K=8 采样更新 | 路径、深度、节点 | 1 | 18 |
| 14–16 | 固定观测端点的期望更新 | 路径、深度、节点 | 1 | 18 |
| 17 | Hybrid，树与历史引导探索，期望更新 | 深度 | 1 | 6 |

同一行的三个编号依次对应路径均值与熵、按三层共享的六个权重、按 14 个节点区分的 28 个权重。模型 1 单条件拟合，包含补充的 Yaya BHV。模型 2 每只猴子五条件联合拟合。模型 3–6 将 No mask 单拟合，四个 Mask 联合拟合，STOP 使用两项确定性。模型 7–17 固定近端和远端参数，STOP 增加正的时间项，No mask 和 c=1 分别独立拟合，其余三个条件联合拟合。

[实验配置](configs/experiments/registry.yaml)登记 17 种三阶段模型的编号、选择方式、更新方式、权重和归档位置。已保存的拟合、验证缓存、模拟、论文图和 slides 均保留原路径。新拟合默认写到 [data/fits/](data/fits/README.md)。

## 常用命令

在项目根目录激活 `BayesianBrain` 环境。以下命令只读已有结果，最后一条需要原拟合设备和兼容的 CUDA 环境。

```bash
conda activate BayesianBrain
export PYTHONPATH=src:.
python scripts/run.py --list
python scripts/analyze.py --models 1 6 13 16
python scripts/verify.py --all
python scripts/verify.py --all --replay
```

`analyze.py` 汇总 10 个正式条件的验证结果，每个条件等权。各条件的综合分数等于每次注视 NLL、每 trial 停止时刻 NLL 及每 trial 选择 NLL 之和。模型 1 的四份 Yaya BHV 补充数据纳入完整核查，排除在跨模型均值之外。详见[数值与性能验证](docs/refactor_validation.md)。

下列命令依次演示小批量检查、查看批处理命令、验证回放、模拟和行为图。前两条不会写入训练结果。后两条将创建新的模拟和图。

```bash
python scripts/fit.py --model-id 13 --monkey xixi --group low --device cpu --smoke-test
python scripts/run.py --model-id 13 --workers 3 --dry-run
python scripts/evaluate.py --model-id 13 --monkey xixi --group low --limit 16
python scripts/simulate.py --model-id 13 --monkey xixi --group low --limit 16
python scripts/plot.py --recompute --output figures/validation_behavior
```

训练组按模型确定。模型 1 使用完整数据集名称，模型 2 使用 `joint`，模型 3–6 使用 `mask` 或 `no_mask`，模型 7–17 使用 `no_mask`、`c1` 或 `low`。批处理最多并行三个独立训练进程。移除 `--dry-run` 会实际训练。统一入口只训练和验证，不触发 TEST。模型 2–17 从处理后数据和固定划分初始化，不依赖其他模型先训练。模型 1–17 的新拟合都支持从完整训练状态恢复。详见[检查、恢复和评估](docs/architecture.md#检查恢复和评估)。

### 安全复用和绘图

- 单个中断任务使用原命令加 `--resume`，批处理自动识别断点。手动创建过 `STOP` 时先移除该文件。只有最优参数时，程序保留文件并报告缺少训练状态。
- 复用前检查训练设置、划分、输入与权重指纹和最优轮次。历史归档沿用原记录，只用于回放。改变配置或训练上限时使用独立输出目录。
- 下列命令只画基准验证结果。单数据集图默认写入 `figures/baseline/validation/<dataset>/`，汇总图和 CSV 写入 `figures/baseline/summary/validation/`。训练集图可指定 `--subset train`。绘图不会执行最终评估。

```bash
python -m analysis.prediction.baseline --datasets Xixi5_dedup --device cpu
python -m analysis.parameters.baseline
```

## 代码分工

| 位置 | 职责 |
|---|---|
| [task](src/uncertainty/task)、[data](src/uncertainty/data) | 任务几何、路径、试次合法性、预处理、划分与张量 |
| [belief](src/uncertainty/belief)、[decision](src/uncertainty/decision) | 观测、记忆、期望和采样递推、路径分布、注视、停止与选择 |
| [models](src/uncertainty/models) | 三阶段模型、扩散竞争、一阶转移与树搜索 |
| [training](src/uncertainty/training)、[kernels](src/uncertainty/kernels) | 批处理、损失、优化、断点与 FP64 内核 |
| [simulation](src/uncertainty/simulation)、[evaluation](src/uncertainty/evaluation) | 闭环模拟、预测、评分和数值核查 |
| [experiments](src/uncertainty/experiments)、[configs](configs) | 实验编号、数据组合、初值、协议、归档及运行调度 |
| [scripts](scripts)、[analysis](analysis) | 命令入口、行为与模型比较 |
| [tests](tests) | 单元、集成和数值回归测试 |

旧包 `uncertainty.bayesian_dynamic_decision` 仅转发导入，保留历史对象的类路径。核心代码不从旧包、脚本、分析目录或论文图导入。常用历史 CLI 也保留薄入口。扩展模型时先读[架构与迁移说明](docs/architecture.md)。

- [采样和期望更新](docs/paired_updates.md)
- [十二模型行为比较](docs/behavior_comparison.md)
- [论文图说明](docs/paper_figure_plan.md)

## 历史记录

2026-12-03删除Xixi四mask独立拟合的12份checkpoint、模拟、逐trial预测及专属代码和图。
仅保留[历史对照记录](data/model_comparison/mask_independent_archive/README.md)：验证/TEST表、配置划分、哈希及一张综合图；不能恢复原权重。

2026-11-28按用户要求删除其他五条件联合试验、高斯模块及最优行为agent的代码、数据、图和专属文档。
唯一保留的五条件联合模型为有遗忘F8-8 DDM。不恢复删除的入口或兼容分支。
原始与processed数据、历史bak、正式非DDM、DDM、一阶转移、论文图和当前slides保持原样。
当前四模型对比和低contrast trial示例也保留。

模型说明：[联合DDM](docs/diffusion_race.md)、[归一化choice与两项确认STOP](docs/choice_observation.md)、
[后验概率＋两项确定性STOP](docs/posterior_confirmation.md)。
归一化模型已有用户授权的Xixi独立/联合mask TEST对照；不再笼统宣称所有TEST未打开。
本次清理不重新拟合或读取TEST。各保留模型权重、预测和模拟保持原值。
路径卷积位于 [belief/path.py](src/uncertainty/belief/path.py)，模拟和比较见 [analysis](analysis)。

## 模型 1 非 DDM 基准

| 决策 | 输入与结构 |
|---|---|
| 注视 | 14个节点均值、14个归一化熵、15维上一位置one-hot；43→14线性，有bias |
| STOP | 28个节点统计；28→16（tanh）→2，隐藏层有bias、输出层无bias |
| 选择 | 终点28个节点统计；28→8线性，无bias |

无遗忘categorical belief；观测与三套读出联合训练，共1339个参数，float64。STOP和choice不读取时间或位置。choice权重与STOP输出权重从零初始化。预处理、模型和模拟统一使用实际BHV几何，末端边水平或垂直。

loss为注视CE/(batch大小×TRAIN平均注视次数)＋完整停止时刻NLL/trial＋选择CE/trial＋0.01gamma，不做类别加权。公式见[中文模型说明](docs/bayesian_dynamic_decision_model.md)与[英文模型说明](docs/bayesian_dynamic_decision_model_en.md)。

## 数据与划分

正式数据为 Xixi BHV 和 Yaya MVB 各四种 contrast，另加 Xixi5 和 Yaya20。No mask 和 c=1 分开处理。Yaya Mask 只纳入 reveal_radius=2.4 的合法 trial。每个数据集内合并日期后，使用 seed 1234 随机按 trial 划分 70/15/15。主数据的训练和验证 ID 按顺序校验，见 [划分摘要](configs/trial_splits.json)。这种划分衡量同批 session 内的留出预测。

原始数据处理入口为 `python scripts/preprocess.py --help`。MATLAB table 需要可调用的 matlab 命令。已有的 Xixi5 直接读取，预处理入口不自动重建它。见[任务定义](docs/task.md)和[眼动处理](docs/eye_movement_processing.md)。

## 已归档的非 DDM 结果

```text
data/bayesian_dynamic_decision/
  <dataset>/
    <dataset>_seed-1234.joblib             # 参数、训练历史、划分和预测指标
    simulation/stochastic_maxfix-30_seed-1234.joblib
    observable/                          # 客观行为指标
    model_based/                         # 模型内部指标
  summary/                               # 三组数据的综合表
  provenance/                            # 本轮配置、来源hash和执行记录

figures/bayesian_dynamic_decision/
  <dataset>/                             # 每份14张图
  summary/                               # Xixi BHV、Yaya BHV、Yaya MVB三组综合图
```

schema为`bayesian-dynamic-decision-node-choice-mlp-stop-v1`，旧结构checkpoint不能加载为当前模型。历史正式预测图使用测试集，随机模拟使用全部合法配对任务、seed1234、最多30次注视。机制比较只保留all，包含训练trial，属于描述性检查。文件名1.x表示预测、2.x表示参数、3.x表示客观行为、4.x表示模型内部状态。定义见[机制比较](docs/mechanism_comparison.md)与[客观行为指标](docs/observable_behavior_metrics.md)。

旧结构的活动拟合、模拟和图在本轮完成验证后清理；既有bak只作历史归档，不参加当前汇总。眼动质控图、任务资料和形状混淆先验的生成脚本继续保留。

## 验证

```bash
PYTHONPATH=src:. python scripts/fit.py --model-id 1 --monkey xixi --group Xixi5_dedup --device cpu --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

测试覆盖belief更新、联合梯度与mask、固定读出结构、checkpoint、模拟、数据筛选划分、眼动处理和结果目录。
