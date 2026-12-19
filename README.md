# Uncertainty

猴子主动探索、停止和路径选择任务的贝叶斯动态决策模型。

## 论文与方法

[研究方法](docs/methods.md) · [论文正文](docs/story.md) · [图片说明](docs/图片说明.md) · [幻灯片](docs/slides/README.md) · [复现脚本](scripts/README.md)

## 正式拟合

主模型为 **[信念引导搜索模型（Belief-Guided Search）](docs/methods.md#belief)**。主模型通过期望更新形成节点奖励信念，依据价值和不确定性引导探索，以确定性和注视次数判断停止，按树的三层分别加权价值与熵来选择路径。实验注册编号为 15，终点 STOP 和选择损失权重均为 1。

**混合基线（Hybrid，编号 17）** 只用当前位置和访问历史预测下一眼，维护与主模型相同的奖励信念，按自己的注视策略加权节点确定性。三个阶段联合训练，独立估计全部参数。详见[模型定义和比较口径](docs/methods.md#hybrid)。

两只猴子分别拟合 No mask、c=1、低对比度联合组（0.25、0.125、0.0625），每个模型有六套参数。两种模型使用相同的训练和验证 trial，保留历史归档。

```bash
conda activate BayesianBrain
python scripts/fit/step1_fit_belief_search.py --workers 3 --device cuda
python scripts/fit/step2_fit_hybrid.py --workers 3 --device cuda
python scripts/fit/step6_verify_model_fits.py --all --replay
```

前两条 Python 命令分别补齐主模型和 Hybrid 的缺失拟合，已有结果只回放。最后一条配对核验，默认不写入汇总。五组模型的入口和汇总更新方法见[拟合与验证](scripts/fit/README.md)。

## 正式模拟

运行 `python scripts/simulation/simulate_formal.py` 可在 [data/simulation/](data/simulation/README.md) 生成两种模型的验证轨迹，每个任务各 128 次。主模型和混合基线给定奖励布局自主探索、停止和选择。可用 `--belief-only` 或 `--hybrid-only` 单独运行，随机流与同时运行一致。已有模拟可指定新的 `--output` 目录复现。图 3、4 的行为对照使用全量任务，图 5 的行为对照使用 Mask 验证任务。每个任务固定取第一条轨迹，详见[闭环模拟与样本定义](docs/methods.md#simulation)。

## 正式流程与参考模型

| 模型 | 正式拟合数 | 目录 |
|---|---:|---|
| 15 Belief-Guided Search | 6 | `data/fits/belief_search/` |
| 17 Hybrid | 6 | `data/fits/hybrid/` |
| [History Choice](docs/methods.md#history-choice) | 6 | `data/fits/history_choice/` |
| [History STOP](docs/methods.md#history-stop) | 10 | `data/fits/history_stop/` |
| [去掉 STOP 损失的补充实验](docs/methods.md#no-stop) | 14 | `data/fits/belief_search_no_stop/` |

[模型注册表](configs/experiments/registry.yaml)枚举三阶段拟合任务。模型 1 非 DDM、2 [联合扩散](src/uncertainty/models/diffusion_race.md)、12 [采样更新](scripts/fit/README.md#sampled)保留重拟合能力。三者共 22 个可选任务，不再保留原拟合归档。眼动质量检查和形状分析独立保留。[参数恢复实验](scripts/additional/parameter_recovery/README.md)保留 Xixi5 版本的结果，未随 Xixi15 迁移重新拟合。

## 常用命令

在项目根目录激活 `BayesianBrain` 环境。下列命令列出任务并只读检查正式结果。完整回放需要兼容的 CUDA 环境。

```bash
conda activate BayesianBrain
export PYTHONPATH=src:.
python scripts/fit/fit_batch.py --list
python scripts/fit/step6_verify_model_fits.py --all
python scripts/fit/step6_verify_model_fits.py --paper --replay
```

参考模型的[统一入口和示例](scripts/README.md)支持单任务、批量和小样本检查。单任务用原命令加 `--resume` 续训，批量命令自动识别完整断点。复用前检查训练设置、划分、输入与权重指纹和最优轮次。变更配置或训练轮数时使用独立输出目录。详见[验证步骤](scripts/fit/README.md)。

## 代码分工

| 位置 | 职责 |
|---|---|
| [task](src/uncertainty/task)、[data](src/uncertainty/data) | 任务几何、路径、试次合法性、预处理、划分与张量 |
| [信念](src/uncertainty/models/belief.py)、[决策](src/uncertainty/models/bayesian.py) | 观测、记忆、期望和采样递推、路径分布、注视、停止与选择 |
| [models](src/uncertainty/models) | 三阶段模型、扩散竞争、Hybrid 的历史策略和独立选择与停止对照 |
| [training](src/uncertainty/training)、[kernels](src/uncertainty/kernels) | 批处理、损失、优化、断点与 FP64 内核 |
| [simulation](src/uncertainty/simulation)、[evaluation](src/uncertainty/evaluation) | 闭环模拟、预测、评分和数值核查 |
| [experiments](src/uncertainty/experiments)、[configs](configs) | 实验编号、数据组合、初值、协议、归档及运行调度 |
| [scripts](scripts/) | 预处理、拟合、模拟、统计分析与绘图 |
| [独立研究](scripts/additional/README.md) | 参数恢复、刺激形状相似性与眼动质量检查 |
| [tests](tests) | 单元、集成和数值回归测试 |

[统计分析](scripts/analysis/README.md)和[绘图](scripts/plot/README.md)分别按图 1–5 组织。运行 `PYTHONPATH=src:. python -m scripts.plot 3` 可从已有表格重画图 3。

[命令行入口](scripts/README.md)负责组织流程。核心包按实验调度、训练、模型的顺序调用，不依赖论文脚本。新增拟合任务时，在注册表中指定条件组合，由 [jobs.py](src/uncertainty/experiments/jobs.py) 分派任务，[records.py](src/uncertainty/experiments/records.py) 核对归档。[checkpoint.py](src/uncertainty/training/checkpoint.py) 读写权重与断点，[integrity.py](src/uncertainty/training/integrity.py) 校验配置和训练状态。

`--all` 检查主模型与 Hybrid 的 12 份拟合。`--paper --replay` 覆盖全部 42 份正式拟合。两者都不重新评估测试集。只需预览论文图时，运行 `UNCERTAINTY_PAPER_FIGURES="$(mktemp -d)" PYTHONPATH=src:. python -m scripts.plot`，从已有统计表生成临时副本。

## 模型 1 非 DDM 基准

| 决策 | 输入与结构 |
|---|---|
| 注视 | 14个节点均值、14个归一化熵、15维上一位置one-hot；43→14线性，有bias |
| STOP | 28个节点统计；28→16（tanh）→2，隐藏层有bias、输出层无bias |
| 选择 | 终点28个节点统计；28→8线性，无bias |

无遗忘categorical belief；观测与三套读出联合训练，共1339个参数，float64。STOP和choice不读取时间或位置。choice权重与STOP输出权重从零初始化。预处理、模型和模拟统一使用实际BHV几何，末端边水平或垂直。

loss为注视CE/(batch大小×TRAIN平均注视次数)＋完整停止时刻NLL/trial＋选择CE/trial＋0.01gamma，不做类别加权。见[基准模型](src/uncertainty/models/baseline.py)和[训练协议](src/uncertainty/training/baseline.py)。

## 数据与划分

正式数据为 Xixi BHV 和 Yaya MVB 各四种 contrast，另加 Xixi15 和 Yaya20。No mask 和 c=1 分开处理。Yaya Mask 只纳入 reveal_radius=2.4 的合法 trial。每个数据集内合并日期后，使用 seed 1234 随机按 trial 划分 70/15/15。主数据的训练和验证 ID 按顺序校验，见 [划分摘要](configs/trial_splits.json)。这种划分衡量同批 session 内的留出预测。

[预处理流程](scripts/preprocessing/README.md)按顺序列出注视与试次提取、眼动质控、数据划分和试次汇总。读取 MATLAB table 需要可调用的 `matlab` 命令。Xixi15 的 15 个场次共有 11,636 个有效试次，训练、验证、测试分别为 8,145、1,745、1,746。详见[数据统计](data/paper/datasets.csv)、[任务定义](docs/methods.md#task)和[眼动处理](docs/methods.md#eye)。



## 验证

```bash
PYTHONPATH=src:. python scripts/fit/fit_single_model.py --model-id 1 --monkey xixi --group Xixi15_dedup --device cpu --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

测试覆盖belief更新、联合梯度与mask、固定读出结构、checkpoint、模拟、数据筛选划分、眼动处理和结果目录。
