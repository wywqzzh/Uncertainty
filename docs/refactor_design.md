# 主模型重构设计

**已实施。** 这里的签名用于说明职责，实际接口见[架构说明](architecture.md)，验证范围见[回归核查](refactor_validation.md)。

沿用最初的精简设计，去掉独立一阶转移、独立 Tree + History 两个模型及其专用训练入口。Hybrid 自己学习的历史探索策略归入 `models/history.py`。读者只需阅读 `models/belief.py` 和 `models/bayesian.py`，就能从一次注视追踪到下一眼、停止概率与最终路径选择。

## 1　目标目录

[src/uncertainty](../src/uncertainty/) 从 66 个实现文件合并为 32 个，省略 `__init__.py`。

```text
src/uncertainty/
├── config.py                  读取现有配置
├── paths.py                   结果路径及只读归档保护
├── task/
│   ├── geometry.py            树结构、坐标、距离、父子关系和合法目标
│   └── trials.py              试次校验、批处理和真实转移事件
├── data/
│   ├── preprocessing.py       原始数据处理
│   ├── eye_tracking.py        眼动事件提取
│   ├── datasets.py            数据集、条件分组与 TrialTensors
│   └── splits.py              数据划分、输入指纹
├── models/
│   ├── belief.py              观测、记忆、更新、节点统计与路径分布
│   ├── bayesian.py            12、15、17 的决策、预测与似然
│   ├── history.py             Hybrid 眼动策略、History Choice、History STOP
│   ├── baseline.py            1 非 DDM 基准
│   ├── diffusion.py           2 有遗忘 F8-8 DDM、联合模型与条件视图
│   └── first_passage.py       首次越界数值求解
├── training/
│   ├── bayesian.py            12、15、17 的初始化、优化与选轮
│   ├── baseline.py            非 DDM 训练
│   ├── diffusion.py           联合 DDM 训练与网格审查接口
│   ├── history.py             History Choice 和 History STOP 独立优化
│   ├── checkpoint.py          结果、权重、断点与随机状态的读写和恢复
│   ├── integrity.py           配置、权重、训练历史与指纹校验
│   └── cuda_graph.py          静态容量、图捕获和更新
├── simulation/
│   ├── bayesian.py            12、15、17 的闭环模拟
│   ├── baseline.py            非 DDM 单试次、批量与数据集模拟
│   ├── diffusion.py           扩散竞争模拟
│   └── formal.py              正式模拟的任务配对、种子和输出
├── evaluation/
│   ├── prediction.py          按真实历史回放、批量预测
│   ├── metrics.py             计分、AUC、按条件汇总
│   └── verification.py        单模型核查、配对比较、数值回归
├── experiments/
│   ├── jobs.py                实验注册、任务枚举与分派
│   └── records.py             任务身份校验、结果加载与复用
└── kernels/
    ├── belief.py              CUDA 信念递推与梯度
    └── path.py                CUDA 路径卷积与梯度
```

`scripts/fit/` 继续提供正式拟合命令，`scripts/legacy/` 只提供保留的参考模型入口。论文脚本维持 `scripts/figure1/` 至 `scripts/figure5/` 和 `scripts/shared/`。独立分析仍放在 `analysis/`。不在核心包里增加命令行解析、绘图或论文专用逻辑。

## 2　只删除两个独立模型

| 删除对象 | 专用实现 | 必须先迁出的共享部分 |
|---|---|---|
| 一阶转移 | `models/transition.py` 的 `TransitionModel` 及其独立运行入口 | 保留任务定义、真实转移统计和模型内部的当前位置效应 |
| 独立 Tree + History | `models/tree_search.py`、`training/tree.py`、该模型的独立估计、推断、固定真实长度模拟和专用对照 | 树关系移到任务层。Hybrid 的可微策略移到 `models/history.py`。合法转移评分移到评估层 |

**Hybrid 仍为完整的模型 17。** 它联合拟合三个阶段，使用自己的 185 个眼动参数和自己的策略计算 STOP。保留配置值 `gaze=tree_history`、状态键 `gaze.first`、`gaze.baseline`、`gaze.history`。无需读独立 Tree 的权重，也不保留其独立 NumPy 拟合器。

| 保留对象 | 数量与角色 |
|---|---|
| 15 Belief-Guided Search、17 Hybrid | 每个模型 6 份。每猴 No mask、c=1 各自拟合，三个低对比度联合拟合 |
| 1 非 DDM、2 有遗忘 F8-8、12 采样更新 | 14、2、6 份。与 15、17 共 34 份，保留原编号和全部权重 |
| History Choice、History STOP | 图 3a、3b，各保留 6 组、10 个条件的独立拟合 |
| 去掉 STOP loss 的模型 | 图 5 补充分析，复用探索与选择公式，不引入 STOP 参数或似然 |
| Value STOP、Best Path STOP、参数恢复 | 保留各自入口、结果与分析 |

退役模型的专用代码、脚本、测试和说明按调用关系逐项清点。独立 Tree 的 6 份拟合与模拟列入退役清单，既有共享 CSV 不原地删列。受保护的原件与历史数据按第 7 节处理。模型退役不涉及重新拟合其他模型。

## 3　核心类与函数

### 3.1　Belief 负责每个节点的价值信念

将原 `belief/` 的七个实现文件合入一个 `models/belief.py`。主模型只持有一个维护节点信念的对象。参数属于对象，每条试次的信念通过张量显式传递，避免跨批次残留状态。

```python
class Belief(nn.Module):
    def __init__(self, *, value_levels, prior, confusion, distances, initial,
                 bounds, memory_retention=None, fixed_endpoints=False): ...
    def observation_kernels(self, condition=None): ...
    def forget(self, belief): ...
    @staticmethod
    def expected_update(prior, likelihood, off, weight): ...
    @staticmethod
    def sampled_update(w, off, levels, truth, u, active): ...
    def step(self, belief, value_indices, kernels): ...
    def forward(self, value_indices, fixations, lengths, condition=None): ...
    def sequence(self, method, values, previous, active, u, condition, initial, fast_cuda): ...
    def statistics(self, beliefs): ...

    def features(self, beliefs, fixations, lengths): ...
    def state_features(self, beliefs, previous_fixations): ...

def path_buffers(paths): ...
def path_distribution(beliefs, path, *, fast_cuda=False): ...

def entropy(probabilities): ...
def node_value(mean): ...
def path_value(mean): ...
```

- `observation_kernels` 从距离与条件得到观测概率。12、15、17 固定近端为 1、远端为 0，每个条件有自己的衰减参数。基准和 DDM 仍使用原来的可学习端点。
- `forget` 按保持率将上一步信念混向先验。`step` 使用遗忘后的先验执行一次更新。期望分支对可能观测的后验取期望，采样分支逐链传播并保留采样对数概率。
- `forward` 从中心开始枚举可能观测，用于通用期望回放。`sequence` 实现固定端点的期望与采样更新，传入初始信念时只处理新增观测，不能重复观察中心。CUDA 和常规实现具有相同的数学接口，保留已有高效批量运算。
- `statistics` 返回原始均值和归一化熵。节点价值使用 `(μ−3.5)/2.5`，路径价值使用 `(μ_path−10.5)/7.5`。基准、DDM 所需的原始均值保持不变。
- `path_distribution(beliefs, model.path)` 使用固定卷积表，计算三个节点价值之和在 3–18 上的分布。表的注册位置不变，保留 `path.path_nodes`、`path.pair_kernel`、`path.sum_kernel`。不保存第二份相同的表。
- 通用观测枚举、固定端点的对称公式和按条件选择 γ 由同一个 `Belief` 实现。只有独立的 CUDA 前后向实现留在 `kernels/`。不为记忆、期望、采样和统计各建一个类。

### 3.2　BayesianSearch 直接表达三阶段决策

```python
class BayesianSearch(nn.Module):
    def __init__(self, config, geometry): ...
    def fixation(self, x, previous, *, last=None, t=None): ...
    def stop(self, fix, h, hp, t, condition): ...
    def choice(self, x, h): ...
    def readout(self, b, previous, t, condition, last=None): ...
    def forward(self, batch, condition, *, uniforms=None, capacity=None): ...
    def loss(self, outputs, batch, mean_length): ...
    def predict(self, batch, condition, *, uniforms=None): ...
    def project(self): ...
    def settings(self): ...
```

| 方法 | 直接计算 |
|---|---|
| `fixation` | 12、15 通过 14 个归一化均值、14 个节点熵和 15 维当前位置计算无偏置的 43→14 注视分布。17 调用历史策略 |
| `stop` | 节点确定性为策略加权的 `Σ πⱼ(1−Hⱼ)`，路径确定性为 `1−min H_path`。两项分别减 0.5 再乘权重，加条件截距和正时间项 |
| `choice` | 每层计算 `α_d × 节点价值 − λ_d × 节点熵`，沿路径求和后对八条路径做 log-softmax。共六个深度参数 |
| `readout` | 在同一时刻先算注视分布，再用它计算 STOP，返回注视、停止和路径三个对数概率。训练、回放、闭环模拟共用 |
| `forward` | 组织完整序列及有效状态，调用信念更新和 `readout`，生成逐历史的对数概率。只允许历史信息进入决策 |
| `loss` | 按训练均值归一化注视项，终点 STOP 和 Choice 权重均为 1。采样模型保留历史边缘化和梯度校正 |
| `predict` | 按过去事件更新历史权重。已决定继续时预测下一眼，已停止时预测路径。保持已有缓存字段和列顺序 |

训练调用为 `outputs = model(batch, condition, uniforms=u, capacity=capacity)` 后接 `model.loss(outputs, batch, mean_length)`。更新 `training/cuda_graph.py` 和受影响的补充训练入口，避免把旧的标量损失接口与新的逐历史输出混用。实际调用只传所需字段，标签只进入计分。用现有张量和少量具名字段传递结果，不增加输出数据类。

三项公式优先直接写在对应方法内。无 STOP loss 也需要的注视和路径评分公式可使用同文件纯函数。Value STOP 和 Best Path STOP 只覆盖各自变化的决策内容，保持并列最优路径的处理方式。不得通过增加配置开关把所有参考实验塞入主类。

### 3.3　History 只保留三个实际用途

```python
class TreeHistoryPolicy(nn.Module):
    def __init__(self, geometry): ...
    def visits(self, previous): ...
    def forward(self, current, last, t): ...

class HistoryChoice:
    def __init__(self, fixations, lengths, geometry): ...
    def log_probabilities(self, retention, weights): ...
    def loss_gradient(self, theta, labels): ...

def stop_features(fixations, lengths, geometry): ...
def stop_log_probabilities(features, coefficients): ...
```

- `TreeHistoryPolicy` 是 Hybrid 内部策略。首眼有 13 个自由参数，后续转移有 14×12 个，另有未访问、前沿、最近访问和切换侧×覆盖度四个系数。中心不算访问过的父节点。
- `HistoryChoice` 缓存重复优化需要的访问索引和时间差。使用三个保持率与三个深度权重。
- History STOP 使用普通数组和函数。保留当前六列 `bias,t,K,L,M,LR` 及 t、K、M 非负约束。两个历史对照由 `training/history.py` 独立优化，不联合训练。

### 3.4　两个参考模型互相独立

`CategoricalModel` 与 `DiffusionRace` 各自直接继承 `nn.Module`。联合 DDM 和单条件回放都使用 `DiffusionRace`，由 `condition_snapshot` 提取对应的标量 γ。`FirstPassageRace` 负责首次越界数值求解。

原始均值、熵与位置特征由 `Belief.state_features` 计算，序列的中心起点和填充由 `Belief.features` 处理。1、2 共用 `models/bayesian.py` 的 `joint_loss(model, outputs, batch, train_mean_length)`，与多链损失分开命名和测试。求解网格、条件视图和参数恢复统一放在 `models/diffusion.py`。单条件视图不消耗训练随机流，不另存为一次拟合。

## 4　数据与接口约定

| 数据 | 约定 |
|---|---|
| 试次 | 有效节点 1–14，中心 0，填充 −1。节点价值 1–6，内部类别 0–5。路径编号和顺序固定 |
| 信念 | 批量形状为 `[B,T+1,K,14,6]`，含中心观测。期望更新 K=1，12 训练 K=8，回放按归档设定 |
| 决策 | 有效状态数 M，输出依次为 `[M,K,14]`、`[M,K,2]`、`[M,K,8]`。STOP 列为继续、停止 |
| 有效时间 | 注视按 `t < length`，STOP 按 `t ≤ length`，Choice 在终点计分。零注视试次只计停止与选择 |
| 转移 | 真实序列 [1,3,7] 贡献 1→3、3→7。跳过首眼，从排除当前位置的 13 个候选中稳定排序。该指标独立于含首眼的注视训练损失 |

**保留有行为的数据结构。** `TaskGeometry` 管理几何约束，`TrialBatch` 管理合法试次，`TrialTensors` 负责设备转换和切片。保留确有校验或路径推导需求的配置和任务对象。短结果直接返回数组或元组，多字段记录优先沿用既有字典。已有存档类先审查序列化依赖。

**模拟输出。** `simulation.behavior` 将批量行为统一为四个 NumPy 数组，分别为 `fixations`、`lengths`、`choice` 和 `truncated`。单试次非 DDM 的 `SimulationResult` 与 DDM 的完整 `BoundarySimulation` 分别保留决策概率与证据轨迹。仅需行为时 DDM 传入 `record_states=False`，省去完整轨迹的分配。

**任务定位。** `EXPERIMENTS` 保存配置字典，`jobs()` 直接枚举 `Job(number, monkey, group)`。读取登记权重使用 `job.archive`，新拟合使用 `job.path(root)`。两者使用同一套文件命名规则。

**减少间接调用。** 训练入口直接接收必要的关键字参数和现有配置字典，不模拟命令行对象。单次使用的常量留在函数附近。共享几何从任务结构推导。不新建通用基类、宏式装饰器、自动注册、转发文件或杂项工具模块。

## 5　文件迁移与对外入口

| 当前实现 | 目标 | 保留的调用方式或职责 |
|---|---|---|
| `belief/*.py` | `models/belief.py` | 同一处维护节点更新、路径分布、归一化和统计量 |
| `decision/{fixation,choice,stop}.py`、`training/{likelihood,loss}.py` | `models/bayesian.py`，原始特征归入 `models/belief.py` | 三个决策方法、两类目标和因果预测 |
| `decision/{tree_history,history_choice,history_stop}.py` | `models/history.py` | 三个保留的历史机制 |
| `models/factory.py`、`models/{joint_race,race_snapshot}.py` | 各自归入 `models/baseline.py`、`models/diffusion.py` | 由各模型负责构造，保留已有 schema、网格和参数顺序 |
| `data/tensors.py` | `data/datasets.py` | `TrialTensors.from_trials/to/select` |
| `training/paired.py`、`experiments/paired.py` | `training/bayesian.py` 和对应模型 | 初始化、随机流和验证选轮。参数恢复继续能传入合成数据 |
| `training/trainer.py`、`experiments/diffusion.py` | `training/diffusion.py` 和对应模型 | DDM 等权条件训练、条件评估及数值审查 |
| `training/{history_choice,history_stop}.py` | `training/history.py` | `fit_choice_group` 与 `fit_stop_condition`，分别保留分组方式 |
| `training/{batching,runtime}.py` | 平衡索引归入 `data/datasets.py`，确定性作用域放入 DDM 训练入口 | 保持洗牌顺序，退出时恢复原运行环境 |
| `simulation/{bayesian,empirical,results}.py` | `simulation/baseline.py` | 先迁移原基准内容与调用者，再将 `simulation/paired.py` 迁入空出的 `simulation/bayesian.py` |
| `evaluation/{validation,summary,formal,benchmark}.py`、`experiments/replay.py` | 按用途归入预测、评分、核查和 `scripts/benchmark.py` | 保持各模型历史精度、求和次序和事件分母 |
| `experiments/{jobs,artifacts,integrity}.py`、`training/checkpoint.py` | 按依赖方向拆分调度和训练状态 | jobs 分派，records 校验实验身份并加载，训练目录管理权重、训练状态与断点 |

**正式调用关系**

```text
scripts/fit → experiments.jobs.fit_one → 对应训练函数 → model.forward + loss
scripts/evaluate → experiments.records.load_job → prediction.replay → metrics
scripts/simulate → experiments.records.load_job → simulation → model.readout
scripts/verify → verification.verify_model → 可选 verify_pair(15, 17)
```

`load_job` 负责加载登记模型的已选权重，`load_fitted_model` 负责基准文件的直接加载，与恢复优化器、随机数及进度的 `restore_training_state` 分开。权重必须严格匹配。归档缺少新式指纹时只允许只读回放。保留原子写入、STOP 文件、续训和拒绝覆盖机制。模型不导入训练、评估、调度或论文分析，评估不导入训练脚本。

## 6　移除独立 Tree 依赖的具体步骤

1. 在 `task/geometry.py` 提供 `legal_targets` 与 `parent_nodes`，在 `task/trials.py` 提供 `transition_events`。返回试次、步序、来源和目标索引，无需生成历史特征。迁移 `scripts/shared/accuracy.py` 和图 3c 的候选数。
2. 将 Hybrid 的历史策略放入 `models/history.py`。用相同历史逐步核对首眼、合法目标、四个特征、logits、梯度、STOP 所用策略及最终预测。
3. 正式拟合、验证、模拟和 `analysis/comparison/hybrid_belief.py` 均移除独立 Tree 的引用。单模型校验自身冻结记录和真实事件数。配对时直接比较 15 与 17 的任务、指纹、划分及顺序。
4. 模拟依然按原顺序派生三个随机种子，主模型取第一个，Hybrid 取第三个。仅模拟 Hybrid 时也无需其他模型权重。既有验证模拟与论文全量单次模拟保持各自口径。
5. 在新进程屏蔽两种退役模型的代码、权重和模拟路径。两种保留模型都能独立运行后，才清理退役模型专用的实现与测试。共享数学测试迁到相应任务、指标或 Hybrid 测试中。

## 7　归档与实施边界

独立一阶转移、独立 Tree + History 和历史兼容包已移除。旧 DDM 状态使用经过核对的纯数值副本。共享历史汇总原样保留。

- `Belief`、`BayesianSearch` 是目标名称。先核对实际类路径、权重键、注册顺序、优化器状态和全部调用者。优先保持权重结构，不用宽松加载、临时别名或新转发包遮盖差异。
- 现有 30 份 DDM 模拟含旧 `BoundarySimulation` 路径，两个历史脚本使用旧加载名。允许迁移后，先在独立目录验证可处理归档的数值副本，核对字段、形状、精度、NaN 和值，切换读写后再移除旧包。原件不覆盖。旧脚本仍可在对应历史环境中复现。
- 只将独立一阶转移和独立 Tree 的专属内容列入退役范围。未明确允许清理的原始数据、processed、bak、拟合结果、论文数据、图和 slides 原位保留。

## 8　执行顺序与验收

| 阶段 | 实施内容 | 通过条件 |
|---|---|---|
| 0 | 固定实际工作区与允许读取的数值基准 | 保存未提交改动、固定输入、环境、权重指纹、梯度、模拟与耗时，不重置工作区 |
| 1 | 迁移合法转移、历史策略并清理两个独立模型的运行依赖 | 不提供两个模型也能独立运行 15、17，图 2d、3c 转移分母和排序一致 |
| 2 | 合并 Belief，再合并主模型的决策和目标 | 中心、单步、整段、零次注视、padding、回访、采样、CPU 与 CUDA 路径逐项对照 |
| 3 | 分离 DDM 与非 DDM，合并构造和条件视图 | 全部状态严格加载，越界概率、选轮网格、审查网格和 RNG 不变 |
| 4 | 整理训练、评估、模拟、实验入口与图 1–5 调用者 | 合成数据连续训练与断点恢复一致。无 STOP、Value STOP、Best Path STOP 及参数恢复继续可用 |
| 5 | 按归档边界核查旧依赖和类路径 | 明确已完成和仍受保护的迁移项。正式代码不导入旧包 |
| 6 | 全量验证与性能核查 | 34 份登记拟合和独立对照逐项核对，报告实际结果与未验证项 |

验证使用合成输入和允许读取的验证集。模型不重拟合，不打开 TEST，不覆盖正式图和结果，不自动提交。整数、索引、权重及固定随机流的轨迹要求完全一致。浮点先逐元素比较，沿用现有测试容差并报告最大误差和首个发生偏差的环节。

执行时运行单元测试、CLI 帮助、临时目录 smoke test、`scripts/verify.py --all` 和原设备下的 `--replay`。性能在同设备、同批次、同随机流下交替测量前后版本，比较中位耗时、波动、峰值显存与梯度范数。`scripts/benchmark.py` 对 12、15、17 使用相同的冻结权重方法。没有原设备时单列未验证项目。
