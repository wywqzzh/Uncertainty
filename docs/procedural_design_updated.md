# Task 与 Descriptive Model 过程式设计

本文描述当前核心实现。实验脚本迁移到 YAML 接口之前，旧脚本可能暂时不可用；
模型数学只以这里列出的四个模块为准。

## 1. 模块边界

```text
src/uncertainty/
  task/
    geometry.py
    validation.py
  model/
    generative.py
    fitting.py
```

依赖方向固定为：

```text
geometry -> validation -> generative -> fitting
```

- `geometry.py`：15 个位置、8 条合法路径和几何特征。
- `validation.py`：把 trial mapping 验证并整理为连续数组。
- `generative.py`：belief、policy、lookahead、likelihood、回放和模拟。
- `fitting.py`：解析参数配置、生成优化起点、调用生成模型和整理结果。

核心模块不读取文件，不包含实验路径，也不保存某个实验的默认参数或 bounds。

## 2. Task 数据

`TaskGeometry` 使用统一节点 ID：中心为 `0`，任务节点为 `1..14`。

```text
coordinates      (15, 2)
distances        (15, 15)
tree_distances   (15, 15)
descendants      (15, 15)
ancestors        (15, 15)
same_level       (15, 15)
paths            (8, 3)
path_mask        (8, 15)
side             (15,)
node_class       (15,)
```

belief 数组仍只有 14 个元素。进入数值内核后，通过 `node_id - 1` 访问
对应 belief；外部 trial 不改变编号。

`TrialBatch` 是经过验证的拟合输入：

```text
node_values      (N, 14)
fixations        (N, T)，有效值 1..14，padding 为 -1
lengths          (N,)
chosen_paths     (N, 3)
optimal_paths    (N, 3)
trial_ids        (N,)
```

`prepare_trials()` 是 mapping 到数组的唯一转换入口。它检查 value、fixation、
padding、合法路径和 trial ID；评分热循环不重复执行 Python 逐 trial 校验。

## 3. 生成模型

Python 边界使用以下 frozen dataclass：

- `ModelConfig`
- `ExplorationParams`
- `StoppingParams`
- `ChoiceParams`
- `ModelParams`
- `ModelScore`
- `ModelRun`

`ModelConfig` 的所有字段必须显式提供。当前可变结构只有：

```text
policy               direct | lookahead
lookahead_objective   expected_value | sigma_confidence | null
forgetting            true | false
enabled_biases        distance, side, switch, class, tree, descendant, ancestor, same_level 的子集
```

先验均值、先验标准差和 observation-noise 上界同样来自外部配置。

### 执行入口

```python
score_model(batch, geometry, config, params)
run_model(batch, geometry, config, params)
simulate_model(node_values, geometry, config, params, max_fixations, seed)
```

- `score_model()` 只累计 NLL，不分配轨迹。
- `run_model()` teacher-force 真实 fixation 并返回完整 belief 和概率轨迹。
- `simulate_model()` 从同一个 policy 采样 fixation、停止和最终路径。

三者共用 observation noise、贝叶斯更新、遗忘、路径统计和 policy 的 JIT 数学
函数，不维护另一套 Python 数学实现。

### Numba 边界

dataclass 不进入 Numba。Python 边界把配置和参数压成小数组，热循环只接收
连续 NumPy 数组和标量。trial 与 step 在单线程 Numba 内循环；多个 fit seed
由脚本在进程层并行。

## 4. 参数与拟合

参数的 fixed/free 状态完全由 YAML 决定：

```yaml
gamma:
  fixed: 1.0

beta_value:
  bounds: [0.0, 500.0]
  transform: identity
```

规则：

1. 有 `fixed`：固定参数，不进入优化向量。
2. 有 `bounds`：自由参数，按稳定顺序进入优化向量。
3. 同时有两者或两者都没有：报错。
4. `initial` 已删除；参数起点由优化器和 seed 生成。
5. 当前模型不使用的额外参数：报错。

观测噪声的优化坐标为：

```text
log_sigma_min
sigma_max_fraction
gamma
```

生成模型只接收解码后的 `sigma_min`、`sigma_max` 和 `gamma`。

### 优化器

- `de_lbfgsb`：一个 fit seed 运行一次 DE，再从 DE 最优点运行 L-BFGS-B；
  必须设置 `restarts: 1`。
- `lbfgsb`：每个 restart 从 bounds 内独立均匀采样起点。
- `de`：每个 restart 使用独立 seed 和独立种群。
- `cmaes`：每个 restart 使用独立 seed 和独立初始中心。

restart seed 固定为：

```text
fit_seed + restart_index
```

`exploration_objective()` 只做两件事：解码参数，然后返回
`score_model(...).exploration_nll`。belief 和 policy 数学不得出现在 fitting 中。

## 5. YAML

当前配置示例位于：

```text
scripts/descriptive/categorical_entropy_static_normalized.yaml
```

脚本负责用 `yaml.safe_load()` 读取文件，再把普通 mapping 传给：

```python
parse_model_config(mapping)
parse_fit_config(mapping, model, stage="exploration")
```

核心模块本身不依赖 YAML 路径或本地目录。

## 6. 数值约定

- 所有连续数值使用 `float64`。
- 外部节点编号始终为 `1..14`；中心始终为 `0`。
- trial 字段使用 `value`，不再使用 `reward` 命名。
- observation 使用当前 additive-power 函数。
- 中心 observation 先执行；第一眼进入 exploration NLL。
- 真实 fixation 更新后，遗忘只作用于未注视节点。
- simulation 与 teacher-forcing 使用相同的状态转移顺序。

## 7. 验证要求

每次改动至少检查：

```text
probability max abs error < 1e-12
belief trajectory max abs error < 1e-12
NLL abs error < 1e-8
```

首次 Numba 编译时间与稳定运行时间必须分开记录。性能比较使用同一数据、参数、
进程数和线程数。
