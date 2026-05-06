# 代码质量问题与技术债务

本文档记录代码库中发现的质量问题、技术债务和潜在风险。
每条问题按严重程度标记：**[HIGH]** 需尽快处理，**[MEDIUM]** 应逐步解决，**[LOW]** 改进建议。

---

## 1. 数值稳定性

### 1.1 [HIGH] 硬编码魔数替代 `constants.py` 中的统一常量

**位置**: `model/core.py:82,132,142,185`, `model/batch.py:373,400-403,408,615-618`

多处使用 `1e-16` 和 `1e-12` 等硬编码裁剪值，与 `constants.py` 中定义的 `EPS`、`LOG_EPS`、`ZSCORE_EPS` 等常量不一致：

- `core.py:82` — `np.clip(noise_sq, 1e-16, None)` 应使用常量
- `core.py:132` — `np.clip(np.square(sigma_array, ...), 1e-16, None)` 同上
- `core.py:142` — `np.sqrt(np.clip(sigma_sq_new, 1e-16, None))` 同上
- `core.py:185` — `np.sqrt(np.clip(var_path, 1e-16, None))` 同上
- `batch.py:373,408` — `max(sigma_sq_new, 1e-16)` 同上
- `batch.py:615-618` — `1e-12` 裁剪 stopping 概率，与 `EPS=1e-12` 一致但不引用

**风险**: 若需调整数值保护阈值，必须手动搜索所有硬编码值逐一修改，容易遗漏导致行为不一致。`core.py`（非 Numba 路径）和 `batch.py`（Numba 路径）的同一计算使用不同数值保护方式，可能产生微小数值差异。

### 1.2 [MEDIUM] `decision_certainty` 分母保护值与全局常量不一致

**位置**: `model/core.py:631-634`

```python
denom = np.sqrt(
    sigma_path_array[lead_idx] ** 2
    + sigma_path_array[runner_up_idx] ** 2
    + 1e-8   # 防止除零
)
```

`1e-8` 远大于其他处使用的 `1e-16`，作为零方差保护值而言过于宽松。当两个路径的 σ 都很小时，此值会显著影响 D_t 的量级。建议统一使用 `constants.py` 中的常量，或专门定义一个 `DECISION_CERTAINTY_EPS`。

### 1.3 [MEDIUM] Numba 内核中 `global_scaling` 模式在参数优化时无外部 scaler 注入机制

**位置**: `model/batch.py:419-455`

在 `_negll_exploration_batch_numba_kernel` 内部，`global_scaling` 模式基于**当前参数**重新计算全局 mean/std（第 421-455 行），而非使用外部预拟合的 scaler。这意味着：

- **Numba 路径**的 global_scaling 和 **forward.py 路径**（两趟前向，scaler 在第一趟拟合后固定）的语义不同
- 优化过程中全局统计量随参数变化而漂移，可能导致 NLL 曲面与 forward.py 计算的 NLL 不匹配
- `fit.py:fit_exploration()` 通过 batch Numba 路径优化，而验证/分析通过 forward.py 路径，两者在 `global_scaling` 模式下可能给出不一致的结果

### 1.4 [LOW] Stopping Numba 内核的概率裁剪方式与 `core.py` 不对称

**位置**: `model/batch.py:615-618`

Numba 内核手动裁剪 stopping 概率到 `[1e-12, 1-1e-12]`：
```python
if prob < 1e-12:
    prob = 1e-12
elif prob > 1.0 - 1e-12:
    prob = 1.0 - 1e-12
```

而 `core.py` 的 `stop_probability()` 依赖 `sigmoid()` 的内置稳定性（无裁剪），并通过 `negll` 中的 `safe_log`/`LOG_EPS` 处理极小值。两条路径的数值保护策略不同。

---

## 2. 性能问题

### 2.1 [HIGH] Numba 内核中特征数组内存分配模式低效

**位置**: `model/batch.py:335-338`

`_negll_exploration_batch_numba_kernel` 对每个 (trial, step, node) 分配三个大规模零初始化数组：

```python
mu_feat = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)      # (N, T, 14)
sigma_feat = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)    # (N, T, 14)
dist_feat = np.zeros((n_trials, t_max, NODE_COUNT), dtype=np.float64)     # (N, T, 14)
```

当 trial 数量多且 t_max 大时，这三个数组每个占用 `n_trials * t_max * 14 * 8` 字节。例如 500 trial × 20 步 = 1.68 MB × 3 = 5 MB。虽然 Numba JIT 对分配有优化，但这可改为只在 `global_scaling` 模式下分配，`stepwise_zscore` 模式下无需暂存全部特征。

### 2.2 [MEDIUM] `global_scaling` 模式下两遍全量遍历

**位置**: `model/batch.py:421-455`, `model/batch.py:476-564`

`global_scaling` 在 Numba 内核中需要对全部 (trial, step, node) 做两遍遍历：第一遍计算 mean/var，第二遍计算归一化后的 logits。这意味着数据被遍历三次（特征记录 + 统计量计算 + logit 计算），而非 `stepwise_zscore` 的两遍。对于大数据集这是 O(3·n_trials·t_max·14) vs O(2·n_trials·t_max·14)。

### 2.3 [LOW] `compute_D_seq` 使用 Python 循环逐时间步调用 `decision_certainty`

**位置**: `model/forward.py:493-498`

```python
return np.array(
    [decision_certainty(mu_path_array[t], sigma_path_array[t])
     for t in range(mu_path_array.shape[0])],
    dtype=np.float64,
)
```

每个时间步独立调用 `decision_certainty`（含输入校验），对于长轨迹有冗余校验开销。可考虑向量化实现或批量接口。

---

## 3. 代码一致性与 API 问题

### 3.1 [HIGH] `core.py` 与 `batch.py` 的"双路径"计算实现分离

模型的核心数学计算存在两条完全独立的实现路径：

- **Python 路径** (`core.py`): `bayesian_update()` → `fixation_scores()` → `softmax()`
- **Numba 路径** (`batch.py:256-566`): 内联的贝叶斯更新 + log-sum-exp

两条路径的数值保护策略不同（见 1.1、1.3、1.4），代码逻辑必须手动保持同步。任何时候修改数学公式（如噪声模型、偏置逻辑），需要同时修改两处，且不容易编写测试验证两条路径的输出完全一致。

**建议**: 增加端到端一致性测试，明确验证同一组参数下 `core.py` 前向路径和 `batch.py` Numba 路径的 NLL 值在数值精度内相等。

### 3.2 [HIGH] 类别 4 (class_index == 3) 在 Numba 内核中无显式分支

**位置**: `model/batch.py:544-549`

```python
if class_index[node_idx] == 0:
    logits[node_idx] += beta_class1
elif class_index[node_idx] == 1:
    logits[node_idx] += beta_class2
elif class_index[node_idx] == 2:
    logits[node_idx] += beta_class3
# class_index == 3 (内侧叶): 隐式基线，贡献为 0 — 正确但无注释说明
```

与 `core.py:_class_bias_vector()` 的文档注释（"Class 4 为隐式基线"）不同，Numba 内核处没有注释解释为什么 `class_index == 3` 不产生任何偏置。未来维护者可能误解为遗漏。

### 3.3 [MEDIUM] `simulate.py` 通过 `.get()` 访问偏置参数，其他模块通过 `model_spec` 控制

**位置**: `model/simulate.py:98-102`

```python
float(explore_params.get("beta_side", 0.0)),
float(explore_params.get("beta_switch", 0.0)),
...
```

所有其他模块通过 `model_spec["enabled_biases"]` 控制偏置是否激活。仿真模块却依赖 `dict.get()` 的默认值 `0.0` 来隐式禁用偏置。如果用户传入不包含 `beta_side` 的参数字典（因为 `enabled_biases` 不含 `"side"`），代码不会报错但可能掩盖参数缺失的 bug。

### 3.4 [MEDIUM] `normalize_exploration_continuous` 与 `normalize_choice_continuous` 高度重复

**位置**: `model/core.py:360-435`

两个函数的逻辑几乎完全相同，仅 shape 校验不同 (`(14,3)` vs `(8,2)`)。违反 DRY 原则，任何归一化逻辑变更需同步修改两处。

### 3.5 [MEDIUM] `_default_parallel_jobs()` 在 `fit.py` 和 `2.fit_subject_stages.py` 中定义不同

**位置**: `model/fit.py:52-55`, `scripts/2.fit_subject_stages.py:137-140`

- `fit.py`: `max(1, os.cpu_count() or 1)` — 使用全部 CPU 核心
- `2.fit_subject_stages.py`: 硬编码返回 `1` — 子进程安全默认

语义不同但函数名相同，容易在代码重构时混淆。

### 3.6 [LOW] `__init__.py` 导出带下划线前缀的"内部"符号

**位置**: `model/__init__.py:128,168`

```python
from .fit import _default_parallel_jobs
```

以 `_` 为前缀的函数本应为模块内部使用，但被 `__init__.py` 公开导出并列入 `__all__`。这破坏了 Python 的下划线命名约定。

---

## 4. 模块级常量与配置

### 4.1 [HIGH] `fit.py` 模块级常量 `EXPLORE_KEYS` 和 `EXPLORE_BOUNDS` 基于默认 `model_spec` 冻结

**位置**: `model/fit.py:69-70`

```python
EXPLORE_KEYS = get_explore_keys(DEFAULT_MODEL_SPEC)
EXPLORE_BOUNDS = {key: EXPLORE_BOUNDS_BASE[key] for key in EXPLORE_KEYS}
```

这两个常量在模块导入时基于 `DEFAULT_MODEL_SPEC`（`separate` 模式）计算。如果用户使用不同 `model_spec` 调用 `fit_subject()`，`EXPLORE_KEYS` 不会反映实际参数集。虽然 `fit_exploration()` 内部用 `get_explore_keys(spec)` 重新计算，但模块级常量仍被 `__init__.py` 导出可能误导使用者。

### 4.2 [MEDIUM] `_EXPLORATION_PARAM_ORDER` 定长 13 参数列表与动态 `model_spec` 的张力

**位置**: `model/batch.py:118-132`

```python
_EXPLORATION_PARAM_ORDER = (
    "sigma_prior", "sigma_min_init", "alpha_obs_init",
    "sigma_min_explore", "alpha_obs_explore",
    "beta_v", "beta_u", "beta_d",
    "beta_side", "beta_switch",
    "beta_class1", "beta_class2", "beta_class3",
)
```

此固定 13 参数列表是 Numba 内核的接口约定，但实际参数数量由 `model_spec` 动态决定。`_expand_explore_params_from_array()` 负责将短参数向量零填充到 13 位。如果未来添加新参数或偏置类型，需要同时修改此元组、`_expand_explore_params_from_array()` 和 Numba 内核的解包逻辑。无自动化校验机制确保三者同步。

---

## 5. 错误处理

### 5.1 [MEDIUM] `simulate_trial` 中 `normalization="global_scaling"` 要求 `normalization_stats` 但 `normalization_stats` 结构无校验

**位置**: `model/simulate.py:42-44, 104-113`

当 `normalization="global_scaling"` 时只校验 `normalization_stats is not None`，但不校验其内部键（`exploration_mean`、`exploration_std`、`choice_mean`、`choice_std`）是否存在。键缺失时会在深层 `fixation_prob()` 调用中抛出不明确的 `KeyError`，而非清晰的校验错误。

### 5.2 [MEDIUM] `load_belief_trajs` 对加载的数组 shape 不做校验

**位置**: `model/forward.py:443-466`

```python
def load_belief_trajs(path: str) -> list[dict]:
    payload = joblib.load(Path(path))
    # 校验了 payload 是 dict 且有 "belief_trajs" list
    # 但未校验各 traj 中 mu_traj/sigma_traj 的 shape 是否合法
```

如果保存文件被损坏或格式变更，加载后会静默返回畸形数组，直到后续计算中出错，调试困难。

### 5.3 [LOW] `prepare_exploration_data` 中 `trial_ids` 数组未被使用

**位置**: `model/batch.py:852,864,877`

`trial_ids` 在 `prepare_exploration_data()` 中被构建并放入返回字典，但在 Numba 内核、切片逻辑或 batch 入口中从未使用。`prepare_stopping_data()` 也有同样问题（第 909 行）。这些是死数据，浪费内存。

---

## 6. 脚本层问题

### 6.1 [HIGH] 7 个脚本使用 `sys.modules[__name__]` 模块注入模式

**位置**: 所有 `scripts/3.*.py`、`scripts/2.fit_subject_stages.py`、`scripts/1.simulate_model_grid.py`

```python
import types
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())
```

这是一种不常见的 hack，目的是让这些脚本在被其他脚本通过 `sys.path.insert` 导入时工作。副作用：
- 修改全局模块注册表，可能干扰 Python 的导入缓存
- 脚本顶层代码（如 `print`、文件操作）会在导入时执行
- 增加调试难度：异常堆栈中模块名可能不一致

这个模式应该仅在绝对必要时使用，且需要文档说明原因。目前至少 `2.fit_subject_stages.py` 和 `1.simulate_model_grid.py` 的函数被其他脚本导入，但没有明确文档说明此依赖关系。

### 6.2 [MEDIUM] `2.fit_subject_stages.py` 同时包含单任务逻辑和网格批处理逻辑

**位置**: `scripts/2.fit_subject_stages.py`

该文件 1173 行，承担两个职责：
1. 单 subject 三阶段拟合（`fit_exploration_stage`、`fit_stopping_stage`、`fit_choice_stage`）
2. 网格批处理（`FitTask`、`TaskResult`、`expand_tasks`、`run_grid`）

而 `2.fit_model_grid.py` 也实现了自己的网格批处理（`FitTask`、`TaskResult` 等重复定义）。两个脚本的 `FitTask`/`TaskResult` dataclass 字段不完全相同，但 `run_task`/`run_grid`/`write_summary` 逻辑高度重复。

### 6.3 [MEDIUM] `joblib.load()` 调用无安全防护

**位置**: 多处脚本和 `model/forward.py:452`

```python
payload = joblib.load(Path(path))
```

`joblib.load()` 使用 pickle 反序列化，加载不可信文件可能导致任意代码执行。虽然这是研究代码、数据在本地，但至少应在文档中提示此风险。

---

## 7. 测试覆盖缺陷

### 7.1 [HIGH] Numba 内核函数无直接单元测试

**位置**: `model/batch.py:256-566`（3 个 `@njit` 内核）

158 个测试中，没有任何测试直接调用 `_negll_exploration_batch_numba_kernel`、`_negll_stopping_batch_numba_kernel`、`_negll_choice_batch_numba_kernel`。现有测试通过 `negll_*_batch` 间接测试，但：

- 无法单独验证内核在边界条件下的行为（如 `t_max=0`、`n_trials=1`、全零特征）
- 内核内部的全局统计量计算、偏置分支逻辑不被分支覆盖
- Numba JIT 编译可能隐藏仅 Python 模式下不出现的类型错误

### 7.2 [MEDIUM] `simulate.py` 测试覆盖不足

**位置**: `model/simulate.py`

`simulate_trial` 和 `simulate_batch` 仅在 `test_model.py:328` 有一个基本测试。以下场景未覆盖：
- `global_scaling` 模式仿真
- `forced_stop=True`（达到 `max_steps`）
- `rng` 参数确定性
- `init_sigma` / `single` update_mode 下的仿真
- 节点级别信念正确传播（仅验证输出字典结构，未验证数值）

### 7.3 [MEDIUM] `forward.py` 中 `finalize_trial_fix_prob_seq` 无独立测试

**位置**: `model/forward.py:271-342`

此函数是 `global_scaling` 模式的关键"第二趟"，负责用预拟合的 scaler 生成注视概率。目前仅在 `test_forward_scaling.py` 中间接测试。

### 7.4 [LOW] 脚本层函数缺少测试

`2.fit_subject_stages.py` 中 `load_subject_trials()`、`fit_exploration_stage()`、`_compute_choice_scaler()` 等核心脚本函数仅有 `test_fit_script.py` 的少量集成测试，没有对错误路径的覆盖（如畸形 DataFrame、缺失列、空 trial 集等）。

---

## 8. 文档缺失

### 8.1 [MEDIUM] `batch.py` 模块级 docstring 使用英文，与项目"中文注释"规范不一致

**位置**: `model/batch.py:1-49`

模块级文档和 `_negll_*_batch_numba_kernel` 的参数文档使用英文，而下方中文注释区块（第 52-63 行）又提供了一遍中文说明。同一函数存在中英两套参数说明，增加维护负担。

### 8.2 [MEDIUM] `_EXPLORATION_PARAM_ORDER` 与 `exploration_param_keys()` 的映射关系无文档

**位置**: `model/batch.py:118-132`

13 参数的固定排列顺序和动态参数键列表的对应关系仅在 `_expand_explore_params_from_array()` 代码中隐含，没有映射表或文档。新开发者很难理解为什么 `full[1]` 是 `sigma_min_init` 而非 `sigma_min`。

### 8.3 [LOW] 多处函数签名缺少参数默认值说明

例如 `model/core.py:fixation_scores()` 有 15 个参数，`model/core.py:fixation_prob()` 有 16 个参数。docstring 仅按功能分组说明，没有对每个参数的取值范围、默认行为做独立说明。

---

## 9. 重构残留物

### 9.1 [MEDIUM] `negll_*_trial_wrapper` 函数标记为向后兼容层

**位置**: `model/batch.py:1309-1457`

```python
# ── Per-trial NLL convenience wrappers (replaces removed loss.py) ──────
```

这些 wrapper 函数（`negll_exploration_trial_wrapper`、`negll_stopping_trial_wrapper`、`negll_choice_trial_wrapper`）在 `__init__.py` 中被重命名导出为 `negll_exploration`、`negll_stopping`、`negll_choice`，成为公共 API。它们被标记为"向后兼容"，但实际上是长期存在的公开接口，且每次调用都重新创建 `prepared` 数据结构（无缓存），性能不佳。应决定是保留为正式 API（需优化）还是逐步废弃。

### 9.2 [MEDIUM] `_prepare_stopping_arrays` 与 `prepare_stopping_data` 功能重复

**位置**: `model/batch.py:882-926`, `model/batch.py:1384-1409`

`_prepare_stopping_arrays` 由 `negll_stopping_trial_wrapper` 使用，`prepare_stopping_data` 由正式 API 使用。两者做相同的事情（padding + mask + labels），但返回不同格式（tuple vs dict）。这是 `loss.py` 移除后的残留。

### 9.3 [LOW] `2.fit_subject_stages.py` 中的 `types` 模块导入和 `sys.modules` hack

**位置**: `scripts/2.fit_subject_stages.py:32,42-44`

模块注入代码不太可能是必要的——`2.fit_subject_stages.py` 的函数在被其他脚本导入时（如 `2.fit_model_grid.py`），Python 的常规导入机制已经足够。这段代码可能是早期调试遗留。

---

## 10. 配置脆弱性

### 10.1 [MEDIUM] 脚本默认 `--joblib-path` 硬编码为 `data/Xixi_clean.joblib`

**位置**: `scripts/2.fit_subject_stages.py:961-963`

```python
default=str(PROJECT_ROOT / "data" / "Xixi_clean.joblib"),
```

如果该文件不存在，脚本会以不友好的 FileNotFoundError 失败。默认值应更通用（如提示用户必须指定）或做存在性预检。

### 10.2 [MEDIUM] `2.fit_model_grid.py` 默认数据集列表硬编码

**位置**: `scripts/2.fit_model_grid.py:499-501`

```python
default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
```

这些数据集名是特定实验的。如果数据不存在，脚本在 `resolve_joblib_path()` 中失败，但错误消息对不熟悉项目的人不够友好。

### 10.3 [LOW] `EXP_CLIP=700.0` 无源引用

**位置**: `model/constants.py:71`

值 700.0 是合理的（`exp(700)` ≈ `1e304`，接近 float64 上限 `1.8e308`），但缺少对数值依据的注释说明。是否应更保守（如 500 或 600）以留出加法安全余量？

---

## 11. 其他潜在风险

### 11.1 [HIGH] `2.fit_subject_stages.py` 的 `fit_exploration_stage` 中重复加载数据

**位置**: `scripts/2.fit_subject_stages.py:726-728`

```python
trials, _ = load_subject_trials(joblib_path, trial_filter=trial_filter)
df = _filter_dataframe(_ensure_trial_uid_column(joblib.load(Path(joblib_path))), trial_filter)
```

同一路径的 `joblib` 文件被加载两次（`load_subject_trials` 内部一次，显式 `joblib.load` 又一次），且 `_ensure_trial_uid_column` 和 `_filter_dataframe` 对同一份数据各执行了一次。这浪费内存和时间，且数据加载逻辑分散在 `load_subject_trials` 和直接 `joblib.load` 两处，若两者处理流程不同会引入不一致。

### 11.2 [MEDIUM] `fit_subject()` 中 `fit_stopping()` 不接受 `model_spec`

**位置**: `model/fit.py:684-693`

`fit_stopping()` 函数签名中无 `model_spec` 参数（stopping 仅依赖 D_t 序列，与 model_spec 无关设计上是合理的），但在 `fit_subject()` 中 `model_spec` 也不会被传递。如果未来 stopping 规则需要与 model_spec 耦合（如不同化路径），修改面较大。目前不是问题，但接口不对称值得注意。

### 11.3 [MEDIUM] `load_subject_trials` 使用 `itertuples` 构建 trial 列表，大 DataFrame 性能风险

**位置**: `scripts/2.fit_subject_stages.py:281-293`

```python
for row in filtered.itertuples(index=False):
    ...
```

对于每行数据都要做 numpy 类型转换和字典构建，当 trial 数量 > 10K 时可能成为瓶颈。向量化构建可以显著提速。

### 11.4 [LOW] `geometry.py` 中 `path_indices` dtype 为 `int32`，其他地方假设 `int64`

**位置**: `model/geometry.py:139`

```python
path_indices = np.array(
    [[i - 1, j - 1, k - 1] for (i, j, k) in LEGAL_PATHS],
    dtype=np.int32,
)
```

而 `core.py:175` 和 `batch.py:841` 都对 `path_indices` 做 `np.asarray(..., dtype=np.int64)` 转换。数据从 int32 → float64 隐式转换不会出错，但不一致会导致构建时和消费时 dtype 不匹配的微小开销。
