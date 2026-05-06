# 架构文档

## 1. 总体架构模式

本项目采用**分层管线架构（Layered Pipeline）**，以纯函数过程式风格实现三阶段贝叶斯信念更新模型。核心设计原则：

- **纯函数、无类、无隐式状态**：所有数据通过函数参数显式传递，返回值而非修改共享状态
- **单向数据流**：数据从底层（constants/geometry）向上层（fit/simulate）流动，上层依赖下层，下层不知道上层存在
- **编译时常量隔离**：`constants.py` 是唯一的事实来源，不导入任何 model 子模块，从根本上消除循环依赖

### 模块依赖图

```
┌─────────────────────────────────────────────────────────────────┐
│ scripts/                                                        │
│ 2.fit_subject_stages.py  2.fit_model_grid.py  3.*.py (绘图)     │
└──────────────────────────┬──────────────────────────────────────┘
                           │ 调用
┌──────────────────────────▼──────────────────────────────────────┐
│ model/                                                          │
│  simulate.py ← fit.py ← batch.py ← forward.py ← core.py       │
│                    │         │            │          │            │
│                    │         │            │          ├─ utils.py │
│                    │         │            │          └─ geometry.py│
│                    │         │            └── utils.py            │
│                    │         └── utils.py + geometry.py + forward.py│
│                    └── constants.py (全模块可见)                   │
└─────────────────────────────────────────────────────────────────┘
```

详细的 import 关系：

```
constants.py       ← （无 model 内部依赖）
  ↑
geometry.py       ← constants
  ↑
utils.py          ← constants
  ↑
core.py           ← constants, utils
  ↑
forward.py        ← constants, core, utils
  ↑
batch.py          ← constants, forward, geometry, utils (+ numba, joblib)
  ↑
fit.py            ← batch, constants, forward, utils (+ scipy.optimize)
  ↑
simulate.py       ← constants, core, forward, utils
  ↑
__init__.py       ← 聚合导出所有子模块的公共符号
```

## 2. 三阶段拟合管线

整个拟合流程是一个严格的串行管线，每阶段的输出是下一阶段的输入：

```
   原始 trial 数据 (fixation_seq, node_rewards, chosen_path)
            │
            ▼
   ┌─────────────────────────────────────────────┐
   │  Stage 1: Exploration                        │
   │  输入：trials, geom, model_spec                │
   │  拟合：σ_min, α_obs, σ_prior, β_v, β_u, β_d  │
   │        + 离散偏置 β_side/switch/class          │
   │  输出：explore_params (dict), ll_explore       │
   └──────────────────┬──────────────────────────┘
                      │ explore_params
                      ▼
   ┌─────────────────────────────────────────────┐
   │  Stage 1.5: Belief Trajectory（过渡步骤）      │
   │  调用 run_trials_forward()                    │
   │  产出：belief_trajs + optional global_scaler  │
   │  内含：mu_traj, sigma_traj,                    │
   │        mu_path_traj, sigma_path_traj,           │
   │        fix_prob_seq                            │
   └─────────┬──────────────────┬───────────────┘
             │                  │
             ▼                  ▼
   ┌──────────────┐   ┌──────────────────┐
   │ Stage 2:    │   │ Stage 3:        │
   │ Stopping    │   │ Choice          │
   │             │   │                 │
   │ 输入：      │   │ 输入：          │
   │ belief_trajs│   │ trials,         │
   │             │   │ belief_trajs,   │
   │ 拟合：      │   │ geom            │
   │ θ_stop,β_s  │   │                 │
   │             │   │ 拟合：          │
   │ 输出：      │   │ β_choice_v,     │
   │ stop_params │   │ β_choice_u      │
   │ ll_stop     │   │                 │
   └──────────────┘   │ 输出：          │
                      │ choice_params   │
                      │ ll_choice       │
                      └──────────────────┘
```

**关键设计决策**：Stopping 和 Choice 阶段相互独立，都消费 Stage 1 的 belief 轨迹输出，可以并行执行。

### 入口函数

| 函数 | 用途 | 返回 |
|------|------|------|
| `fit_subject()` | 完整三阶段一键拟合 | `{"explore": {...}, "stop": {...}, "choice": {...}}` |
| `fit_exploration()` | 单独拟合探索参数 | `(explore_params, ll)` |
| `fit_stopping()` | 单独拟合停止参数 | `(stop_params, ll)` |
| `fit_choice()` | 单独拟合选择参数 | `(choice_params, ll)` |
| `fit_subject_from_saved()` | 从已保存的 belief 轨迹出发仅拟合停止+选择 | `{"stop": {...}, "choice": {...}}` |

## 3. model_spec 系统

`model_spec` 是一个字典，控制模型族的 4 个维度变体。它在整个管线中贯穿传递，决定参数数量、特征归一化策略和偏置项激活：

### 4 个维度

| 维度 | 键 | 取值 | 默认值 | 影响 |
|------|-----|------|--------|------|
| 参数分离模式 | `update_mode` | `single` / `init_sigma` / `separate` | `separate` | 控制 exploration 参数数量（2→4） |
| 归一化方式 | `normalization` | `raw` / `global_scaling` / `stepwise_zscore` | `stepwise_zscore` | 控制连续特征的标度策略 |
| 离散偏置 | `enabled_biases` | `("side","switch","class")` 的子集 | 三个全开 | 控制偏置参数数量（0→5） |
| 先验模式 | `sigma_prior_mode` | `learn` / `fixed` | `learn` | σ_prior 是否为自由参数 |

### 传播机制

```
用户传入 model_spec dict (部分或 None)
        │
        ▼
  normalize_model_spec()  ← 填充默认值、校验合法性、规范化排序
        │
        ├──→ exploration_param_keys() → 决定哪些参数进入优化器
        ├──→ bias_flags_from_spec()   → 决定哪些偏置向量非零
        ├──→ model_spec_suffix()      → 生成输出目录/文件后缀
        └──→ _normalization_code()    → 将字符串映射为整数编码供 Numba 内核
```

### 参数数量随 model_spec 变化的规则

| update_mode | σ 参数 | 权重参数 | 偏置参数(全开) | 总计(σ_prior=learn) |
|-------------|--------|---------|---------------|-------------------|
| single | 2 (σ_min, α_obs) | 3 (β_v, β_u, β_d) | 5 (side+switch+class1-3) | 11 |
| init_sigma | 3 (σ_min_init, σ_min_explore, α_obs) | 3 | 5 | 12 |
| separate | 4 (init独立+explore独立) | 3 | 5 | 13 |

## 4. 关键设计模式

### 4.1 两趟前向（Two-pass Forward）

`global_scaling` 归一化模式需要两趟计算：

1. **第一趟**（`run_trial_forward_raw`）：仅做贝叶斯更新，记录 raw 连续特征，不涉及归一化和概率计算
2. **全局 Scaler 拟合**（`_compute_global_scaler_from_trials`）：基于所有 trial 的 raw 特征计算全局 mean/std
3. **第二趟**（`finalize_trial_fix_prob_seq`）：用 scaler 对 raw 特征做归一化，再计算注视概率

其他模式（`stepwise_zscore`、`raw`）仅需一趟，每步在 14 节点内独立归一化。

### 4.2 Numba JIT 内核 + joblib 并行分块

batch.py 采用三层加速架构：

```
┌─────────────────────────────────────────────────────────────┐
│  上层：并行入口 (negll_*_batch)                               │
│  - joblib.Parallel 将 trial 切块                              │
│  - 每块一个 delayed 任务                                       │
│  - 最终 sum 各块 NLL                                          │
├─────────────────────────────────────────────────────────────┤
│  中层：批量入口 (negll_*_batch_numba)                          │
│  - 参数展开（动态键→固定顺序 13 维向量）                         │
│  - model_spec → bool 标志 + 整数编码                            │
├─────────────────────────────────────────────────────────────┤
│  底层：@njit(cache=True) 内核                                  │
│  - 纯循环，无 Python 对象开销                                   │
│  - 手写 mean/std/sigmoid（Numba 兼容）                          │
│  - log-sum-exp 技巧防止数值溢出                                 │
└─────────────────────────────────────────────────────────────┘
```

### 4.3 参数打包/解包（Pack/Unpack）

优化器处理的是 numpy 向量，而用户接口使用 dict。`_pack()` / `_unpack()` 函数在两者之间转换，键顺序由 `exploration_param_keys(model_spec)` 动态决定。batch.py 内部维护固定顺序的 13 参数向量（`_EXPLORATION_PARAM_ORDER`），通过 `_expand_explore_params_from_array()` 从动态键映射到固定位置。

### 4.4 兼容层包装器

`negll_*_trial_wrapper` 函数保持与已移除的 `loss.py` 的 API 兼容，用于测试和临时脚本。新代码应使用 `prepare_*_data()` + `negll_*_batch()` 组合。

### 4.5 优化器策略模式

`_optimize_with_strategy()` 统一分发 4 种优化策略：

| 策略 | 实现 | 多重启 | 适用场景 |
|------|------|--------|---------|
| `lbfgsb` | L-BFGS-B + 抖动多起点 | ✅ | 快速局部优化 |
| `de` | 差分演化（scipy） | ❌ | 全局搜索 |
| `de_lbfgsb` | DE + L-BFGS-B 两步法 | ❌ | 全局→局部精修 |
| `cmaes` | CMA-ES (需可选包 `cma`) | ❌ | 复杂景观 |

## 5. 数据流详述

### 5.1 Trial 数据格式

每个 trial 是一个 dict，包含：
- `fixation_seq`: list[int] — 注视序列（1-based 节点 ID，不含中央 O）
- `node_rewards`: ndarray(14,) — 14 个节点的真实奖励
- `chosen_path`: tuple[int,int,int] — 选择的路径（1-based 节点编号）
- `trial_id`: int — 试次编号

### 5.2 前向计算中的数据流

```
trial.fixation_seq  ───→  as_fixation_list()  ───→  校验后的注视列表
trial.node_rewards  ───→  as_float64_vector() ───→  float64 ndarray(14,)
geom                ───→  build_geometry()     ───→  {dist_matrix, path_indices, ...}

init_belief(mu_prior, σ_prior, fixation=O) ───→  mu₀(14,), σ₀(14,)
       │
       ▼ (逐步循环)
  bayesian_update(mu, σ, fixation_node, rewards, σ_min, α_obs) ───→  mu_new, σ_new
       │
       ├─→ compute_path_stats(mu, σ, path_indices) ───→  mu_path(8,), σ_path(8,)
       │
       ├─→ build_exploration_continuous_regressors() ───→  raw (14,3)
       │         │
       │         ▼ (归一化)
       │   normalize_exploration_continuous() ───→  norm (14,3)
       │         │
       │         ▼ (打分)
       │   fixation_prob() ───→  P(i_{t+1}) (14,) softmax 概率
       │
       └─→ decision_certainty(mu_path, σ_path) ───→  D_t (float)
```

### 5.3 信念轨迹序列化

`save_belief_trajs()` 保存核心信念数组（不含 fix_prob_seq，因为可从参数重新计算）。格式为 joblib 压缩字典，键 `belief_trajs` 包含 trial 列表，每个元素含 `mu_traj`, `sigma_traj`, `mu_path_traj`, `sigma_path_traj`。

## 6. 状态管理方式

### 纯函数无状态

- 所有函数均为纯函数：输入参数 + 函数调用 → 输出，无隐藏状态
- 信念轨迹等中间数据显式传递（而非存储在对象属性中）
- 所有随机性通过 `seed` 参数暴露，可完全复现

### 唯一的"状态"载体

| 载体 | 角色 | 持续性 |
|------|------|--------|
| `model_spec` dict | 配置透传 | 函数调用期间 |
| `prepared` dict | 预处理数据缓存 | 拟合调用期间 |
| `belief_trajs` list | 中间计算结果 | 可序列化到磁盘 |
| fit 输出 dict | 最终结果 | 持久化为 .joblib |
| joblib 文件 | 跨脚本数据交换 | 持久化 |

### 仿真中的局部状态

`simulate_trial()` 内部维护一个循环状态（`current_fixation`、`mu/sigma`），但封装在函数局部变量中，不逃逸到外部。

## 7. 错误处理与校验策略

### 7.1 分层校验

```
输入层（utils.py）
  ├── as_float64_vector()  → shape校验 + 有限性校验
  ├── as_fixation_list()   → 节点范围 [1,14] 校验
  ├── validate_fixation_node() → 节点范围 [0,14] 校验
  ├── normalize_path()     → 路径长度=3 校验
  └── normalize_model_spec() → 4 维度合法性校验

核心层（core.py）
  ├── sigma_min > 0, alpha_obs > 0
  ├── sigma 全部 > 0
  ├── dist_matrix shape (15,15)
  └── path_indices shape (8,3), 值域 [0,13]

批次层（batch.py）
  ├── trial / belief_trajs 长度一致性
  ├── chosen_path ∈ legal_paths
  └── D_seq 非空 1D 数组
```

### 7.2 数值稳定性保护

| 工具 | 位置 | 保护目标 |
|------|------|---------|
| `safe_log(x)` | utils.py | `clip(x, 1e-300, ∞)` 防 log(0) |
| `softmax(x)` | utils.py | 减 max + exp 裁剪 ≤ 700 |
| `sigmoid(x)` | utils.py | 分段计算防溢出 |
| `zscore_vector(x)` | utils.py | std ≤ 1e-12 时返回全零 |
| `obs_noise_sq()` | core.py | 指数输入裁剪 + 方差下界 1e-16 |
| `bayesian_update()` | core.py | σ² 裁剪 ≥ 1e-16 |
| Numba 内核 | batch.py | log-sum-exp + 概率裁剪 [1e-12, 1-1e-12] |

### 7.3 校验规则

- 所有校验失败均抛出 `ValueError` 或 `TypeError`，不静默吞错
- Numba 不可用时回退到纯 Python（极慢但不崩溃）
- `cma` 包不可用时给出明确安装指引

## 8. 索引约定

| 名称 | 外部（数据侧） | 内部（数组侧） | 转换 |
|------|---------------|---------------|------|
| 节点 ID | 1-14, 中心=0 | 0-13, 中心=0(索引) | `node_to_internal()` / `node_to_external()` |
| 路径 | (1,3,7) 等 1-based 元组 | path_indices 0-based 数组 | `LEGAL_PATHS[i]` ↔ `path_indices[i]` |
| fix_padded | 1-14, 0=padding | target_index = fix_padded - 1 | batch.py 内部 |

核心规则：`fixation_seq` 和 `chosen_path` 在试次数据中始终使用 1-based；中央 O (索引 0) 不出现在 `fixation_seq` 中。
