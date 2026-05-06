# 面向过程设计文档（代码实现版）

## 基于 Value 与 Uncertainty 的猴子探索—选择模型

**语言：** Python 3.10+　**风格：** 纯函数式（面向过程）

---

## 1. 设计原则

所有计算写成 `(输入数组, params dict) -> 输出数组` 的纯函数，无隐藏状态：

| 方面 | 约定 |
|---|---|
| 参数 | 三个独立 dict（explore / stop / choice） |
| 几何常量 | `build_geometry(l=1.0)` → dict，session 级不可变 |
| 信念状态 | `(mu, sigma)` ndarray 对 `shape=(14,)`；路径层按需派生 `shape=(8,)` |
| 前向/拟合/仿真 | 独立模块，显式传入全部数据，无闭包隐式状态 |
| 数值保护 | 方差下界 1e-16、exp 裁剪 700、log 底界 1e-300、zscore 零方差检测 1e-12 |

---

## 2. 文件结构

```text
model/
├── constants.py     # 常量：维度、模型规格默认值、参数 bounds、数值保护常量、优化器选项
├── geometry.py      # build_geometry()：坐标、距离矩阵、合法路径、左右侧掩码、位置类
├── utils.py         # 数值工具：softmax/sigmoid/safe_log、z-score、输入校验、model_spec 管理
├── core.py          # 核心数学：obs_noise、Bayesian update、路径统计、regressor 构建、归一化、打分、概率
├── forward.py       # 前向计算：init_belief、run_trial_forward_raw、run_trials_forward、belief 序列化
├── batch.py         # 批量 NLL：Numba JIT 内核 + 数据预处理 + 块级并行
├── fit.py           # 三阶段拟合 + 优化器策略（L-BFGS-B / DE / DE+LBFGS / CMA-ES）
├── simulate.py      # 生成式仿真：simulate_trial / simulate_batch
└── __init__.py      # 公共 API re-export
```

> 无 `loss.py`。原 loss.py 函数已由 `batch.py` 中的 `negll_*_trial_wrapper` 替代并在 `__init__.py` 中以兼容名 `negll_exploration`/`negll_stopping`/`negll_choice` 重新导出。

---

## 3. 数据结构

### 3.1 参数 dict

```python
# Exploration — 固定参数
EXPLORE_FIXED_PARAMS = {"mu_prior": 3.5}

# Exploration — 待拟合参数（13 个，键随 model_spec 动态变化）
explore_params = {
    "sigma_prior": 10.0,               # (0.2, 60.0), > 0
    "sigma_min_init": 0.2,             # (0.005, 10.0), > 0
    "alpha_obs_init": 0.15,            # (0.005, 10.0), > 0
    "sigma_min_explore": 0.2,          # (0.005, 10.0), > 0
    "alpha_obs_explore": 0.15,         # (0.00001, 10.0), > 0
    "beta_v": 0.33,                    # (0.0, 20.0), >= 0
    "beta_u": 3.0,                     # (-100.0, 100.0), signed
    "beta_d": 0.0,                     # (0.0, 3.0), >= 0
    "beta_side": 0.0,                  # (-3.0, 3.0), signed
    "beta_switch": 0.0,                # (-3.0, 3.0), signed
    "beta_class1": 0.0,                # (-6.0, 6.0), signed
    "beta_class2": 0.0,                # (-6.0, 6.0), signed
    "beta_class3": 0.0,                # (-6.0, 6.0), signed
}

# Stopping（2 个参数）
stop_params = {"theta_stop": 1.5, "beta_s": 3.0}   # (-8.0, 15.0) / (0.01, 30.0)

# Choice（2 个参数）
choice_params = {"beta_choice_v": 1.0, "beta_choice_u": -0.5}  # (0.0, 20.0) / (-100.0, 100.0)
```

探索参数键由 `exploration_param_keys(model_spec)` 动态生成：
- `sigma_prior_mode="learn"` → 包含 `sigma_prior`；`"fixed"` → 不包含，使用 `sigma_prior_value`
- `update_mode="single"` → `sigma_min` + `alpha_obs`（共用）
- `update_mode="init_sigma"` → `sigma_min_init` + `sigma_min_explore` + `alpha_obs`（共用）
- `update_mode="separate"` → 四键完全独立
- `enabled_biases` 中的偏置项才对应生成 `beta_side`/`beta_switch`/`beta_class{1,2,3}`

### 3.2 几何常量 dict（`build_geometry(l=1.0)`）

```python
geom = {
    "l": float,                     # 固定为 1.0
    "node_coords": ndarray(14, 2),  # 节点 1..14 坐标
    "all_coords": ndarray(15, 2),   # 索引 0=O, 1..14=节点
    "dist_matrix": ndarray(15, 15), # 欧式距离矩阵
    "legal_paths": list[tuple],     # 8 条合法路径
    "path_indices": ndarray(8, 3),  # 0-based 索引
    "side_left_mask": ndarray(14,), # float64, 左侧=1.0, 右侧=0.0
    "position_class_index": ndarray(14,), # int64, 四类空间位置 0..3
}
```

### 3.3 Trial 数据 dict

```python
trial = {
    "trial_id": int,
    "node_rewards": ndarray(14,),   # 节点奖励值
    "fixation_seq": list[int],      # 1..14 的探索注视序列
    "chosen_path": tuple,           # 如 (2, 6, 14)
}
```

### 3.4 信念状态

```python
mu:    ndarray(14,)     # 节点层 value
sigma: ndarray(14,)     # 节点层 uncertainty（标准差）
mu_path:    ndarray(8,) # 路径层 value（8 条合法路径）
sigma_path: ndarray(8,) # 路径层 uncertainty
```

---

## 4. 核心计算函数（`core.py`）

### 4.1 观测噪声

```python
def obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs) -> ndarray:
    """σ²_obs,j = σ²_min * exp(α * d²(fixation, j)), shape=(14,)"""
```

触发条件：σ_min > 0, α_obs > 0, fixation_node ∈ [0,14]

### 4.2 贝叶斯更新

```python
def bayesian_update(mu, sigma, fixation_node, node_rewards,
                    dist_matrix, sigma_min, alpha_obs) -> tuple[ndarray, ndarray]:
    """对所有 14 节点同步更新。sigma_new² = 1/(1/sigma² + 1/sigma²_obs)
       mu_new = sigma_new² * (mu/sigma² + r/sigma²_obs)"""
```

直接使用真实 node_rewards，不采样。sigma 接口为 SD，内部转方差。

### 4.3 路径统计量

```python
def compute_path_stats(mu, sigma, path_indices) -> tuple[ndarray, ndarray]:
    """mu_p = Σ mu_i; sigma_p = sqrt(Σ sigma_i²); 返回 (8,)"""
```

### 4.4 探索 regressor 构建与归一化

```python
# 连续特征: shape=(14, 3) — [mu, sigma, dist]
def build_exploration_continuous_regressors(mu, sigma, current_fixation, dist_matrix) -> ndarray

# 偏置向量: shape=(14,) — side + switch + class
def build_exploration_bias_vector(current_fixation, side_left_mask, position_class_index,
    beta_side, beta_switch, beta_class1..3, model_spec=None) -> ndarray

# 归一化（三种模式）
def normalize_exploration_continuous(continuous, normalization,
    global_mean=None, global_std=None) -> ndarray
```

### 4.5 探索打分与概率

```python
def fixation_scores(mu, sigma, current_fixation, dist_matrix, side_left_mask,
    position_class_index, beta_v, beta_u, beta_d,
    beta_side, beta_switch, beta_class1, beta_class2, beta_class3,
    model_spec=None, global_mean=None, global_std=None) -> ndarray:
    """S_i = β_v*z(μ) + β_u*z(σ) - β_d*z(d) + bias; shape=(14,)"""

def fixation_prob(...) -> ndarray:
    """P(i) = softmax(S_i); shape=(14,) sum=1"""
```

高层 API `fixation_scores` / `fixation_prob` 内部调用 regressor 构建→归一化→偏置→打分→softmax。

### 4.6 停止与选择

```python
def decision_certainty(mu_path, sigma_path) -> float:
    """D_t = (μ_lead - μ_runner) / sqrt(σ²_lead + σ²_runner + 1e-8)"""

def stop_probability(D_t, theta_stop, beta_s) -> float:
    """sigmoid(β_s * (D_t - θ_stop))"""

def choice_prob(mu_path, sigma_path, beta_choice_v, beta_choice_u,
    model_spec=None, global_mean=None, global_std=None) -> ndarray:
    """S_p = β_v*z(μ_p) + β_u*z(σ_p); P=softmax(S_p); shape=(8,)"""
```

---

## 5. 前向计算（`forward.py`）

### 5.1 初始化

```python
def _get_update_params(explore_params, stage, model_spec=None) -> tuple[float, float]:
    """stage="init"|"explore" → (sigma_min, alpha_obs)。行为由 model_spec 控制。"""

def init_belief(node_rewards, dist_matrix, explore_params, model_spec=None) -> tuple[ndarray, ndarray]:
    """先验 μ=3.5, σ=σ_prior → 中央白点（fixation_node=0）一次贝叶斯更新 → 初始 belief"""
```

### 5.2 单 Trial 前向（两趟分离）

```python
def run_trial_forward_raw(explore_params, node_rewards, fixation_seq, geom,
    model_spec=None) -> dict:
    """重放 belief 更新，缓存 raw 连续 regressor。返回:
       mu_traj (T+1,14), sigma_traj, mu_path_traj (T+1,8), sigma_path_traj,
       raw_reg_traj (T,14,3), current_fix_before (T,)"""

def finalize_trial_fix_prob_seq(raw_forward, explore_params, geom,
    model_spec=None, global_scaler=None) -> list[ndarray]:
    """基于 raw regressor + scaler 生成 fixation 概率序列 (list of (14,))"""

def run_trials_forward(explore_params, trials, geom, model_spec=None) -> tuple[list[dict], dict|None]:
    """批量前向。global_scaling 模式：先跑 raw→拟合 global scaler→再跑 finalize。
       返回 (belief_trajs 列表, global_scaler 或 None)"""
```

每个 belief_traj 包含：`mu_traj`, `sigma_traj`, `mu_path_traj`, `sigma_path_traj`, `fix_prob_seq`。

### 5.3 轨迹序列化

```python
def compute_D_seq(mu_path_traj, sigma_path_traj) -> ndarray:  # shape (T+1,) D_t 序列
def save_belief_trajs(belief_trajs, path) -> None:            # → .joblib
def load_belief_trajs(path) -> list[dict]:                     # ← .joblib
```

`save_belief_trajs` 仅保存核心 belief 数组（mu/sigma 轨迹），不含 fix_prob_seq。

---

## 6. 批量 NLL 计算（`batch.py`）

### 6.1 数据预处理

```python
def prepare_exploration_data(trials, geom, model_spec=None, param_keys=None) -> dict:
    """返回: node_rewards (N,14), fix_padded (N,Tmax), active_mask, target_index,
       dist_to_nodes (15,14), dist_sq_to_nodes, side_left_mask, position_class_index,
       path_indices, trial_ids, model_spec, param_keys"""

def prepare_stopping_data(belief_trajs) -> dict:
    """返回: D_padded (N,Lmax), active_mask, labels (最后步=1, 其余=0), trial_ids"""

def prepare_choice_data(trials, belief_trajs, geom, model_spec=None) -> dict:
    """返回: final_mu_path (N,8), final_sigma_path, chosen_indices, trial_ids, model_spec"""
```

### 6.2 Numba JIT 内核

三阶段各有一个 `@njit(cache=True)` 内核，直接在批量数组上运算：

- `_negll_exploration_batch_numba_kernel(full, node_rewards, fix_padded, active_mask, ...)` — 内置 13 参数全流程：初始化→滚动更新→归一化→打分→log-softmax NLL
- `_negll_stopping_batch_numba_kernel(theta_stop, beta_s, D_padded, active_mask, labels)` — 逐步 binary cross-entropy
- `_negll_choice_batch_numba_kernel(beta_choice_v, beta_choice_u, final_mu_path, final_sigma_path, chosen_indices, norm_code)` — 逐 trial cross-entropy

### 6.3 批量入口（支持并行分块）

```python
def negll_exploration_batch(param_array, prepared, backend="numba",
    n_jobs=1, parallel_backend="loky") -> float:
    """n_jobs>1 时按 trial 分块并行求和（joblib.Parallel）"""

def negll_stopping_batch(...) -> float:   # 同上
def negll_choice_batch(...) -> float:     # 同上
```

### 6.4 向后兼容包装器

```python
def negll_exploration_trial_wrapper(explore_params, trials, geom, model_spec=None) -> float:
    """逐 trial 风格 API（等价于原 loss.py negll_exploration），内部走批量后端"""

def negll_stopping_trial_wrapper(stop_params, D_seq_list) -> float:  # 同上
def negll_choice_trial_wrapper(choice_params, final_states, chosen_indices, model_spec=None) -> float:  # 同上
```

在 `__init__.py` 中以 `negll_exploration` / `negll_stopping` / `negll_choice` 名导出。

---

## 7. 拟合流程（`fit.py`）

### 7.1 优化器策略

```python
def get_explore_keys(model_spec=None) -> list[str]:      # 动态参数键
def get_default_explore_params(model_spec=None) -> dict:  # 默认初始值

# 四种优化策略
def _run_lbfgsb(objective, x0_base, bounds, seed, verbose, n_restarts, ...) -> (x, val)
def _run_de(objective, bounds, seed, verbose, ...) -> (x, val)
def _run_cmaes(objective, x0_base, bounds, seed, verbose, ...) -> (x, val)  # 需 pip install cma

def _optimize_with_strategy(objective, x0_base, bounds, seed, verbose, optimizer,
    n_restarts, stage_name, lbfgsb_options) -> (x, val):
    """路由到 lbfgsb / de / de_lbfgsb / cmaes。de_lbfgsb 先全局 DE 再用 L-BFGS-B polish。"""
```

### 7.2 三阶段拟合函数

```python
def fit_exploration(trials, geom, init_explore_params, model_spec=None,
    n_restarts=10, seed=0, verbose=False, optimizer="lbfgsb",
    backend="numba", n_jobs=None, parallel_backend="loky",
    prepared_data=None) -> tuple[dict, float]:
    """拟合 exploration 参数（最多 13 个）。返回 (best_params + EXPLORE_FIXED_PARAMS, ll)"""

def compute_belief_trajectories(explore_params, trials, geom,
    model_spec=None) -> tuple[list[dict], dict|None]:
    """用拟合后的 explore_params 重放全部 trial → belief trajectories + optional global scaler"""

def fit_stopping(belief_trajs, init_stop_params, ...) -> tuple[dict, float]:
    """在 belief 轨迹上拟合 θ_stop 和 β_s（2 个参数）"""

def fit_choice(trials, belief_trajs, geom, init_choice_params, ...) -> tuple[dict, float]:
    """在末时刻路径 belief 上拟合 β_v^choice 和 β_u^choice（2 个参数）"""
```

### 7.3 完整 Subject 拟合

```python
def fit_subject(trials, geom, init_params, model_spec=None,
    n_restarts=10, belief_save_path=None, verbose=False,
    optimizer="lbfgsb", backend="numba", n_jobs=None) -> dict:
    """完整三阶段流程:
       1. fit_exploration() → explore_params + ll
       2. compute_belief_trajectories() → belief_trajs + global_scaler
       3. fit_stopping() → stop_params + ll
       4. fit_choice() → choice_params + ll
       返回 {"explore": {...}, "stop": {...}, "choice": {...}}"""

def fit_subject_from_saved(trials, geom, belief_load_path, init_params, ...) -> dict:
    """加载已保存 belief 轨迹，跳过 exploration，仅拟合 stopping + choice"""
```

命令行入口 `scripts/2.fit_subject_stages.py` 的 `main()` 默认仅执行 exploration 和 choice；stopping 阶段函数保留为可单独调用入口。

---

## 8. 仿真流程（`simulate.py`）

```python
def simulate_trial(explore_params, stop_params, choice_params, node_rewards, geom,
    model_spec=None, max_steps=20, rng=None, normalization_stats=None) -> dict:
    """生成一个合成 trial。
       1. init_belief（中央注视初始化）
       2. 循环：fixation_prob → 采样下一眼 → bayesian_update → 停止判断
       3. 停止后：choice_prob → 采样最终路径
       返回: fixation_seq, chosen_path, forced_stop, D_seq, choice_probs, reward"""

def simulate_batch(explore_params, stop_params, choice_params, node_rewards, geom,
    model_spec=None, n_repeats=200, max_steps=20, seed=0,
    normalization_stats=None) -> list[dict]:
    """对单组 reward 配置生成 n_repeats 个合成 trial"""
```

`normalization_stats` 仅在 `global_scaling` 模式时需要，格式：
```python
{"exploration_mean": (3,), "exploration_std": (3,), "choice_mean": (2,), "choice_std": (2,)}
```

---

## 9. 数值稳定性

| 风险点 | 处理 |
|---|---|
| softmax 上溢 | `x -= x.max()`，exp 输入裁剪到 700 |
| 贝叶斯更新除以零 | 方差/噪声下界 `1e-16` |
| 距离衰减 exp 上溢 | 指数输入裁剪到 `EXP_CLIP=700` |
| log(0) | 输入底界 `LOG_EPS=1e-300`（仅 numpy 路径；numba 内 1e-12） |
| z-score 零方差 | 标准差 ≤ 1e-12 时返回全 0 |
| D_t 分母为零 | 分母 + 1e-8 |
| sigmoid 溢出 | x≥0 时 `1/(1+exp(-x))`，x<0 时 `exp(x)/(1+exp(x))` |
| 停/选概率近 0/1 | clipping to [1e-12, 1-1e-12] |

---

## 10. 使用示例

### 构建几何常量
```python
from model import build_geometry
geom = build_geometry(l=1.0)
```

### 单 trial 仿真
```python
from model import simulate_trial

result = simulate_trial(
    explore_params={"mu_prior": 3.5, "sigma_prior": 10.0, "sigma_min_init": 0.2,
        "alpha_obs_init": 0.15, "sigma_min_explore": 0.2, "alpha_obs_explore": 0.15,
        "beta_v": 2.0, "beta_u": 4.0, "beta_d": 0.5,
        "beta_side": 0.3, "beta_switch": -0.8, "beta_class1": 2.1,
        "beta_class2": 1.4, "beta_class3": 1.0},
    stop_params={"theta_stop": 1.5, "beta_s": 3.0},
    choice_params={"beta_choice_v": 4.0, "beta_choice_u": -2.0},
    node_rewards=[...],  # 14 floats
    geom=geom,
)
```

### 分阶段拟合（命令行）
```bash
python scripts/2.fit_subject_stages.py \
    --joblib-path data/Xixi_clean.joblib \
    --output-dir outputs/subject_fit \
    --update-mode separate --normalization stepwise_zscore --biases side,switch,class \
    --optimizer de_lbfgsb --backend numba --n-restarts 10 --seed 0 --l 1.0
```

### 分阶段拟合（Python API）
```python
from model import fit_subject, get_default_explore_params, build_geometry

geom = build_geometry(l=1.0)
init_params = {
    **get_default_explore_params(),
    "theta_stop": 1.5, "beta_s": 3.0,
    "beta_choice_v": 1.0, "beta_choice_u": -0.5,
}
result = fit_subject(trials, geom, init_params, optimizer="de_lbfgsb")
# result["explore"]["params"] → exploration 拟合参数
# result["choice"]["params"] → choice 拟合参数
```
