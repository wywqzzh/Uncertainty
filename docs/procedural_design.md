# 面向过程设计文档

## 基于 Value 与 Uncertainty 的猴子探索—选择模型

**版本：** v1.1　　**语言：** Python 3.10+　　**风格：** 面向过程

---

## 目录

1. [设计思路](#1-设计思路)
2. [文件结构](#2-文件结构)
3. [数据结构约定](#3-数据结构约定)
4. [几何常量初始化](#4-几何常量初始化)
5. [核心计算函数](#5-核心计算函数)
   - 5.1 观测噪声
   - 5.2 贝叶斯更新
   - 5.3 路径统计量派生
   - 5.4 探索打分与注视概率
   - 5.5 决策确定度
   - 5.6 停止概率
   - 5.7 选择概率
6. [Trial 前向计算](#6-trial-前向计算)
7. [损失函数](#7-损失函数)
8. [拟合流程](#8-拟合流程)
9. [仿真流程](#9-仿真流程)
10. [数值稳定性](#10-数值稳定性)
11. [使用示例](#11-使用示例)
12. [参数总表](#12-参数总表)

---

## 1 设计思路

与面向对象版本（v3.0）相比，本设计做出以下调整：

| 方面 | OOP 版本 | 面向过程版本 |
|------|---------|------------|
| 参数 | `ModelParameters` dataclass | `dict`，键名与数学符号对应 |
| 几何 | `TaskGeometry` 类实例 | `build_geometry()` 返回 `dict`，session 级常量 |
| 信念状态 | `BeliefState` 对象，含自动派生路径层 | `(mu, sigma)` 两个 `ndarray`，路径层按需计算 |
| 各策略 | `ObservationModel`、`ExplorationPolicy` 等类 | 独立函数，显式传入所需 arrays 和 params |
| 主循环 | `Simulator.run_trial()` | `run_trial_forward()` 纯函数 |
| 拟合 | `Fitter` 类 | `fit_exploration()`、`fit_stopping()`、`fit_choice()` 三个函数 |

**核心原则：** 所有计算都是 `(输入数组, params dict) → 输出数组` 的纯函数，无隐藏状态，便于调试、测试和并行拟合。

**v1.1 相对 v1.0 的变更：**

1. **三阶段参数彻底解耦**：参数 dict 拆分为三个独立 dict（`explore_params` / `stop_params` / `choice_params`），每个拟合函数只接受和使用本阶段参数，不传入其他阶段参数。
2. **`run_trial_forward()` 只负责 exploration**：函数仅接受 `explore_params`，输出节点层和路径层的信念轨迹（`mu_traj` / `sigma_traj` / `mu_path_traj` / `sigma_path_traj`）。不再在内部计算 `D_seq`——决策确定度的计算移至 stopping 阶段，作为独立函数 `compute_D_seq()`。
3. **信念轨迹可落盘复用**：exploration 拟合后通过 `save_belief_trajs()` / `load_belief_trajs()` 将轨迹序列化到 `.npz`，stopping 和 choice 阶段直接加载，无需重新运行 exploration 前向计算。
4. **拟合使用 L-BFGS-B + 显式 bounds**：每个参数设置合理的上下界，替代 Nelder-Mead + 对数变换。

---

## 2 文件结构

```
model/
├── geometry.py     # build_geometry()：几何常量，session 级，调用一次
├── core.py         # 所有核心计算函数（观测、更新、打分、选择…）
├── forward.py      # run_trial_forward()：单 trial 完整前向计算
├── loss.py         # negll_exploration / negll_stopping / negll_choice
├── fit.py          # fit_exploration / fit_stopping / fit_choice
├── simulate.py     # simulate_trial / simulate_batch
└── utils.py        # softmax、sigmoid 等数值工具
```

---

## 3 数据结构约定

### 3.1 参数 dict（按阶段拆分）

参数分为三个独立 dict，每个拟合函数只接受本阶段的 dict，**不传入其他阶段参数**。

```python
# ── 阶段 1：Exploration（8 个参数）─────────────────────────────
explore_params = {
    "mu_prior":    3.5,   # 节点先验均值
    "sigma_prior": 2.0,   # 节点先验标准差         (> 0)
    "sigma_min":   0.5,   # 最小观测噪声标准差      (> 0)
    "alpha_obs":   0.3,   # 噪声随距离增长速率      (> 0)
    "beta_v":      1.2,   # value 权重             (≥ 0)
    "beta_u":      0.8,   # uncertainty 权重       (≥ 0)
    "beta_d":      0.5,   # 距离成本权重            (≥ 0)
    "beta_t1":     2.0,   # softmax temperature   (> 0)
}

# ── 阶段 2：Stopping（2 个参数）──────────────────────────────────
stop_params = {
    "theta_stop":  1.5,   # 停止阈值
    "beta_s":      3.0,   # sigmoid 陡峭程度        (> 0)
}

# ── 阶段 3：Choice（3 个参数）────────────────────────────────────
choice_params = {
    "beta_choice_v": 1.0, # 路径 value 权重         (≥ 0)
    "beta_choice_u": 0.5, # 路径 uncertainty 惩罚   (≥ 0)
    "beta_t2":       2.5, # softmax temperature    (> 0)
}
```

### 3.2 几何常量 dict（由 `build_geometry()` 生成）

```python
geom = {
    "l":              float,         # 边长，屏幕单位
    "node_coords":    ndarray(14,2), # 节点坐标（单位 l），索引 0~13 对应节点 1~14
    "all_coords":     ndarray(15,2), # 索引 0=O，1~14=节点
    "dist_matrix":    ndarray(15,15),# 欧式距离，索引 0=O，1~14=节点
    "legal_paths":    list[tuple],   # 8 条路径，每条为节点编号三元组
    "path_indices":   ndarray(8,3),  # 同上，但转为数组索引（0~13），shape (8,3)
}
```

### 3.3 Trial 数据 dict

```python
trial = {
    "trial_id":    int,
    "node_rewards": ndarray(14,),  # 节点 1~14 的真实奖励（索引 0~13）
    "fixation_seq": list[int],     # 自由探索序列，节点编号（1~14）
    "chosen_path":  tuple,         # 最终选择路径，如 (2, 6, 14)
}
```

### 3.4 信念状态

```python
# 信念状态不封装为对象，直接用两个 ndarray 传递
mu:    ndarray(14,)   # 节点价值均值
sigma: ndarray(14,)   # 节点不确定性标准差（> 0）

# 路径层统计量在需要时调用 compute_path_stats() 计算
mu_path:    ndarray(8,)
sigma_path: ndarray(8,)
```

---

## 4 几何常量初始化

```python
# geometry.py

import numpy as np
from scipy.spatial import distance_matrix as scipy_dist

LEGAL_PATHS = [
    (1, 3, 7),  (1, 3, 8),
    (1, 4, 9),  (1, 4, 10),
    (2, 5, 11), (2, 5, 12),
    (2, 6, 13), (2, 6, 14),
]  # 路径索引 0~7

def build_geometry(l: float = 1.0) -> dict:
    """
    构建任务几何常量字典。Session 级别调用一次，供所有 trial 和函数共享。

    坐标系：中央白点 O 为原点，x 向右，y 向上，单位为 l。
    节点编号 1~14，数组索引 0~13；O 在 dist_matrix 中为索引 0。

    返回
    ----
    dict，含 l / node_coords / all_coords / dist_matrix / legal_paths / path_indices
    """
    A = 1.0 + np.sqrt(3) / 2  # ≈ 1.866

    # 14 个节点坐标（单位 l），顺序与节点编号 1~14 一致
    node_coords = np.array([
        [-1.0,    0.0   ],   # 1
        [+1.0,    0.0   ],   # 2
        [-A,      +0.5  ],   # 3
        [-A,      -0.5  ],   # 4
        [+A,      +0.5  ],   # 5
        [+A,      -0.5  ],   # 6
        [-(A + np.cos(np.radians(15))),  +(0.5 - np.sin(np.radians(15)))],  # 7
        [-(A + np.cos(np.radians(75))),  +(0.5 + np.sin(np.radians(75)))],  # 8
        [-(A + np.cos(np.radians(75))),  -(0.5 + np.sin(np.radians(75)))],  # 9
        [-(A + np.cos(np.radians(15))),  -(0.5 - np.sin(np.radians(15)))],  # 10
        [+(A + np.cos(np.radians(75))),  +(0.5 + np.sin(np.radians(75)))],  # 11
        [+(A + np.cos(np.radians(15))),  +(0.5 - np.sin(np.radians(15)))],  # 12
        [+(A + np.cos(np.radians(15))),  -(0.5 - np.sin(np.radians(15)))],  # 13
        [+(A + np.cos(np.radians(75))),  -(0.5 + np.sin(np.radians(75)))],  # 14
    ], dtype=np.float64) * l

    center_coord = np.array([[0.0, 0.0]], dtype=np.float64)
    all_coords   = np.vstack([center_coord, node_coords])  # (15, 2)，索引 0=O，1~14=节点
    dist_mat     = scipy_dist(all_coords, all_coords)       # (15, 15)

    # 路径的节点编号 → 数组索引（0~13）
    path_indices = np.array(
        [[i-1, j-1, k-1] for (i, j, k) in LEGAL_PATHS],
        dtype=np.int32
    )  # (8, 3)

    return {
        "l":           l,
        "node_coords": node_coords,
        "all_coords":  all_coords,
        "dist_matrix": dist_mat,
        "legal_paths": LEGAL_PATHS,
        "path_indices": path_indices,
    }
```

---

## 5 核心计算函数

```python
# core.py

import numpy as np
from utils import softmax, sigmoid
```

### 5.1 观测噪声

```python
def obs_noise_sq(fixation_node: int,
                 dist_matrix: np.ndarray,
                 sigma_min: float,
                 alpha_obs: float) -> np.ndarray:
    """
    以 fixation_node 为中心，计算对全部 14 个任务节点的观测噪声方差。

        σ²_obs,j = σ_min² · exp(α · d(f, j)²)

    参数
    ----
    fixation_node : int    注视位置编号（0=O，1~14=任务节点）
    dist_matrix   : (15,15) 距离矩阵

    返回
    ----
    ndarray (14,)  观测噪声方差
    """
    d_sq = dist_matrix[fixation_node, 1:15] ** 2   # (14,)
    return sigma_min**2 * np.exp(alpha_obs * d_sq)
```

### 5.2 贝叶斯更新

```python
def bayesian_update(mu: np.ndarray,
                    sigma: np.ndarray,
                    fixation_node: int,
                    node_rewards: np.ndarray,
                    dist_matrix: np.ndarray,
                    sigma_min: float,
                    alpha_obs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    执行一次贝叶斯更新，对全部 14 个节点同时计算。

        σ²_new = 1 / (1/σ² + 1/σ²_obs)
        μ_new  = σ²_new · (μ/σ² + r/σ²_obs)

    使用真实奖励值 node_rewards 作为观测，不采样噪声。

    参数
    ----
    mu, sigma      : ndarray (14,)  当前节点信念
    fixation_node  : int            注视位置（0=O，1~14）
    node_rewards   : ndarray (14,)  节点真实奖励值

    返回
    ----
    mu_new, sigma_new : ndarray (14,)
    """
    noise_sq  = obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs)
    prior_sq  = sigma ** 2

    sigma_sq_new = 1.0 / (1.0 / prior_sq + 1.0 / noise_sq)
    mu_new       = sigma_sq_new * (mu / prior_sq + node_rewards / noise_sq)
    sigma_new    = np.sqrt(np.clip(sigma_sq_new, 1e-16, None))

    return mu_new, sigma_new
```

### 5.3 路径统计量派生

```python
def compute_path_stats(mu: np.ndarray,
                       sigma: np.ndarray,
                       path_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    由节点层表征派生全部 8 条路径的统计量。

        μ_p = μ_i + μ_j + μ_k
        σ_p = sqrt(σ_i² + σ_j² + σ_k²)

    参数
    ----
    mu, sigma     : ndarray (14,)
    path_indices  : ndarray (8, 3)  每行为路径三节点的数组索引（0~13）

    返回
    ----
    mu_path   : ndarray (8,)
    sigma_path: ndarray (8,)
    """
    mu_p    = mu[path_indices].sum(axis=1)                          # (8,)
    var_p   = (sigma[path_indices] ** 2).sum(axis=1)                # (8,)
    sigma_p = np.sqrt(var_p)
    return mu_p, sigma_p
```

### 5.4 探索打分与注视概率

```python
def fixation_scores(mu: np.ndarray,
                    sigma: np.ndarray,
                    current_fixation: int,
                    dist_matrix: np.ndarray,
                    beta_v: float,
                    beta_u: float,
                    beta_d: float) -> np.ndarray:
    """
    计算 14 个候选节点的探索打分。

        S_i = β_v·μ_i + β_u·σ_i - β_d·d(current, i)

    参数
    ----
    current_fixation : int  当前注视节点（0=O，1~14）

    返回
    ----
    ndarray (14,)
    """
    d = dist_matrix[current_fixation, 1:15]   # (14,)
    return beta_v * mu + beta_u * sigma - beta_d * d


def fixation_prob(mu: np.ndarray,
                  sigma: np.ndarray,
                  current_fixation: int,
                  dist_matrix: np.ndarray,
                  beta_v: float,
                  beta_u: float,
                  beta_d: float,
                  beta_t1: float) -> np.ndarray:
    """
    由探索打分经 softmax 得到注视概率分布。

        P(i_{t+1}=i) = softmax(β_t1 · S_i)，在 14 个节点上归一化

    返回
    ----
    ndarray (14,)
    """
    s = fixation_scores(mu, sigma, current_fixation,
                        dist_matrix, beta_v, beta_u, beta_d)
    return softmax(beta_t1 * s)
```

### 5.5 决策确定度

```python
def decision_certainty(mu_path: np.ndarray,
                       sigma_path: np.ndarray) -> float:
    """
    计算领先路径与第二领先路径之间的可分性。

        D_t = (μ_lead - μ_runner) / sqrt(σ²_lead + σ²_runner + ε)

    返回
    ----
    float  D_t
    """
    sorted_idx = np.argsort(mu_path)[::-1]
    p_lead, p_runner = sorted_idx[0], sorted_idx[1]

    delta = mu_path[p_lead] - mu_path[p_runner]
    denom = np.sqrt(sigma_path[p_lead]**2 + sigma_path[p_runner]**2 + 1e-8)
    return float(delta / denom)
```

### 5.6 停止概率

```python
def stop_probability(D_t: float,
                     theta_stop: float,
                     beta_s: float) -> float:
    """
    P(y_t=1) = sigmoid(β_s · (D_t - θ_stop))

    返回
    ----
    float  停止概率 ∈ [0, 1]
    """
    return sigmoid(beta_s * (D_t - theta_stop))
```

### 5.7 选择概率

```python
def choice_prob(mu_path: np.ndarray,
                sigma_path: np.ndarray,
                beta_choice_v: float,
                beta_choice_u: float,
                beta_t2: float) -> np.ndarray:
    """
    计算 8 条合法路径的最终选择概率。

        S_p = β_1·μ_p - β_2·σ_p
        P(choose p) = softmax(β_t2 · S_p)

    返回
    ----
    ndarray (8,)
    """
    s_p = beta_choice_v * mu_path - beta_choice_u * sigma_path
    return softmax(beta_t2 * s_p)
```

---

## 6 Trial 前向计算

```python
# forward.py
```

### 6.1 初始化

```python
def init_belief(node_rewards: np.ndarray,
                dist_matrix: np.ndarray,
                explore_params: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    构造 trial 开始时的初始信念状态（t=0）。

    流程：
      1. 以全局先验 (μ_prior, σ_prior) 初始化所有节点；
      2. 以中央白点 O（dist_matrix 索引 0）为注视位置，执行一次贝叶斯更新。

    只使用 explore_params，不依赖其他阶段参数。

    返回
    ----
    mu0, sigma0 : ndarray (14,)
    """
    p = explore_params
    mu0    = np.full(14, p["mu_prior"],    dtype=np.float64)
    sigma0 = np.full(14, p["sigma_prior"], dtype=np.float64)
    return bayesian_update(mu0, sigma0,
                           fixation_node=0,
                           node_rewards=node_rewards,
                           dist_matrix=dist_matrix,
                           sigma_min=p["sigma_min"],
                           alpha_obs=p["alpha_obs"])
```

### 6.2 单 Trial 前向（仅 Exploration）

```python
def run_trial_forward(explore_params: dict,
                      node_rewards: np.ndarray,
                      fixation_seq: list[int],
                      geom: dict) -> dict:
    """
    给定真实探索序列，运行单个 trial 的 Exploration 前向计算。

    **只接受 explore_params，不涉及 stop_params / choice_params。**
    输出中不包含 D_seq——决策确定度属于 Stopping 阶段，见 compute_D_seq()。

    参数
    ----
    explore_params : dict（8 个 exploration 参数）
    node_rewards   : ndarray (14,)
    fixation_seq   : list[int]，节点编号（1~14），长度 T（可为 0）
    geom           : build_geometry() 返回的常量 dict

    返回
    ----
    dict：
      "mu_traj"         : ndarray (T+1, 14)  节点均值轨迹
      "sigma_traj"      : ndarray (T+1, 14)  节点标准差轨迹
      "mu_path_traj"    : ndarray (T+1, 8)   路径均值轨迹
      "sigma_path_traj" : ndarray (T+1, 8)   路径标准差轨迹
      "fix_prob_seq"    : list[ndarray(14,)], 长度 T
                          每步更新前的注视概率（供 exploration LL 使用）
    """
    dist_matrix  = geom["dist_matrix"]
    path_indices = geom["path_indices"]
    p            = explore_params
    T            = len(fixation_seq)

    # ── t=0：初始化 ──────────────────────────────────────────────
    mu, sigma = init_belief(node_rewards, dist_matrix, p)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

    mu_traj         = np.empty((T + 1, 14))
    sigma_traj      = np.empty((T + 1, 14))
    mu_path_traj    = np.empty((T + 1, 8))
    sigma_path_traj = np.empty((T + 1, 8))
    fix_prob_seq    = []

    mu_traj[0]         = mu
    sigma_traj[0]      = sigma
    mu_path_traj[0]    = mu_path
    sigma_path_traj[0] = sigma_path

    current_fix = 0   # 初始注视位置 = O

    # ── t=1…T：逐步贝叶斯更新 ──────────────────────────────────
    for t, fix_node in enumerate(fixation_seq, start=1):
        # 在更新前计算本步注视概率（用于 exploration LL）
        prob = fixation_prob(
            mu, sigma, current_fix, dist_matrix,
            p["beta_v"], p["beta_u"], p["beta_d"], p["beta_t1"]
        )
        fix_prob_seq.append(prob)

        mu, sigma = bayesian_update(
            mu, sigma, fix_node, node_rewards, dist_matrix,
            p["sigma_min"], p["alpha_obs"]
        )
        mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

        mu_traj[t]         = mu
        sigma_traj[t]      = sigma
        mu_path_traj[t]    = mu_path
        sigma_path_traj[t] = sigma_path
        current_fix        = fix_node

    return {
        "mu_traj":         mu_traj,
        "sigma_traj":      sigma_traj,
        "mu_path_traj":    mu_path_traj,
        "sigma_path_traj": sigma_path_traj,
        "fix_prob_seq":    fix_prob_seq,
    }
```

### 6.3 信念轨迹的序列化与加载

```python
def save_belief_trajs(belief_trajs: list[dict], path: str) -> None:
    """
    将所有 trial 的信念轨迹保存为 .npz 文件。

    保存内容（每个 trial 一组 key，前缀为 trial 索引）：
      {trial_idx}_mu_traj, {trial_idx}_sigma_traj,
      {trial_idx}_mu_path_traj, {trial_idx}_sigma_path_traj

    参数
    ----
    path : str  文件路径，如 "subject01_belief_trajs.npz"
    """
    arrays = {}
    for i, traj in enumerate(belief_trajs):
        for key in ("mu_traj", "sigma_traj", "mu_path_traj", "sigma_path_traj"):
            arrays[f"{i}_{key}"] = traj[key]
    arrays["n_trials"] = np.array([len(belief_trajs)])
    np.savez_compressed(path, **arrays)


def load_belief_trajs(path: str) -> list[dict]:
    """
    从 .npz 文件加载信念轨迹列表。

    返回
    ----
    list[dict]，与 run_trial_forward() 输出格式相同（不含 fix_prob_seq）
    """
    data = np.load(path)
    n    = int(data["n_trials"][0])
    return [
        {
            "mu_traj":         data[f"{i}_mu_traj"],
            "sigma_traj":      data[f"{i}_sigma_traj"],
            "mu_path_traj":    data[f"{i}_mu_path_traj"],
            "sigma_path_traj": data[f"{i}_sigma_path_traj"],
        }
        for i in range(n)
    ]


def compute_D_seq(mu_path_traj: np.ndarray,
                  sigma_path_traj: np.ndarray) -> np.ndarray:
    """
    由路径层信念轨迹计算每时刻的决策确定度序列。

    此函数属于 Stopping 阶段的预处理步骤，不使用任何模型参数。
    在 fit_stopping() 开始前调用一次，结果直接传入损失函数。

    参数
    ----
    mu_path_traj    : ndarray (T+1, 8)
    sigma_path_traj : ndarray (T+1, 8)

    返回
    ----
    D_seq : ndarray (T+1,)
    """
    T_plus1 = mu_path_traj.shape[0]
    D_seq   = np.empty(T_plus1)
    for t in range(T_plus1):
        D_seq[t] = decision_certainty(mu_path_traj[t], sigma_path_traj[t])
    return D_seq
```

> **数据流说明：**
>
> ```
> explore_params  ──→  run_trial_forward()  ──→  belief_trajs (list[dict])
>                                                      │
>                              ┌───────────────────────┼──────────────────────┐
>                              ▼                       ▼                      ▼
>                   save_belief_trajs()      compute_D_seq()         末时刻路径表征
>                   （落盘复用）              ──→ D_seq_list          ──→ final_states
>                                                 │                        │
>                              stop_params  ──→  negll_stopping()    choice_params ──→ negll_choice()
> ```
>

---

## 7 损失函数

```python
# loss.py
```

### 7.1 Exploration 负对数似然

```python
def negll_exploration_trial(explore_params: dict,
                             trial: dict,
                             geom: dict) -> float:
    """
    单 trial 的 Exploration 负对数似然。只使用 explore_params。

        LL_explore = Σ_t log P(f_t | f_1,...,f_{t-1})
    """
    result       = run_trial_forward(explore_params, trial["node_rewards"],
                                     trial["fixation_seq"], geom)
    fix_prob_seq = result["fix_prob_seq"]

    ll = 0.0
    for t, fix_node in enumerate(trial["fixation_seq"]):
        node_idx = fix_node - 1
        ll      += np.log(fix_prob_seq[t][node_idx] + 1e-300)
    return -ll


def negll_exploration(explore_params: dict,
                      trials: list[dict],
                      geom: dict) -> float:
    """所有 trial 的 Exploration 负对数似然之和。"""
    return sum(negll_exploration_trial(explore_params, tr, geom) for tr in trials)
```

### 7.2 Stopping 负对数似然

```python
def negll_stopping_trial(stop_params: dict,
                         D_seq: np.ndarray) -> float:
    """
    单 trial 的 Stopping 负对数似然。只使用 stop_params。

    D_seq 由 compute_D_seq() 从信念轨迹预计算得到，不在此处重新计算。
    标签约定：y_0 = ... = y_{T-1} = 0（继续），y_T = 1（停止）。

    参数
    ----
    stop_params : {"theta_stop": float, "beta_s": float}
    D_seq       : ndarray (T+1,)
    """
    T  = len(D_seq) - 1
    pi = sigmoid(stop_params["beta_s"] * (D_seq - stop_params["theta_stop"]))
    y  = np.zeros(T + 1); y[T] = 1.0
    ll = np.sum(y * np.log(pi + 1e-300) + (1 - y) * np.log(1 - pi + 1e-300))
    return float(-ll)


def negll_stopping(stop_params: dict,
                   D_seq_list: list[np.ndarray]) -> float:
    """
    所有 trial 的 Stopping 负对数似然之和。

    参数
    ----
    D_seq_list : 由 compute_D_seq() 预计算并缓存的列表，不依赖 stop_params
    """
    return sum(negll_stopping_trial(stop_params, D_seq) for D_seq in D_seq_list)
```

### 7.3 Choice 负对数似然

```python
def negll_choice_trial(choice_params: dict,
                       mu_path_final: np.ndarray,
                       sigma_path_final: np.ndarray,
                       chosen_path_idx: int) -> float:
    """
    单 trial 的 Choice 负对数似然。只使用 choice_params。

    参数
    ----
    choice_params    : {"beta_choice_v", "beta_choice_u", "beta_t2"}
    mu_path_final    : ndarray (8,)  末时刻路径均值（来自信念轨迹）
    sigma_path_final : ndarray (8,)  末时刻路径标准差
    chosen_path_idx  : int  0~7
    """
    prob = choice_prob(mu_path_final, sigma_path_final,
                       choice_params["beta_choice_v"],
                       choice_params["beta_choice_u"],
                       choice_params["beta_t2"])
    return float(-np.log(prob[chosen_path_idx] + 1e-300))


def negll_choice(choice_params: dict,
                 final_states: list[tuple[np.ndarray, np.ndarray]],
                 chosen_path_indices: list[int]) -> float:
    """
    所有 trial 的 Choice 负对数似然之和。

    参数
    ----
    final_states         : 每个 trial 的 (mu_path_final, sigma_path_final)
    chosen_path_indices  : 每个 trial 对应的选择路径索引（0~7）
    """
    return sum(
        negll_choice_trial(choice_params, mu_p, sig_p, cidx)
        for (mu_p, sig_p), cidx in zip(final_states, chosen_path_indices)
    )
```

---

## 8 拟合流程

```python
# fit.py

from scipy.optimize import minimize
import numpy as np
```

### 8.1 参数 bounds 定义

各参数的合理范围基于以下考虑：节点奖励值 1~6，先验均值应覆盖此范围；观测噪声参数控制信息衰减速率；beta 权重参数控制各因素相对重要性；softmax temperature 过大会退化为 argmax，过小会趋向均匀。

```python
# 每个参数的 (lower_bound, upper_bound)
# None 表示无界

EXPLORE_BOUNDS = {
    #  参数          下界    上界    说明
    "mu_prior":    (-5,    15),   # 覆盖奖励范围 1~6，允许偏移
    "sigma_prior": (0.01,  30),   # 先验不确定性，必须 > 0
    "sigma_min":   (0.001, 10),   # 最小观测噪声，必须 > 0
    "alpha_obs":   (0.001,  5),   # 噪声增长速率，值过大则远处节点信息完全丢失
    "beta_v":      (0,     20),   # value 权重，非负
    "beta_u":      (0,     20),   # uncertainty 权重，非负
    "beta_d":      (0,     20),   # 距离成本权重，非负
    "beta_t1":     (0.05,  20),   # temperature 太小→均匀，太大→argmax
}

STOP_BOUNDS = {
    "theta_stop":  (-8,    15),   # 阈值，无理论约束但实际有意义范围
    "beta_s":      (0.01,  30),   # 陡峭程度，必须 > 0
}

CHOICE_BOUNDS = {
    "beta_choice_v": (0,   20),
    "beta_choice_u": (0,   20),
    "beta_t2":       (0.05, 20),
}
```

### 8.2 通用工具：dict ↔ 优化器向量

```python
def _pack(params: dict, keys: list[str]) -> np.ndarray:
    """将 params dict 按 keys 顺序打包为优化器向量。"""
    return np.array([params[k] for k in keys], dtype=np.float64)

def _unpack(x: np.ndarray, keys: list[str]) -> dict:
    """将优化器向量按 keys 顺序还原为 dict。"""
    return dict(zip(keys, x.tolist()))

def _bounds_list(bounds_dict: dict, keys: list[str]) -> list[tuple]:
    """按 keys 顺序返回 scipy.optimize.minimize 所需的 bounds 列表。"""
    return [bounds_dict[k] for k in keys]
```

### 8.3 Exploration 拟合

```python
EXPLORE_KEYS = list(EXPLORE_BOUNDS.keys())

def fit_exploration(trials: list[dict],
                    geom: dict,
                    init_explore_params: dict,
                    n_restarts: int = 10,
                    seed: int = 0) -> tuple[dict, float]:
    """
    拟合 8 个 Exploration 参数，使用 L-BFGS-B + 显式 bounds。

    **只使用 explore_params，不依赖 stop_params / choice_params。**

    参数
    ----
    trials             : Trial 数据列表
    geom               : 几何常量 dict
    init_explore_params: 初始参数 dict（仅含 exploration 参数）
    n_restarts         : 随机重启次数，建议 ≥ 10

    返回
    ----
    best_params : dict（8 个 exploration 参数）
    best_ll     : float（对数似然，越高越好）
    """
    rng    = np.random.default_rng(seed)
    bounds = _bounds_list(EXPLORE_BOUNDS, EXPLORE_KEYS)

    def objective(x):
        p = _unpack(x, EXPLORE_KEYS)
        return negll_exploration(p, trials, geom)

    x0_base   = _pack(init_explore_params, EXPLORE_KEYS)
    best_val  = np.inf
    best_x    = x0_base.copy()

    for _ in range(n_restarts):
        # 在 bounds 范围内随机扰动初始值
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
        x0 = np.clip(x0_base + rng.normal(0, (hi - lo) * 0.05, size=len(EXPLORE_KEYS)),
                     lo, hi)
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7})
        if res.fun < best_val:
            best_val = res.fun
            best_x   = res.x

    return _unpack(best_x, EXPLORE_KEYS), -best_val


def compute_belief_trajectories(explore_params: dict,
                                trials: list[dict],
                                geom: dict) -> list[dict]:
    """
    使用已拟合的 explore_params，对所有 trial 计算信念轨迹。

    **此步骤是 Stopping 和 Choice 阶段的唯一数据来源。**
    结果可通过 save_belief_trajs() 落盘，供后续阶段直接加载复用。
    """
    return [
        run_trial_forward(explore_params, tr["node_rewards"],
                          tr["fixation_seq"], geom)
        for tr in trials
    ]
```

### 8.4 Stopping 拟合

```python
STOP_KEYS = list(STOP_BOUNDS.keys())

def fit_stopping(belief_trajs: list[dict],
                 init_stop_params: dict,
                 n_restarts: int = 10,
                 seed: int = 0) -> tuple[dict, float]:
    """
    拟合 2 个 Stopping 参数，使用 L-BFGS-B + 显式 bounds。

    **只接受 belief_trajs 和 stop_params，不依赖 explore_params / choice_params。**

    D_seq 在此函数内部从 belief_trajs 预计算，不暴露在接口外。

    参数
    ----
    belief_trajs       : compute_belief_trajectories() 的输出（或从磁盘加载）
    init_stop_params   : 初始参数 dict（仅含 stopping 参数）
    """
    # 预计算所有 trial 的 D_seq（仅依赖路径信念，无参数）
    D_seq_list = [
        compute_D_seq(tr["mu_path_traj"], tr["sigma_path_traj"])
        for tr in belief_trajs
    ]

    rng    = np.random.default_rng(seed)
    bounds = _bounds_list(STOP_BOUNDS, STOP_KEYS)

    def objective(x):
        p = _unpack(x, STOP_KEYS)
        return negll_stopping(p, D_seq_list)

    x0_base  = _pack(init_stop_params, STOP_KEYS)
    best_val = np.inf
    best_x   = x0_base.copy()

    for _ in range(n_restarts):
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
        x0 = np.clip(x0_base + rng.normal(0, (hi - lo) * 0.05, size=len(STOP_KEYS)),
                     lo, hi)
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7})
        if res.fun < best_val:
            best_val = res.fun
            best_x   = res.x

    return _unpack(best_x, STOP_KEYS), -best_val
```

### 8.5 Choice 拟合

```python
CHOICE_KEYS = list(CHOICE_BOUNDS.keys())

def fit_choice(trials: list[dict],
               belief_trajs: list[dict],
               geom: dict,
               init_choice_params: dict,
               n_restarts: int = 10,
               seed: int = 0) -> tuple[dict, float]:
    """
    拟合 3 个 Choice 参数，使用 L-BFGS-B + 显式 bounds。

    **只接受 belief_trajs 和 choice_params，不依赖 explore_params / stop_params。**

    参数
    ----
    trials             : Trial 数据列表（用于读取 chosen_path）
    belief_trajs       : compute_belief_trajectories() 的输出（或从磁盘加载）
    init_choice_params : 初始参数 dict（仅含 choice 参数）
    """
    legal_paths = geom["legal_paths"]

    # 提取末时刻路径层表征和选择路径索引（一次性，与 choice_params 无关）
    final_states = [
        (tr["mu_path_traj"][-1], tr["sigma_path_traj"][-1])
        for tr in belief_trajs
    ]
    chosen_indices = [legal_paths.index(trial["chosen_path"]) for trial in trials]

    rng    = np.random.default_rng(seed)
    bounds = _bounds_list(CHOICE_BOUNDS, CHOICE_KEYS)

    def objective(x):
        p = _unpack(x, CHOICE_KEYS)
        return negll_choice(p, final_states, chosen_indices)

    x0_base  = _pack(init_choice_params, CHOICE_KEYS)
    best_val = np.inf
    best_x   = x0_base.copy()

    for _ in range(n_restarts):
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
        x0 = np.clip(x0_base + rng.normal(0, (hi - lo) * 0.05, size=len(CHOICE_KEYS)),
                     lo, hi)
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7})
        if res.fun < best_val:
            best_val = res.fun
            best_x   = res.x

    return _unpack(best_x, CHOICE_KEYS), -best_val
```

### 8.6 完整 Subject 拟合流程

```python
def fit_subject(trials: list[dict],
                geom: dict,
                init_params: dict,
                n_restarts: int = 10,
                belief_save_path: str = None) -> dict:
    """
    对单个 subject 执行三阶段拟合。各阶段参数完全解耦。

    参数
    ----
    init_params      : 合并的初始参数 dict（含全部 13 个参数，用于提取各阶段初值）
    belief_save_path : 若指定，则将信念轨迹保存到该路径（.npz），方便复用

    返回
    ----
    dict：{
        "explore": {"params": dict, "ll": float},
        "stop":    {"params": dict, "ll": float},
        "choice":  {"params": dict, "ll": float},
    }
    """
    # 从合并 dict 中提取各阶段初值
    init_explore = {k: init_params[k] for k in EXPLORE_KEYS}
    init_stop    = {k: init_params[k] for k in STOP_KEYS}
    init_choice  = {k: init_params[k] for k in CHOICE_KEYS}

    # ── 阶段 1：Exploration ─────────────────────────────────────
    explore_params, ll_explore = fit_exploration(
        trials, geom, init_explore, n_restarts)

    # ── 中间：计算并（可选）保存信念轨迹 ───────────────────────
    belief_trajs = compute_belief_trajectories(explore_params, trials, geom)
    if belief_save_path:
        save_belief_trajs(belief_trajs, belief_save_path)

    # ── 阶段 2：Stopping（只用 belief_trajs 和 stop_params）───
    stop_params, ll_stop = fit_stopping(belief_trajs, init_stop, n_restarts)

    # ── 阶段 3：Choice（只用 belief_trajs 和 choice_params）──
    choice_params, ll_choice = fit_choice(
        trials, belief_trajs, geom, init_choice, n_restarts)

    return {
        "explore": {"params": explore_params, "ll": ll_explore},
        "stop":    {"params": stop_params,    "ll": ll_stop},
        "choice":  {"params": choice_params,  "ll": ll_choice},
    }


def fit_subject_from_saved(trials: list[dict],
                           geom: dict,
                           belief_load_path: str,
                           init_params: dict,
                           n_restarts: int = 10) -> dict:
    """
    从已保存的信念轨迹直接拟合 Stopping 和 Choice，跳过 Exploration 前向计算。
    适用于已完成 exploration 拟合、只需重新调整后两阶段参数的场景。
    """
    belief_trajs = load_belief_trajs(belief_load_path)
    init_stop    = {k: init_params[k] for k in STOP_KEYS}
    init_choice  = {k: init_params[k] for k in CHOICE_KEYS}

    stop_params,   ll_stop   = fit_stopping(belief_trajs, init_stop,   n_restarts)
    choice_params, ll_choice = fit_choice(trials, belief_trajs, geom, init_choice, n_restarts)

    return {
        "stop":   {"params": stop_params,   "ll": ll_stop},
        "choice": {"params": choice_params, "ll": ll_choice},
    }
```

---

## 9 仿真流程

```python
# simulate.py

def simulate_trial(explore_params: dict,
                   stop_params: dict,
                   choice_params: dict,
                   node_rewards: np.ndarray,
                   geom: dict,
                   max_steps: int = 20,
                   rng: np.random.Generator = None) -> dict:
    """
    给定三阶段参数，仿真生成单个 trial 的行为。

    返回
    ----
    dict：{
        "fixation_seq": list[int],
        "chosen_path":  tuple,
        "forced_stop":  bool,
        "D_seq":        list[float],
        "choice_probs": ndarray(8,),
        "reward":       float,
    }
    """
    if rng is None:
        rng = np.random.default_rng()

    dist_matrix  = geom["dist_matrix"]
    path_indices = geom["path_indices"]
    legal_paths  = geom["legal_paths"]
    ep, sp, cp   = explore_params, stop_params, choice_params

    # 初始化（只用 explore_params）
    mu, sigma    = init_belief(node_rewards, dist_matrix, ep)
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)

    fixation_seq = []
    D_seq        = []
    current_fix  = 0
    forced_stop  = False

    # D_0：初始化后立即评估是否停止（只用 stop_params）
    D0 = decision_certainty(mu_path, sigma_path)
    D_seq.append(D0)

    if rng.random() >= stop_probability(D0, sp["theta_stop"], sp["beta_s"]):
        for _ in range(max_steps):
            # 采样注视（只用 explore_params）
            prob     = fixation_prob(mu, sigma, current_fix, dist_matrix,
                                     ep["beta_v"], ep["beta_u"],
                                     ep["beta_d"], ep["beta_t1"])
            fix_node = int(rng.choice(14, p=prob)) + 1
            fixation_seq.append(fix_node)

            # 更新（只用 explore_params）
            mu, sigma   = bayesian_update(mu, sigma, fix_node, node_rewards,
                                          dist_matrix, ep["sigma_min"], ep["alpha_obs"])
            mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
            current_fix = fix_node

            D = decision_certainty(mu_path, sigma_path)
            D_seq.append(D)

            # 判断停止（只用 stop_params）
            if rng.random() < stop_probability(D, sp["theta_stop"], sp["beta_s"]):
                break
        else:
            forced_stop = True

    # 最终选择（只用 choice_params）
    prob_choice = choice_prob(mu_path, sigma_path,
                              cp["beta_choice_v"], cp["beta_choice_u"], cp["beta_t2"])
    path_idx    = int(rng.choice(8, p=prob_choice))
    chosen_path = legal_paths[path_idx]
    reward      = float(sum(node_rewards[n - 1] for n in chosen_path))

    return {
        "fixation_seq": fixation_seq,
        "chosen_path":  chosen_path,
        "forced_stop":  forced_stop,
        "D_seq":        D_seq,
        "choice_probs": prob_choice,
        "reward":       reward,
    }


def simulate_batch(explore_params: dict,
                   stop_params: dict,
                   choice_params: dict,
                   node_rewards: np.ndarray,
                   geom: dict,
                   n_repeats: int = 200,
                   max_steps: int = 20,
                   seed: int = 0) -> list[dict]:
    """对同一奖励配置重复仿真 n_repeats 次。"""
    rng = np.random.default_rng(seed)
    return [simulate_trial(explore_params, stop_params, choice_params,
                           node_rewards, geom, max_steps, rng)
            for _ in range(n_repeats)]
```

---

## 10 数值稳定性

```python
# utils.py

import numpy as np

def softmax(x: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax（减去最大值防止上溢）。"""
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

def sigmoid(x: float) -> float:
    """数值稳定的 sigmoid。"""
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    else:
        e = np.exp(x)
        return e / (1.0 + e)
```

| 风险点 | 处理方式 |
|--------|---------|
| softmax 上溢 | `x -= x.max()` |
| 贝叶斯更新除以零 | `np.clip(sigma_sq_new, 1e-16, None)` |
| `obs_noise_sq` 溢出 | `alpha_obs * d²` 过大时 exp 溢出，参数约束 `alpha_obs > 0` 合理范围内即可；可在 obs_noise_sq 中对 `d²` clip 上限 |
| D_t 分母为零 | 分母加 `1e-8` |
| log(0) | 使用 `log(p + 1e-300)` |

---

## 11 使用示例

### 单 trial 仿真

```python
import numpy as np
from geometry import build_geometry
from simulate import simulate_trial

geom = build_geometry(l=1.0)

explore_params = {
    "mu_prior": 3.5, "sigma_prior": 2.0, "sigma_min": 0.5, "alpha_obs": 0.3,
    "beta_v": 1.2, "beta_u": 0.8, "beta_d": 0.5, "beta_t1": 2.0,
}
stop_params   = {"theta_stop": 1.5, "beta_s": 3.0}
choice_params = {"beta_choice_v": 1.0, "beta_choice_u": 0.5, "beta_t2": 2.5}

node_rewards = np.array([3,1,5,2,6,4,1,3,2,5,4,1,6,2], dtype=float)

result = simulate_trial(explore_params, stop_params, choice_params,
                        node_rewards, geom, max_steps=20,
                        rng=np.random.default_rng(42))
print(result["fixation_seq"], result["chosen_path"], result["reward"])
```

### 三阶段参数拟合

```python
from fit import fit_subject, fit_subject_from_saved

trials = [
    {"trial_id": i, "node_rewards": rewards[i],
     "fixation_seq": fixations[i], "chosen_path": choices[i]}
    for i in range(n_trials)
]

# 全部初始参数合并传入，fit_subject 内部按阶段拆分
init_params = {**explore_params, **stop_params, **choice_params}

result = fit_subject(
    trials, geom, init_params,
    n_restarts=10,
    belief_save_path="subject01_beliefs.npz"  # 落盘备用
)
print("Exploration LL:", result["explore"]["ll"])
print("Stopping    LL:", result["stop"]["ll"])
print("Choice      LL:", result["choice"]["ll"])
```

### 复用保存的信念轨迹重新拟合 Stopping / Choice

```python
# 无需重跑 exploration 前向，直接加载已保存的轨迹
result2 = fit_subject_from_saved(
    trials, geom,
    belief_load_path="subject01_beliefs.npz",
    init_params={**stop_params, **choice_params},
    n_restarts=10,
)
```

### 批量仿真与诊断

```python
from simulate import simulate_batch
from collections import Counter

results = simulate_batch(explore_params, stop_params, choice_params,
                         node_rewards, geom, n_repeats=200)
choices   = Counter(r["chosen_path"] for r in results)
avg_steps = np.mean([len(r["fixation_seq"]) for r in results])
forced    = np.mean([r["forced_stop"] for r in results])

for path, cnt in sorted(choices.items(), key=lambda x: -x[1]):
    print(f"{path}: {cnt/200:.1%}")
print(f"平均探索步数: {avg_steps:.2f}  强制停止比例: {forced:.1%}")
```

---

## 12 参数总表

参数分三组，各拟合函数严格只使用本组参数。

| 参数 | dict 键名 | 阶段 | 约束 | Bounds |
|------|----------|------|------|--------|
| μ_prior | `mu_prior` | Exploration | — | `(-5, 15)` |
| σ_prior | `sigma_prior` | Exploration | > 0 | `(0.01, 30)` |
| σ_min | `sigma_min` | Exploration | > 0 | `(0.001, 10)` |
| α | `alpha_obs` | Exploration | > 0 | `(0.001, 5)` |
| β_v | `beta_v` | Exploration | ≥ 0 | `(0, 20)` |
| β_u | `beta_u` | Exploration | ≥ 0 | `(0, 20)` |
| β_d | `beta_d` | Exploration | ≥ 0 | `(0, 20)` |
| β_t1 | `beta_t1` | Exploration | > 0 | `(0.05, 20)` |
| θ_stop | `theta_stop` | Stopping | — | `(-8, 15)` |
| β_s | `beta_s` | Stopping | > 0 | `(0.01, 30)` |
| β_1 | `beta_choice_v` | Choice | ≥ 0 | `(0, 20)` |
| β_2 | `beta_choice_u` | Choice | ≥ 0 | `(0, 20)` |
| β_t2 | `beta_t2` | Choice | > 0 | `(0.05, 20)` |

---

## 附：与 OOP 版本的对应关系

| OOP 类 / 方法 | 面向过程等价 |
|--------------|------------|
| `TaskGeometry` 类 | `build_geometry()` → dict |
| `ModelParameters` dataclass | 三个 stage dict + `EXPLORE/STOP/CHOICE_BOUNDS` |
| `BeliefState` 对象 | `(mu, sigma)` ndarray 对，路径层按需调用 `compute_path_stats()` |
| `ObservationModel.initialize()` | `init_belief(node_rewards, dist_matrix, explore_params)` |
| `ObservationModel.update()` | `bayesian_update(...)` |
| `ObservationModel.obs_noise_sq()` | `obs_noise_sq(...)` |
| `ExplorationPolicy.fixation_prob()` | `fixation_prob(...)` |
| `ExplorationPolicy.loglik_fixation()` | 在 `negll_exploration_trial()` 内联 |
| `StoppingRule.decision_certainty()` | `decision_certainty(...)` |
| `StoppingRule.stop_probability()` | `stop_probability(D_t, theta_stop, beta_s)` |
| `ChoiceModule` | `choice_prob(...)` |
| `Simulator.run_trial()` | `simulate_trial(explore_params, stop_params, choice_params, ...)` |
| `Fitter.fit_subject()` | `fit_subject(trials, geom, init_params, belief_save_path=...)` |
| *(无对应)* | `compute_D_seq()` — stopping 阶段预处理，从 belief traj 计算 D_seq |
| *(无对应)* | `save_belief_trajs()` / `load_belief_trajs()` — 信念轨迹落盘与加载 |
| *(无对应)* | `fit_subject_from_saved()` — 复用已保存轨迹，跳过 exploration 前向 |

---

*文档版本 v1.1　　最后更新：2026-03*