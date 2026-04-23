# 面向过程设计文档

## 基于 Value 与 Uncertainty 的猴子探索—选择模型

**版本：** v1.4　　**语言：** Python 3.10+　　**风格：** 面向过程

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

与面向对象版本相比，本设计继续坚持以下原则：

| 方面 | 面向过程版本 |
|------|------------|
| 参数 | 统一使用 `dict`，键名与文档中的数学符号对应 |
| 几何 | `build_geometry()` 返回 `dict`，作为 session 级常量 |
| 信念状态 | 用 `(mu, sigma)` 两个 `ndarray` 表示，路径层按需派生 |
| 各策略 | 独立函数，显式传入所需 arrays 和 params |
| 主循环 | `run_trial_forward()` / `simulate_trial()` 纯函数式实现 |
| 拟合 | `fit_exploration()`、`fit_stopping()`、`fit_choice()` 三阶段函数 |

**核心原则：** 所有计算都尽量写成 `(输入数组, params dict) -> 输出数组` 的纯函数，无隐藏状态，便于调试、测试和并行拟合。

**当前版本相对原始过程式版本的关键变化：**

1. `mu_prior` 在 exploration 中固定为 `3.5`，不再进入优化器。
2. `l` 固定为 `1.0`，几何尺度不再作为实际拟合自由度。
3. 删除 `beta_t1`，exploration softmax 直接作用在节点打分上。
4. 模型通过 `model_spec` 控制 3 个可选维度：
   - `update_mode`：`single` / `init_sigma` / `separate`
   - `normalization`：`raw` / `global_scaling` / `stepwise_zscore`
   - `enabled_biases`：`side` / `switch` / `class` 的显式启用集合
5. `update_mode` 的具体参数约定：
   - `single`：`sigma_obs`, `alpha_obs`
   - `init_sigma`：`sigma_obs_init`, `sigma_obs_explore`, `alpha_obs`
   - `separate`：`sigma_obs_init`, `alpha_obs_init`, `sigma_obs_explore`, `alpha_obs_explore`
6. exploration policy 中显式加入左右、切换和空间位置偏好，但是否启用由 `enabled_biases` 决定。
7. 归一化只作用于连续 regressor：
   - exploration：`mu`, `sigma`, `distance`
   - choice：`mu_path`, `sigma_path`
   离散 bias 项不做归一化。
8. 连续 regressor 的计算顺序统一为：先并行计算原始值，再进入不同归一化函数，最后加上 bias 项并通过 softmax 输出概率。
9. 拟合主流程仍按 exploration -> belief trajectories -> stopping / choice 分阶段组织；命令行脚本新增 `model_spec` 相关参数以选择不同模型。

---

## 2 文件结构

```text
model/
├── geometry.py     # build_geometry()：几何常量、合法路径、位置偏好编码
├── core.py         # 核心数值函数：观测噪声、贝叶斯更新、打分、概率
├── forward.py      # run_trial_forward()：单 trial exploration 前向计算
├── batch.py        # exploration / stopping / choice 的批量 objective
├── loss.py         # 逐 trial 参考版负对数似然
├── fit.py          # fit_exploration / fit_stopping / fit_choice
├── simulate.py     # simulate_trial / simulate_batch
└── utils.py        # softmax、sigmoid、输入校验等数值工具
```

---

## 3 数据结构约定

### 3.1 参数 dict（按阶段拆分）

参数分为三个独立 dict，每个拟合函数只接受本阶段的 dict，不传入其他阶段参数。

```python
# ── Exploration：固定参数 ─────────────────────────────────────
EXPLORE_FIXED_PARAMS = {
    "mu_prior": 3.5,
}

# ── 模型配置（控制模型家族）────────────────────────────────────
model_spec = {
    "update_mode": "separate",          # single / init_sigma / separate
    "normalization": "stepwise_zscore", # raw / global_scaling / stepwise_zscore
    "enabled_biases": ("side", "switch", "class"),
}

# ── Exploration：待拟合参数会根据 model_spec 动态生成 ─────────────
# 例如：
# update_mode='single' 时：
explore_params_single = {
    "sigma_prior": 10.0,
    "sigma_obs":   0.2,
    "alpha_obs":   0.15,
    "beta_v":      0.33,
    "beta_u":      3.0,
    "beta_d":      0.0,
}

# update_mode='init_sigma' 时：
explore_params_init_sigma = {
    "sigma_prior":       10.0,
    "sigma_obs_init":    0.2,
    "sigma_obs_explore": 0.2,
    "alpha_obs":         0.15,
    "beta_v":            0.33,
    "beta_u":            3.0,
    "beta_d":            0.0,
}

# update_mode='separate' 时：
explore_params_separate = {
    "sigma_prior":       10.0,
    "sigma_obs_init":    0.2,
    "alpha_obs_init":    0.15,
    "sigma_obs_explore": 0.2,
    "alpha_obs_explore": 0.15,
    "beta_v":            0.33,
    "beta_u":            3.0,
    "beta_d":            0.0,
}

# 若 enabled_biases 中启用相应项，则继续追加：
# beta_side / beta_switch / beta_class1 / beta_class2 / beta_class3

# ── Stopping（2 个参数）───────────────────────────────────────
stop_params = {
    "theta_stop": 1.5,
    "beta_s":     3.0,
}

# ── Choice（2 个参数）────────────────────────────────────────
choice_params = {
    "beta_choice_v": 1.0,
    "beta_choice_u": -0.5,
}
```

补充说明：

- `mu_prior` 固定，不再由 `EXPLORE_KEYS` 管理。
- `EXPLORE_KEYS` 不再是固定常量，而是由 `get_explore_keys(model_spec)` 动态生成。
- `beta_t1` 已删除，不再作为 exploration temperature。
- `beta_u` 当前允许为负值。
- `beta_switch` 为当前位置左右侧切换偏好；当前位置为中央白点 `O` 时该项为 0。
- `class` bias 一旦启用，会整体引入 `beta_class1/2/3`，第 4 类仍为隐式基线。
- `beta_v`、`beta_u`、`beta_d` 和 choice 的 `beta_choice_v/u` 作用在由 `normalization` 选定的连续 regressor 上：可以是原始值、global scaling 后的值，或 step-wise z-score 后的值。

### 3.2 几何常量 dict（由 `build_geometry()` 生成）

```python
geom = {
    "l":                    float,          # 固定为 1.0
    "node_coords":          ndarray(14, 2), # 节点 1..14 的坐标
    "all_coords":           ndarray(15, 2), # 索引 0=O, 1..14=节点
    "dist_matrix":          ndarray(15,15), # 欧式距离矩阵
    "legal_paths":          list[tuple],    # 8 条合法路径
    "path_indices":         ndarray(8, 3),  # 0-based 版本路径索引
    "side_left_mask":       ndarray(14,),   # 左侧节点为 1，右侧为 0
    "position_class_index": ndarray(14,),   # 四类空间位置类别，取值 0..3
}
```

### 3.3 Trial 数据 dict

```python
trial = {
    "trial_id":      int,          # 由预处理 DataFrame 的 trial_uid 转换而来
    "node_rewards":  ndarray(14,),  # 节点 1..14 的真实奖励
    "fixation_seq":  list[int],     # 自由探索序列，只包含 1..14
    "chosen_path":   tuple,         # 最终选择路径，如 (2, 6, 14)
}
```

### 3.4 信念状态

```python
mu:    ndarray(14,)   # 节点层 value
sigma: ndarray(14,)   # 节点层 uncertainty（标准差）

mu_path:    ndarray(8,)
sigma_path: ndarray(8,)
```

---

## 4 几何常量初始化

```python
# geometry.py

LEGAL_PATHS = [
    (1, 3, 7),  (1, 3, 8),
    (1, 4, 9),  (1, 4, 10),
    (2, 5, 11), (2, 5, 12),
    (2, 6, 13), (2, 6, 14),
]

LEFT_NODE_IDS = (1, 3, 4, 7, 8, 9, 10)
RIGHT_NODE_IDS = (2, 5, 6, 11, 12, 13, 14)
POSITION_CLASS_IDS = (
    (1, 2),
    (3, 4, 5, 6),
    (7, 10, 11, 14),
    (8, 9, 12, 13),
)

def build_geometry(l: float = 1.0) -> dict:
    """
    构建任务几何常量。当前主模型固定要求 l=1.0。
    返回 node_coords / all_coords / dist_matrix / legal_paths / path_indices，
    以及 exploration 偏好项需要的 side_left_mask / position_class_index。
    """
```

当前版本仍使用 **欧式距离** 作为：

- 中央视点初始化更新的距离基础
- trial 内探索更新的距离基础
- exploration 打分中的跳转成本基础

不再使用 tree-distance 版本，也不使用 sigmoid local update 版本作为主模型。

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

        sigma_obs,j^2 = sigma_min^2 * exp(alpha_obs * d(f, j)^2)
    """
```

这里的形式对初始化阶段和探索阶段都适用；二者的区别只在于调用时使用不同参数。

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
    对全部 14 个节点执行一次同步贝叶斯更新。

        sigma_new^2 = 1 / (1/sigma_old^2 + 1/sigma_obs^2)
        mu_new      = sigma_new^2 * (mu_old/sigma_old^2 + r/sigma_obs^2)
    """
```

实现约定：

- 直接使用真实 `node_rewards` 做更新，不显式采样单次 noisy observation。
- 每次 fixation 都对 14 个节点同步更新，只是更新强度随距离衰减。
- `sigma` 在对外接口中表示标准差，内部更新时显式转换为方差。

### 5.3 路径统计量派生

```python
def compute_path_stats(mu: np.ndarray,
                       sigma: np.ndarray,
                       path_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    mu_path    = mu_i + mu_j + mu_k
    sigma_path = sqrt(sigma_i^2 + sigma_j^2 + sigma_k^2)
    """
```

### 5.4 探索打分与注视概率

```python
def fixation_scores(mu: np.ndarray,
                    sigma: np.ndarray,
                    current_fixation: int,
                    dist_matrix: np.ndarray,
                    side_left_mask: np.ndarray,
                    position_class_index: np.ndarray,
                    beta_v: float,
                    beta_u: float,
                    beta_d: float,
                    beta_side: float,
                    beta_switch: float,
                    beta_class1: float,
                    beta_class2: float,
                    beta_class3: float) -> np.ndarray:
    """
    S_i = beta_v * z(mu_i)
        + beta_u * z(sigma_i)
        - beta_d * z(d(current, i))
        + beta_side * Left_i
        + beta_switch * SwitchSide_i
        + beta_class1 * I[c_i = 1]
        + beta_class2 * I[c_i = 2]
        + beta_class3 * I[c_i = 3]
    """
```

其中：

- `Left_i`：左侧节点为 1，右侧节点为 0
- `SwitchSide_i`：当前位置不是 `O` 且候选节点与当前位置左右侧不同时为 1，否则为 0
- `c_i`：节点所属空间位置类别
- 第 4 类空间位置偏好作为隐式基线，因此只显式拟合 `class1/2/3`
- `z(.)`：在当前 14 个候选节点构成的决策集合内做 z-score；若标准差接近 0，则返回全 0

```python
def fixation_prob(...):
    """
    P(i_{t+1}=i) = softmax(S_i)
    """
```

将当前实现完整展开后，有：

\[
P(i_{t+1}=i)=
\frac{
\exp\!\Big(
\beta_v^{explore} z_t(\mu_i) +
\beta_u^{explore} z_t(\sigma_i) -
\beta_d z_t(d_i) +
\beta_{left} \text{Left}_i +
\beta_{switch} \text{SwitchSide}_i +
\beta_{class1} I[c_i=1] +
\beta_{class2} I[c_i=2] +
\beta_{class3} I[c_i=3]
\Big)
}{
\sum_j
\exp\!\Big(
\beta_v^{explore} z_t(\mu_j) +
\beta_u^{explore} z_t(\sigma_j) -
\beta_d z_t(d_j) +
\beta_{left} \text{Left}_j +
\beta_{switch} \text{SwitchSide}_j +
\beta_{class1} I[c_j=1] +
\beta_{class2} I[c_j=2] +
\beta_{class3} I[c_j=3]
\Big)
}
\]

当前 exploration 中：

- 归一化范围是全部 14 个任务节点
- 允许重复访问
- `beta_t1` 已删除
- value、uncertainty、距离均先在 14 个候选节点内标准化，参数解释为相对权重
- `beta_switch` 控制左右侧切换偏好

### 5.5 决策确定度

```python
def decision_certainty(mu_path: np.ndarray,
                       sigma_path: np.ndarray) -> float:
    """
    D_t = (mu_lead - mu_runner) / sqrt(sigma_lead^2 + sigma_runner^2 + eps)
    """
```

### 5.6 停止概率

```python
def stop_probability(D_t: float,
                     theta_stop: float,
                     beta_s: float) -> float:
    """
    P(y_t=1) = sigmoid(beta_s * (D_t - theta_stop))
    """
```

### 5.7 选择概率

```python
def choice_prob(mu_path: np.ndarray,
                sigma_path: np.ndarray,
                beta_choice_v: float,
                beta_choice_u: float) -> np.ndarray:
    """
    S_p = beta_choice_v * z(mu_path) + beta_choice_u * z(sigma_path)
    P(choose p) = softmax(S_p)
    """
```

其中 z-score 在 8 条合法路径构成的选择集合内计算；因此 choice 参数解释为路径间相对 value / uncertainty 的权重。

---

## 6 Trial 前向计算

```python
# forward.py
```

### 6.1 初始化

```python
def _get_update_params(explore_params: dict, stage: str) -> tuple[float, float]:
    """
    stage="init"    -> sigma_min_init,    alpha_obs_init
    stage="explore" -> sigma_min_explore, alpha_obs_explore
    """

def init_belief(node_rewards: np.ndarray,
                dist_matrix: np.ndarray,
                explore_params: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    1. 以固定先验均值 mu_prior=3.5 和 sigma_prior 初始化 14 个节点
    2. 以中央白点 O（fixation_node=0）做一次贝叶斯更新
    """
```

### 6.2 单 Trial 前向（仅 Exploration）

```python
def run_trial_forward(explore_params: dict,
                      node_rewards: np.ndarray,
                      fixation_seq: list[int],
                      geom: dict) -> dict:
    """
    给定真实 exploration fixation 序列，重放一个 trial。
    """
```

当前流程：

1. 从 `geom` 取出：
   - `dist_matrix`
   - `path_indices`
   - `side_left_mask`
   - `position_class_index`
2. 用 `init_belief()` 完成 `t=0` 初始化
3. 对真实 `fixation_seq` 逐步重放
4. 每一步先用当前 belief 计算真实下一眼的预测分布 `fix_prob_seq`
5. 再用真实 fixation 执行一次探索阶段更新
6. 同步保存节点层与路径层轨迹

与旧版本相比，关键变化是：

- 初始化更新与探索更新使用两套参数
- `fixation_prob()` 需要显式传入左右偏好、左右侧切换偏好和空间位置偏好掩码

---

## 7 损失函数

### 7.1 Exploration

exploration 的负对数似然仍采用 teacher forcing：

\[
\log \mathcal{L}_{\text{explore}}=
\sum_{t=1}^{T}
\log P(f_t \mid f_1,\dots,f_{t-1})
\]

当前实现上有两层：

- `model/loss.py`：逐 trial 参考实现
- `model/batch.py`：批量高效实现

### 7.2 Stopping

\[
\log \mathcal{L}_{\text{stop}}=
\sum_{t=0}^{T}
\left[
y_t \log \pi_t + (1-y_t)\log(1-\pi_t)
\right]
\]

其中：

- `D_seq` 由 `compute_D_seq()` 从 exploration belief trajectory 派生
- stopping 本身不重新生成 belief

### 7.3 Choice

\[
\log \mathcal{L}_{\text{choice}}=
\log P(c \mid \mu_p^{(T)}, \sigma_p^{(T)})
\]

---

## 8 拟合流程

### 8.1 参数 bounds 定义

当前 exploration bounds 为：

```python
EXPLORE_BOUNDS = {
    "sigma_prior":       (0.2,   60.0),
    "sigma_min_init":    (0.005,  2.0),
    "alpha_obs_init":    (0.005,  2.0),
    "sigma_min_explore": (0.005,  2.0),
    "alpha_obs_explore": (0.00001, 10.0),
    "beta_v":            (0.0,   20.0),
    "beta_u":            (-100.0, 100.0),
    "beta_d":            (0.0,    3.0),
    "beta_side":         (-3.0,   3.0),
    "beta_switch":       (-3.0,   3.0),
    "beta_class1":       (-6.0,   6.0),
    "beta_class2":       (-6.0,   6.0),
    "beta_class3":       (-6.0,   6.0),
}
```

Choice bounds 当前为 `beta_choice_v in (0.0, 20.0)`、`beta_choice_u in (-100.0, 100.0)`。

### 8.2 通用工具：dict ↔ 优化器向量

`fit.py` 中继续使用：

- `_pack()`
- `_unpack()`
- `_bounds_list()`
- `_jittered_start()`

### 8.3 Exploration 拟合

```python
EXPLORE_KEYS = list(EXPLORE_BOUNDS.keys())

def fit_exploration(...):
    """
    使用指定优化器拟合 13 个 exploration 参数。
    返回时再与 EXPLORE_FIXED_PARAMS 合并。
    """
```

当前 objective 优先走 `negll_exploration_batch()`，支持：

- `backend="numba"`
- `backend="numpy"`
- `n_jobs` 块级并行

优化器由 `optimizer` 指定，当前支持 `lbfgsb`、`de`、`de_lbfgsb`、`cmaes`。其中只有 `lbfgsb` 使用 `n_restarts`；全局优化器会忽略多重重启。

`prepare_exploration_data()` 会额外预处理：

- `side_left_mask`
- `beta_switch` 所需的左右侧掩码仍复用 `side_left_mask`
- `class1_mask`
- `class2_mask`
- `class3_mask`

### 8.4 Stopping 拟合

stopping 仍然只吃 exploration 输出的 belief trajectories，不接触 exploration 参数。

### 8.5 Choice 拟合

choice 仍然只吃每个 trial 最末时刻的路径层 belief。

### 8.6 完整 Subject 拟合流程

库函数 `fit_subject()` 的完整流程保持不变：

1. `fit_exploration()`
2. `compute_belief_trajectories()`
3. `fit_stopping()`
4. `fit_choice()`

命令行脚本 `scripts/2.fit_subject_stages.py` 的 `main()` 当前默认执行 exploration 和 choice；stopping 阶段代码保留，但调用处被注释，需要单独启用或直接调用 `fit_stopping_stage()`。

---

## 9 仿真流程

```python
# simulate.py
```

当前 `simulate_trial()` 与前向拟合版保持一致：

1. 用 `init_belief()` 完成中央注视初始化
2. 用当前位置、value、uncertainty、距离、左右侧切换和位置偏好共同生成下一眼分布
3. 用探索阶段参数做 belief 更新
4. 每步后根据 stopping rule 判断是否停止
5. 最终根据路径层 belief 做 choice

其中 exploration 采样同样调用：

```python
fixation_prob(
    mu, sigma, current_fixation, dist_matrix,
    side_left_mask, position_class_index,
    beta_v, beta_u, beta_d,
    beta_side, beta_switch, beta_class1, beta_class2, beta_class3,
)
```

---

## 10 数值稳定性

继续使用以下保护：

| 风险点 | 处理方式 |
|--------|---------|
| softmax 上溢 | `x -= x.max()` |
| 贝叶斯更新除以零 | 方差下界 `1e-16` |
| `exp(alpha * d^2)` 上溢 | 用 `EXP_CLIP` 截断指数输入 |
| stopping / choice 概率过近 0 或 1 | 用 `_PROB_EPS` / `LOG_EPS` 做裁剪 |
| `D_t` 分母为零 | 分母加 `1e-8` |

---

## 11 使用示例

### 单 trial 仿真

```python
geom = build_geometry(l=1.0)

explore_params = {
    "mu_prior": 3.5,
    "sigma_prior": 10.0,
    "sigma_min_init": 0.2,
    "alpha_obs_init": 0.15,
    "sigma_min_explore": 0.2,
    "alpha_obs_explore": 0.15,
    "beta_v": 0.33,
    "beta_u": 3.0,
    "beta_d": 0.0,
    "beta_side": 0.0,
    "beta_switch": 0.0,
    "beta_class1": 0.0,
    "beta_class2": 0.0,
    "beta_class3": 0.0,
}
```

### 分阶段参数拟合

脚本入口是：

```python
python scripts/2.fit_subject_stages.py \
    --joblib-path data/eyeMovement_Yaya_20sessions_clean.joblib \
    --output-dir outputs/subject_fit \
    --trial-filter all \
    --n-restarts 3 \
    --seed 0 \
    --l 1.0 \
    --optimizer de_lbfgsb \
    --backend numba
```

注意：

- 当前脚本 `main()` 默认执行 exploration 和 choice；stopping 阶段入口仍在脚本中，可单独调用
- `l` 固定要求为 `1.0`

### 复用保存的信念轨迹

`exploration_belief.joblib` 仍可作为 stopping / choice 阶段的直接输入，不需要重跑 exploration forward。

---

## 12 参数总表

| 参数 | dict 键名 | 阶段 | 约束 | Bounds |
|------|----------|------|------|--------|
| `mu_prior` | `mu_prior` | Exploration | fixed | `3.5` |
| `sigma_prior` | `sigma_prior` | Exploration | > 0 | `(0.2, 60.0)` |
| `sigma_min_init` | `sigma_min_init` | Exploration | > 0 | `(0.005, 2.0)` |
| `alpha_obs_init` | `alpha_obs_init` | Exploration | > 0 | `(0.005, 2.0)` |
| `sigma_min_explore` | `sigma_min_explore` | Exploration | > 0 | `(0.005, 2.0)` |
| `alpha_obs_explore` | `alpha_obs_explore` | Exploration | > 0 | `(0.00001, 10.0)` |
| `\(\beta_v^{explore}\)` | `beta_v` | Exploration | >= 0 | `(0.0, 20.0)` |
| `\(\beta_u^{explore}\)` | `beta_u` | Exploration | signed | `(-100.0, 100.0)` |
| `beta_d` | `beta_d` | Exploration | >= 0 | `(0.0, 3.0)` |
| `\(\beta_{left}\)` | `beta_side` | Exploration | signed | `(-3.0, 3.0)` |
| `\(\beta_{switch}\)` | `beta_switch` | Exploration | signed | `(-3.0, 3.0)` |
| `\(\beta_{class1}\)` | `beta_class1` | Exploration | signed | `(-6.0, 6.0)` |
| `\(\beta_{class2}\)` | `beta_class2` | Exploration | signed | `(-6.0, 6.0)` |
| `\(\beta_{class3}\)` | `beta_class3` | Exploration | signed | `(-6.0, 6.0)` |
| `theta_stop` | `theta_stop` | Stopping | — | `(-8.0, 15.0)` |
| `beta_s` | `beta_s` | Stopping | > 0 | `(0.01, 30.0)` |
| `\(\beta_v^{choice}\)` | `beta_choice_v` | Choice | >= 0 | `(0.0, 20.0)` |
| `\(\beta_u^{choice}\)` | `beta_choice_u` | Choice | signed | `(-100.0, 100.0)` |

---

## 附：与 OOP 版本的对应关系

| OOP 类 / 方法 | 面向过程等价 |
|--------------|------------|
| `TaskGeometry` 类 | `build_geometry()` -> dict |
| `ModelParameters` dataclass | 三个 stage dict + `EXPLORE_FIXED_PARAMS` + bounds |
| `BeliefState` 对象 | `(mu, sigma)` ndarray 对，路径层按需调用 `compute_path_stats()` |
| `ObservationModel.initialize()` | `init_belief(node_rewards, dist_matrix, explore_params)` |
| `ObservationModel.update()` | `bayesian_update(...)` |
| `ObservationModel.obs_noise_sq()` | `obs_noise_sq(...)` |
| `ExplorationPolicy.fixation_prob()` | `fixation_prob(...)` |
| `StoppingRule.decision_certainty()` | `decision_certainty(...)` |
| `StoppingRule.stop_probability()` | `stop_probability(D_t, theta_stop, beta_s)` |
| `ChoiceModule` | `choice_prob(...)` |
| `Simulator.run_trial()` | `simulate_trial(explore_params, stop_params, choice_params, ...)` |
| `Fitter.fit_subject()` | `fit_subject(...)` |

---

*文档版本 v1.3　　最后更新：2026-04*


---

## 13 model_spec 与归一化实现补充

### 13.1 model_spec

当前版本通过一个显式 `model_spec` 控制模型家族：

```python
model_spec = {
    "update_mode": "single" | "init_sigma" | "separate",
    "normalization": "raw" | "global_scaling" | "stepwise_zscore",
    "enabled_biases": tuple[str, ...],
}
```

### 13.2 exploration 的 global scaling

exploration 由于不同 trial 的自由探索长度不同，因此批量实现采用：

1. 先将原始连续 regressor 组织为 `trial × time × candidate(14) × regressor`；
2. 用 `active_mask` 去掉无效时间步；
3. 把有效部分展平成 `(14k) × p_cont`；
4. 在列上计算统一均值和标准差；
5. 将缩放后的值还原回原有 `trial × time × candidate` 结构；
6. 再加入未缩放的 bias 项并做 softmax。

### 13.3 choice 的 global scaling

choice 阶段的连续 regressor 组织为 `trial × path(8) × regressor`，然后：

1. 展平成 `(8n_trials) × p_cont`；
2. 在列上做统一缩放；
3. 还原回每个 trial 的 8 条路径；
4. 通过 softmax 输出最终选择概率。

### 13.4 加速实现

为保留当前训练速度，批量 objective 仍保留：

- NumPy 后端；
- Numba 后端；
- 按 trial 维度的块级并行。

其中 `global_scaling` 由于统计量必须在整批有效样本上统一计算，因此不再按 chunk 独立缩放；而 `raw` 与 `stepwise_zscore` 仍可使用块级并行。
