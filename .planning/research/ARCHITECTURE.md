# 最优 Agent 架构设计

## 1. 设计核心原则

最优 agent 与猴子模型**共享贝叶斯更新核心**（`core.py` 的 `obs_noise_sq` + `bayesian_update` + `compute_path_stats`，`forward.py` 的 `init_belief` + `get_update_params`），但**替换三阶段策略层**：

| 阶段 | 猴子模型 | 最优 Agent |
|------|----------|-----------|
| 探索 | 14-way softmax（β_v·μ + β_u·σ − β_d·d + bias） | VOI：选择期望信息增益最大的注视节点 |
| 停止 | sigmoid(D_t; θ_stop, β_s) 随机停止 | 最优停止：继续探索的期望 VOI < 探索成本时停止 |
| 选择 | 8-way softmax（β_v^c·μ_p + β_u^c·σ_p） | argmax：确定性选择 μ 最大的路径 |

设计约束：
- **不修改猴子模型的任何代码**：最优 agent 作为并列模块添加
- **遵循过程式纯函数风格**：无类，无隐式状态，所有数据显式传递
- **共享底层、分叉策略层**：贝叶斯更新和几何信息由现有模块提供，策略计算在新模块中实现

---

## 2. 组件划分与依赖图

### 2.1 新增文件

```
model/
├── optimal.py      # 最优 agent 核心：VOI 计算、最优停止、确定性选择、仿真循环
├── voi.py          # 信息论量：期望信息增益 (EIG) 计算
```

### 2.2 依赖关系

```
                    ┌──────────────┐
                    │ constants.py │  ← 不变，无新依赖
                    └──────┬───────┘
                           │
                    ┌──────┴───────┐
                    │ geometry.py  │  ← 不变
                    └──────┬───────┘
                           │
                    ┌──────┴───────┐
                    │  utils.py    │  ← 不变
                    └──────┬───────┘
                           │
                    ┌──────┴───────┐
                    │   core.py    │  ← 不变，被两个模型共同依赖
                    └──┬──────┬───┘
                       │      │
            ┌──────────┘      └──────────┐
            │                            │
     ┌──────┴──────┐              ┌──────┴──────┐
     │ forward.py  │              │   voi.py     │ ← 新增
     └──────┬──────┘              └──────┬──────┘
            │                            │
     ┌──────┴──────┐              ┌──────┴──────┐
     │ batch.py    │              │ optimal.py  │ ← 新增
     └──────┬──────┘              └──────┬──────┘
            │                            │
     ┌──────┴──────┐              ┌──────┴──────┐
     │  fit.py     │              │   (无对应)   │  最优 agent 无需拟合
     └──────┬──────┘              └──────┬──────┘
            │                            │
     ┌──────┴──────┐              ┌──────┴──────┐
     │ simulate.py │              │ optimal.py  │  自身含仿真循环
     └─────────────┘              └─────────────┘
```

关键点：
- `voi.py` 仅依赖 `core.py` + `constants.py` + `utils.py`，不依赖 `forward.py` 或 `simulate.py`
- `optimal.py` 依赖 `voi.py` + `core.py` + `forward.py` + `utils.py` + `constants.py`
- **没有反向依赖**：猴子模型完全不感知最优 agent 的存在

### 2.3 组件职责边界

| 组件 | 职责 | 不做的事 |
|------|------|---------|
| `voi.py` | 计算单个节点的 VOI 值（期望信息增益） | 不做决策、不做仿真循环 |
| `optimal.py` | 最优 agent 仿真：VOI 探索 + 最优停止 + argmax 选择 | 不做拟合、不计算 NLL |
| `core.py` | 贝叶斯更新 + 路径统计 + 猴子策略计算 | 不变 |
| `forward.py` | teacher-forcing 前向回放（猴子模型专属） | 不变 |

---

## 3. 数据流详述

### 3.1 猴子模型数据流（现有，不变）

```
node_rewards ──→ init_belief() ──→ (mu₀, σ₀)
                                       │
                           ┌───────────▼───────────┐
                           │   探索循环              │
                           │                        │
                           │  fixation_prob()       │ ──→ softmax 14 节点概率
                           │       │                │      │ rng.choice 采样
                           │       ▼                │      ▼
                           │  bayesian_update()     │ ──→ (mu, σ) 更新
                           │       │                │
                           │  decision_certainty()  │ ──→ D_t
                           │       │                │
                           │  stop_probability()    │ ──→ P(stop) → 随机停止
                           └───────┬───────────────┘
                                   │
                           choice_prob() ──→ softmax 8 路径概率
                                   │
                           rng.choice ──→ chosen_path
```

### 3.2 最优 Agent 数据流（新增）

```
node_rewards ──→ init_belief() ──→ (mu₀, σ₀)
                                       │
                           ┌───────────▼───────────┐
                           │   探索循环              │
                           │                        │
                           │  voi.all_node_voi()   │ ──→ 14 节点 VOI 值
                           │       │                │      │ argmax 确定性选择
                           │       ▼                │      ▼
                           │  bayesian_update()     │ ──→ (mu, σ) 更新
                           │       │                │
                           │  compute_path_stats()  │ ──→ (mu_path, σ_path)
                           │       │                │
                           │  optimal_stop_check() │ ──→ 布尔：继续 or 停止
                           └───────┬───────────────┘
                                   │
                           argmax(mu_path) ──→ chosen_path（确定性）
```

### 3.3 共享与分歧点

共享层（两种模型使用完全相同的函数）：
- `init_belief()` — 信念初始化（先验 + 中央注视更新）
- `bayesian_update()` — 高斯贝叶斯更新
- `compute_path_stats()` — 节点→路径信念聚合
- `obs_noise_sq()` — 距离衰减观测噪声
- `get_update_params()` — 根据 model_spec 返回阶段参数
- `build_geometry()` — 几何信息构建
- `decision_certainty()` — D_t 计算（被最优停止条件使用）

策略层（两种模型的分歧点）：

| 功能 | 猴子模型函数 | 最优 Agent 函数 |
|------|-------------|----------------|
| 选择下一注视 | `fixation_prob()` + `rng.choice` | `voi.all_node_voi()` + `argmax` |
| 判断停止 | `stop_probability()` + `rng.random` | `optimal_stop_check()` 确定性 |
| 选择路径 | `choice_prob()` + `rng.choice` | `argmax(mu_path)` 确定性 |

猴子模型独有的函数（最优 agent 不使用）：
- `fixation_scores_from_regressors()` / `fixation_prob_from_features()`
- `build_exploration_bias_vector()`
- `build_exploration_continuous_regressors()` + `normalize_exploration_continuous()`
- `stop_probability()`
- `choice_prob()` / `choice_logits_from_regressors()`

---

## 4. 模块接口设计

### 4.1 voi.py — 值息量计算

```python
def single_node_voi(
    mu: np.ndarray,
    sigma: np.ndarray,
    candidate_node: int,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> float:
    """计算在当前信念下，注视 candidate_node 的期望信息增益 (EIG)。

    EIG = E_q(r|mu,sigma)[ KL(belief_after_obs || belief_before) ]

    其中:
    - q(r|mu,sigma) 是观测前对 candidate_node 奖励的预测分布
    - belief_after_obs 对每个可能的 r 做一次贝叶斯更新后的新信念
    - 积分通过高斯-厄米特求积近似

    参数:
        mu: ndarray(14,) — 当前节点信念均值
        sigma: ndarray(14,) — 当前节点信念标准差
        candidate_node: int — 候选注视节点 (1..14, 外部编号)
        dist_matrix: ndarray(15,15) — 距离矩阵
        sigma_min: float — 观测噪声下限
        alpha_obs: float — 观测噪声距离衰减率

    返回:
        float — 期望信息增益（nats）
    """

def all_node_voi(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    n_quad: int = 20,
) -> np.ndarray:
    """计算所有 14 个节点的 VOI 值。

    参数:
        mu, sigma, dist_matrix, sigma_min, alpha_obs: 同 single_node_voi
        n_quad: int — 高斯-厄米特求积点数（精度 vs 速度权衡）

    返回:
        ndarray(14,) — 每个节点的 EIG 值
    """
```

### 4.2 optimal.py — 最优 Agent 仿真

```python
def optimal_stop_check(
    mu: np.ndarray,
    sigma: np.ndarray,
    mu_path: np.ndarray,
    sigma_path: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    cost_per_fixation: float,
    n_quad: int = 20,
) -> bool:
    """判断最优 agent 是否应该停止探索。

    决策规则:
        如果 max_voi(当前信念) < cost_per_fixation，则停止。
        否则继续探索。

    直觉: 继续探索的价值（最大 VOI）低于探索成本时，停止是信息论最优的。
    cost_per_fixation 是一个标量参数，代表每步注视的机会成本。

    参数:
        mu, sigma: ndarray(14,) — 当前节点信念
        mu_path, sigma_path: ndarray(8,) — 当前路径信念
        dist_matrix: ndarray(15,15) — 距离矩阵
        sigma_min, alpha_obs: 观测噪声参数
        cost_per_fixation: float — 每步注视成本（可调参数）
        n_quad: int — 求积点数

    返回:
        bool — True 表示应该停止探索
    """

def optimal_choose_path(
    mu_path: np.ndarray,
    legal_paths: list[tuple[int, int, int]],
) -> tuple[int, tuple[int, int, int]]:
    """确定性路径选择：选择价值最高的路径。

    argmax_p mu_path[p]

    参数:
        mu_path: ndarray(8,) — 8 条路径的价值估计
        legal_paths: list[tuple] — 8 条合法路径

    返回:
        (path_index, chosen_path) — 选择的路径索引和路径元组
    """

def simulate_optimal_trial(
    node_rewards: np.ndarray,
    geom: dict,
    sigma_min: float,
    alpha_obs: float,
    model_spec: dict | None = None,
    cost_per_fixation: float = 0.0,
    max_steps: int = 20,
) -> dict:
    """最优 agent 单次仿真：VOI 探索 + 最优停止 + argmax 选择。

    参数:
        node_rewards: ndarray(14,) — 节点奖励
        geom: dict — 几何信息
        sigma_min, alpha_obs: 观测噪声参数（从猴子模型拟合结果中取）
        model_spec: dict | None — 用于确定 init/explore 阶段的参数分离
        cost_per_fixation: float — 每步注视成本
        max_steps: int — 最大探索步数（安全边界）

    返回:
        dict 含:
            fixation_seq: list[int] — 注视序列
            chosen_path: tuple[int,int,int] — 选择的路径
            forced_stop: bool — 是否被 max_steps 强制截断
            D_seq: list[float] — 决策确定性序列
            mu_traj: list[ndarray] — 节点信念均值轨迹
            sigma_traj: list[ndarray] — 节点信念标准差轨迹
            mu_path_traj: list[ndarray] — 路径均值轨迹
            sigma_path_traj: list[ndarray] — 路径标准差轨迹
            voi_seq: list[ndarray] — 每步 14 节点的 VOI 值
            reward: float — 选择路径的总奖励
    """

def simulate_optimal_batch(
    node_rewards: np.ndarray,
    geom: dict,
    sigma_min: float,
    alpha_obs: float,
    model_spec: dict | None = None,
    cost_per_fixation: float = 0.0,
    max_steps: int = 20,
    n_repeats: int = 200,
) -> list[dict]:
    """批量最优 agent 仿真。

    注意：最优 agent 是确定性的（给定相同 sigma_min/alpha_obs/cost），
    同一 reward 配置下所有 n_repeats 结果完全相同。
    但为保持与猴子模型接口的对称性，仍返回列表。
    不同 cost_per_fixation 值产生不同结果。
    """
```

---

## 5. 参数传递与 model_spec 的关系

### 5.1 最优 Agent 的参数来源

最优 agent 使用**猴子模型拟合出的观测噪声参数**（σ_min, α_obs），但不使用猴子模型的策略参数。参数映射：

| 猴子模型参数 | 最优 Agent 是否使用 | 说明 |
|-------------|-------------------|------|
| σ_min / σ_min_init / σ_min_explore | ✅ 使用 | 贝叶斯更新核心需要，通过 `get_update_params()` 获取 |
| α_obs / α_obs_init / α_obs_explore | ✅ 使用 | 贝叶斯更新核心需要，通过 `get_update_params()` 获取 |
| σ_prior | ✅ 使用 | 先验不确定性，`init_belief()` 需要 |
| μ_prior | ✅ 使用 | 先验均值，`init_belief()` 需要 |
| β_v, β_u, β_d | ❌ 不使用 | 猴子探索策略参数，被 VOI 替代 |
| β_side, β_switch, β_class1-3 | ❌ 不使用 | 猴子偏置参数 |
| θ_stop, β_s | ❌ 不使用 | 猴子停止策略参数，被最优停止替代 |
| β_choice_v, β_choice_u | ❌ 不使用 | 猴子选择策略参数，被 argmax 替代 |
| cost_per_fixation | ✅ 新增 | 最优 agent 专属参数，控制停止阈值 |

### 5.2 model_spec 对最优 Agent 的影响

`model_spec` 中只有 `update_mode` 和 `sigma_prior_mode` 两个维度对最优 agent 有意义：

| 维度 | 影响 | 说明 |
|------|------|------|
| `update_mode` | ✅ 控制贝叶斯更新参数分离方式 | `get_update_params()` 需要 |
| `normalization` | ❌ 不影响 | 最优 agent 不做 softmax 归一化 |
| `enabled_biases` | ❌ 不影响 | 最优 agent 无偏置 |
| `sigma_prior_mode` | ✅ 控制先验参数 | `init_belief()` 需要 |

建议：在 `optimal.py` 中接受 `model_spec` 参数但只使用相关维度，与猴子模型保持接口一致。

---

## 6. VOI 计算的数学细节与实现策略

### 6.1 期望信息增益 (EIG) 定义

注视节点 j 的 EIG：

```
EIG(j) = E_q(r_j) [ Σ_i KL( N(μ_i^new(r_j), σ_i^new(r_j)²) || N(μ_i, σ_i²) ) ]
```

其中：
- 对 14 个节点 i 求和（一次注视同时更新所有节点的信念）
- r_j 是节点 j 的观测奖励，分布为 N(μ_j, σ_j² + σ_obs,j²)
- μ_i^new(r_j), σ_i^new(r_j) 是观测到 r_j 后贝叶斯更新得到的信念

### 6.2 计算策略

由于贝叶斯更新后的 σ_i^new 不依赖 r_j（precision 形式下新方差完全由先验方差和观测噪声决定），KL 散度可简化：

```
KL(N(μ_new, σ_new²) || N(μ_old, σ_old²))
= log(σ_old / σ_new) + (σ_new² + (μ_new - μ_old)²) / (2σ_old²) - 0.5
```

其中 σ_new 是确定性的（与 r_j 无关），μ_new 对 r_j 是线性的。因此 EIG 对 r_j 的期望只涉及 (μ_new - μ_old)² 的期望，这是解析可计算的。

### 6.3 高斯-厄米特求积

对 r_j 的期望积分通过高斯-厄米特求积近似：

```
E[f(r_j)] ≈ Σ_k w_k * f(μ_j + σ_total * x_k)
```

其中：
- x_k, w_k 是 n_quad 阶厄米特节点和权重
- σ_total = sqrt(σ_j² + σ_obs,j²) 是观测前的预测标准差

取 n_quad = 20 应足以达到机器精度。

### 6.4 计算复杂度

单步 VOI 计算：
- 14 个候选节点 × n_quad 个求积点 × 14 个待更新节点
- 每次贝叶斯更新是 O(14) 的向量操作
- 单步总复杂度：O(14 × n_quad × 14) = O(196 × n_quad)
- 典型 n_quad=20 时约 3920 次向量运算，可接受

---

## 7. 仿真验证管道连接

### 7.1 对比验证流程

```
┌────────────────────────────────────────────────────────────────────┐
│                    输入：node_rewards（真实或仿真奖励）              │
└────────────┬─────────────────────────────────────────┬──────────────┘
             │                                         │
    ┌────────▼────────┐                       ┌────────▼────────┐
    │  猴子模型仿真    │                       │  最优 Agent 仿真 │
    │ simulate_trial() │                       │ simulate_optimal│
    │                  │                       │ _trial()        │
    └────────┬────────┘                       └────────┬────────┘
             │                                         │
             │  共同输出格式：                            │  共同输出格式：
             │  {fixation_seq, chosen_path,             │  {fixation_seq, chosen_path,
             │   forced_stop, D_seq, reward}            │   forced_stop, D_seq, reward,
             │                                         │   voi_seq, mu/sigma_traj}
             │                                         │
    ┌────────▼─────────────────────────────────────────▼──────────────┐
    │                     对比分析模块                                 │
    │                                                                  │
    │  维度 1：探索效率                                                │
    │    - 平均探索长度 (猴子 vs 最优)                                  │
    │    - 探索长度分布（CDF 对比）                                     │
    │                                                                  │
    │  维度 2：路径选择准确率                                           │
    │    - 选择真正最优路径的频率                                       │
    │    - 选择奖励排名分布                                            │
    │                                                                  │
    │  维度 3：不确定性消减轨迹                                       │
    │    - D_t 随注视步数变化的轨迹对比                                  │
    │    - 全局 sigma 衰减曲线                                         │
    │                                                                  │
    │  维度 4：注视策略差异                                             │
    │    - 注视概率热图（14 节点 × 步骤）                               │
    │    - 左右切换频率对比                                            │
    └──────────────────────────────────────────────────────────────────┘
```

### 7.2 仿真的参数来源

最优 agent 的参数来自猴子模型的拟合结果：

```python
# 典型使用流程
monkey_params = fit_subject(trials, geom, init_params, model_spec)

# 从拟合结果中提取贝叶斯更新参数
sigma_min = monkey_params["explore"]["sigma_min"]      # 或 sigma_min_explore
alpha_obs = monkey_params["explore"]["alpha_obs"]        # 或 alpha_obs_explore
sigma_prior = monkey_params["explore"].get("sigma_prior", ...)

# 最优 agent 使用这些参数做仿真
optimal_result = simulate_optimal_trial(
    node_rewards=trial["node_rewards"],
    geom=geom,
    sigma_min=sigma_min,
    alpha_obs=alpha_obs,
    model_spec=model_spec,
    cost_per_fixation=0.0,   # 可扫描不同成本值
)
```

### 7.3 cost_per_fixation 扫描

`cost_per_fixation` 是最优 agent 唯一的自由参数，控制探索-利用平衡。可通过扫描该参数理解：

| cost 值 | 预期行为 | 意义 |
|---------|---------|------|
| 0.0 | 探索到信息量耗尽才停止 | 信息论上界（最多探索） |
| 小正数 | 略早停止 | 低机会成本 |
| 大正数 | 极少探索即停止 | 高机会成本 |
| →∞ | 不探索，直接选先验最优 | 0 探索下界 |

通过在多个 cost 值下仿真，可以找到与猴子行为（探索长度分布）最匹配的 cost 值，从而量化猴子与最优的差距。

---

## 8. 构建顺序

### Phase 3A：VOI 核心（无依赖新增模块）

1. **`model/voi.py`** — EIG 计算
   - 依赖：`core.py`（`bayesian_update`, `obs_noise_sq`, `compute_path_stats`）、`utils.py`（`validate_fixation_node`）、`constants.py`
   - 步骤：
     a. 实现 `single_node_voi()`：高斯-厄米特求积 + KL 散度期望
     b. 实现 `all_node_voi()`：循环 14 节点
   - 测试：对已知信念状态验证 VOI 值的正确性

### Phase 3B：最优 Agent 仿真

2. **`model/optimal.py`** — 最优 agent 仿真循环
   - 依赖：`voi.py`, `core.py`, `forward.py`, `utils.py`, `constants.py`
   - 步骤：
     a. 实现 `optimal_stop_check()`：调用 `voi.all_node_voi()` + 阈值比较
     b. 实现 `optimal_choose_path()`：简单 argmax
     c. 实现 `simulate_optimal_trial()`：完整仿真循环
     d. 实现 `simulate_optimal_batch()`：批量接口
   - 测试：对比猴子仿真验证输出格式一致性

### Phase 3C：导出与脚本

3. **`model/__init__.py`** — 添加最优 agent 公共符号导出
   - 添加 `voi.py` 和 `optimal.py` 的公共函数

4. **`scripts/3.*` 分析脚本** — 对比分析
   - 依赖：`model.simulate`, `model.optimal`
   - 步骤：探索效率、路径选择、不确定性轨迹、注视策略四维对比

### 构建顺序依赖图

```
Phase 3A: voi.py
    ↓
Phase 3B: optimal.py
    ↓
Phase 3C: __init__.py 导出 + 分析脚本
```

每个 phase 内部可自测，不依赖后续 phase。

---

## 9. 与现有代码的交互边界

### 9.1 不修改的文件（只读依赖）

| 文件 | 最优 Agent 使用的符号 |
|------|---------------------|
| `constants.py` | `NODE_COUNT`, `PATH_COUNT`, `DIST_MATRIX_DIM`, `EPS`, `EXP_CLIP` |
| `geometry.py` | `build_geometry()`, `LEGAL_PATHS` |
| `utils.py` | `as_float64_vector`, `validate_fixation_node`, `normalize_model_spec`, `node_to_internal`, `node_to_external` |
| `core.py` | `obs_noise_sq`, `bayesian_update`, `compute_path_stats`, `decision_certainty` |
| `forward.py` | `init_belief`, `get_update_params` |

### 9.2 需要修改的文件（仅新增导出）

| 文件 | 修改内容 |
|------|---------|
| `model/__init__.py` | 添加 `voi.py` 和 `optimal.py` 的公共符号到 `__all__` |

### 9.3 新增测试文件

| 文件 | 测试内容 |
|------|---------|
| `tests/test_voi.py` | VOI 计算正确性、边界条件 |
| `tests/test_optimal.py` | 最优 agent 仿真循环、停止条件、路径选择 |

---

## 10. 数值稳定性考量

VOI 计算涉及 KL 散度和高斯求积，需要注意：

| 风险 | 保护措施 |
|------|---------|
| σ 过小导致 KL 散度爆炸 | 在 KL 计算中裁剪 σ_new/σ_old 的比值范围 |
| 指数溢出 | 使用现有 `EXP_CLIP` 常量 |
| 概率 0 导致 log(0) | 使用 `safe_log` |
| 高斯求积数值误差 | 使用预计算的标准化节点/权重 |
| 多步仿真 σ 持续衰减 | σ 下界裁剪（继承 `core.py` 的 1e-16 保护） |

---

## 11. 扩展性考虑

当前设计为后续扩展留出空间：

1. **不同 VOI 变体**：可在 `voi.py` 中添加 path-level VOI（信息增益在路径层面的投影），作为 `single_node_voi` 的补充
2. **不同停止规则**：可在 `optimal.py` 中添加基于 path-level 不确定性比的停止条件
3. **成本结构**：`cost_per_fixation` 可从标量扩展为距离依赖的成本函数
4. **部分最优 agent**：可组合不同策略（如 VOI 探索 + 猴子停止），用于拆解各阶段的最优性贡献

这些扩展通过在现有函数签名中添加新的可选参数实现，不影响已有接口。

---

*最后更新: 2026-05-06*
