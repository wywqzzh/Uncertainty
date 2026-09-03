# 面向过程设计文档（重构后实现版）

## 基于 Value 与 Uncertainty 的猴子探索与选择描述性模型

**语言:** Python 3.10+  
**风格:** 面向过程、纯函数优先、显式数据流  
**当前状态:** 描述性拟合模型已按 task / observation / belief / descriptive 边界拆分；模型数学逻辑保持不变。

---

## 1. 设计目标

当前代码库的主要目标是拟合已经观测到的猴子行为数据，并回答：

- 当前猴子如何根据节点 value、uncertainty、距离和空间偏置选择下一眼看哪里；
- 每次 fixation 如何更新猴子对 14 个节点 reward 的 belief；
- 探索结束后，猴子如何基于 8 条合法路径的路径层 belief 做最终选择。

本模型是 **descriptive model**，即描述并拟合真实行为。

---

## 2. 重构后的模块边界

```text
src/uncertainty/model/
├── primitives.py          # belief update、observation noise、path stats
├── optimization.py        # 通用优化器封装
└── descriptive/
    ├── generative.py      # fixation/choice probability 与前向回放
    ├── fitting.py         # exploration NLL 与拟合
    ├── simulation.py      # 给定参数的行为模拟辅助
    └── params.py          # 参数键、bounds、model_spec、suffix
```

### 2.1 边界含义

| 模块 | 责任 | 不负责 |
|---|---|---|
| `uncertainty.task` | 暴露任务固定契约：节点数、路径数、合法路径、几何构造、编号转换与校验 | 不定义新任务规则，不重排 `LEGAL_PATHS` |
| `model/primitives.py` | 共享 observation noise、贝叶斯更新、路径 belief 聚合 | 不计算行为概率，不拟合参数 |
| `model/descriptive/generative.py` | 描述模型的 fixation / stop / choice 概率与 trial 前向回放 | 不做优化搜索 |
| `model/descriptive/fitting.py` | 描述模型 NLL 与三阶段拟合 | 不处理 CLI I/O |
| `model/descriptive/simulation.py` | 给定描述模型参数进行行为仿真 | 不重新定义 NLL |
| `model/optimization.py` | L-BFGS-B / DE / DE+L-BFGS-B / CMA-ES 调度 | 不包含模型公式 |
| `scripts/**.py` | 命令行入口、数据读写、结果落盘、作图 | 不承载核心数值逻辑 |

### 2.2 导入约定

当前不保留重构前的兼容入口。代码应直接依赖新的职责模块：

```python
from uncertainty.model.primitives import bayesian_update
from uncertainty.model.descriptive.generative import fixation_prob, choice_prob
```

---

## 3. 核心数据结构

### 3.1 Geometry

`build_geometry(l=1.0)` 返回 session 级不可变几何常量：

```python
geom = {
    "l": float,
    "node_coords": ndarray(14, 2),
    "all_coords": ndarray(15, 2),       # 0=中心点 O, 1..14=任务节点
    "dist_matrix": ndarray(15, 15),
    "legal_paths": list[tuple],         # 8 条合法路径，顺序固定
    "path_indices": ndarray(8, 3),      # 0-based 节点索引
    "side_left_mask": ndarray(14,),
    "position_class_index": ndarray(14,),
    "signed_tree_distance": ndarray(15, 14),
}
```

关键约定：

- 外部 trial 节点编号始终是 `1..14`；
- 内部数组索引始终是 `0..13`；
- 中心点 `O` 只在几何距离矩阵和初始化 fixation 中作为索引 `0` 出现；
- `LEGAL_PATHS` 顺序会影响 choice 目标索引、NLL、输出结果，不能随意修改。

### 3.2 Trial

```python
trial = {
    "trial_id": int,
    "node_rewards": ndarray(14,),
    "fixation_seq": list[int],      # 真实探索注视序列，只包含 1..14
    "chosen_path": tuple[int, int, int],
}
```

### 3.3 Belief

节点层 belief：

```python
mu: ndarray(14,)       # 节点 reward 均值估计
sigma: ndarray(14,)    # 节点 reward 标准差估计
```

路径层 belief：

```python
mu_path: ndarray(8,)       # 8 条合法路径的总 value
sigma_path: ndarray(8,)    # 8 条合法路径的总 uncertainty
```

### 3.4 Model Spec

`model_spec` 只记录当前仍然可变的 exploration 模型设置：

```python
model_spec = {
    "enabled_biases": tuple[str, ...],  # distance / side / switch / class / tree
    "forgetting": bool,
    "exploration_policy": "direct" | "lookahead_focal",
    "lookahead_objective": "expected_reward" | "sigma_confidence",
    "fixed_beta_u": float | None,
    "fixed_gamma_obs": float | None,   # 非 None 时 gamma_obs 不进入优化向量
    "sigma_max_cap": float,
}
```

以下数据处理流程已经固定，不再作为 `model_spec` 分支：

```text
single observation noise
center observation initialization
predict first fixation
raw feature scale
expected observation
fixed sigma_prior = 5
```

`normalize_model_spec()` 会规范化可变字段，并拒绝旧字段。

---

## 4. Observation 模型

文件：`src/uncertainty/model/primitives.py`

### 4.1 观测噪声

```python
def additive_power_obs_noise_sq(
    fixation_node: int,
    dist_matrix: np.ndarray,
    log_sigma_min: float,
    sigma_max_frac: float,
    gamma: float,
    sigma_max_cap: float = 30.0,
) -> np.ndarray:
    ...
```

对当前 fixation 位置 `f`，对每个任务节点 `j` 计算：

```text
log_sigma_max = log_sigma_min + sigma_max_frac * (log(30) - log_sigma_min)
sigma_obs,j = exp(log_sigma_min) + (exp(log_sigma_max) - exp(log_sigma_min)) * (d(f, j) / dmax)^gamma
```

含义：

- 距离当前 fixation 越近，观测噪声越小；
- 距离越远，观测噪声越大；
- d=0 时 sigma_obs = sigma_min；
- d=dmax 时 sigma_obs = sigma_max；
- gamma 控制两个端点之间的曲线形状；
- 每次 fixation 会给 14 个节点都提供信息，只是强度随距离衰减；
- 返回的是方差，供贝叶斯更新直接使用。

数值保护：

- `log_sigma_min` 必须有限且对应 sigma_min ∈ `[0.005, 10]`；
- `sigma_max_frac` 必须在 `[0, 1]`；
- `gamma` 必须在 `[0.01, 5]`；默认优化边界为 `[1,2]`，`expanded_main` 为 `[0.01,5]`；
- `sigma_max_cap > 0`，描述模型默认为 30；边界敏感性实验可在 model spec 中显式提高；
- `dist_matrix.shape == (15, 15)`
- `exp` 输入裁剪到 `EXP_CLIP`
- 最终方差下界为 `1e-16`

### 4.2 Update 参数

```python
def get_update_params(explore_params, stage, model_spec=None) -> tuple[float, float, float]:
    ...
```

`stage` 取值：

- `"init"`：中心点 O 的初始化更新；
- `"explore"`：自由探索 fixation 的更新。

当前固定使用 single 观测噪声：中心初始化和探索阶段共用
`log_sigma_min_obs`, `sigma_max_frac_obs`, `gamma_obs`。

若 `fixed_gamma_obs` 非 `None`，完整拟合结果保存 `gamma_obs`，但优化向量、
bounds 和 BIC 参数数均不包含它。

---

## 5. Belief 更新

文件：`src/uncertainty/model/primitives.py`

### 5.1 节点层贝叶斯更新

```python
def bayesian_update_from_noise_sq(
    mu,
    sigma,
    observation,
    noise_sq,
    observation_samples=1,
) -> tuple[np.ndarray, np.ndarray]:
    ...
```

更新公式：

```text
sigma_eff^2 = sigma_obs^2 / M
sigma_new^2 = 1 / (1 / sigma_old^2 + 1 / sigma_eff^2)
mu_new      = sigma_new^2 * (mu_old / sigma_old^2 + observation / sigma_eff^2)
```

实现约定：

- 输入 `sigma` 是标准差，内部转成方差；
- `expected` 使用 `observation=r` 且 `M=1`；
- `sampled_mean` 使用 M 次独立 noisy observation 的均值，并令有效观测方差为 `sigma_obs^2/M`；
- 一次 fixation 同步更新全部 14 个节点；
- 输出始终为 `float64`。

### 5.2 路径层 belief 聚合

```python
def compute_path_stats(mu, sigma, path_indices) -> tuple[np.ndarray, np.ndarray]:
    ...
```

每条合法路径包含 3 个节点：

```text
mu_path[p]    = sum(mu[node] for node in path[p])
sigma_path[p] = sqrt(sum(sigma[node]^2 for node in path[p]))
```

这里默认节点后验独立，因此路径方差为节点方差之和。

### 5.3 最终 belief 提取

```python
def extract_final_beliefs(trials, belief_trajs) -> list[dict]:
    ...
```

该函数只从每个 trial 的轨迹中取最后一行，供脚本结果保存和后续诊断使用。  
它不重新计算 belief，也不改变轨迹。

每条 belief 轨迹必须保存对应的 `trial_id`。stopping 和 choice 阶段加载
exploration belief 后，按 `trial_id` 一对一对齐，并同时验证数据来源、
`trial_filter`、`model_spec` 和 trial 内容指纹；任一项不一致都会终止拟合。

---

## 6. Descriptive 策略

文件：`src/uncertainty/model/descriptive.py`

### 6.1 Exploration 连续特征

```python
def build_exploration_continuous_regressors(
    mu,
    sigma,
    current_fixation,
    dist_matrix,
) -> np.ndarray:
    ...
```

返回 shape 为 `(14, 3)`：

```text
[mu_i, sigma_i, distance(current_fixation, i)]
```

列顺序固定为：

1. value: 当前节点 belief 均值；
2. uncertainty: 当前节点 belief 标准差；
3. distance: 从当前位置到候选节点的欧式距离。

### 6.2 Exploration 离散偏置

```python
def build_exploration_bias_vector(
    current_fixation,
    side_left_mask,
    position_class_index,
    beta_side,
    beta_switch,
    beta_class1,
    beta_class2,
    beta_class3,
    model_spec=None,
) -> np.ndarray:
    ...
```

可启用的 bias：

| bias | 含义 |
|---|---|
| `side` | 左侧节点相对右侧节点的固定偏置 |
| `switch` | 候选节点与当前位置左右侧不同的切换偏置 |
| `class` | 空间位置类别偏置，三个显式参数加一个隐式 baseline |
| `tree` | 后代为正、其他树关系为负的 signed tree distance 偏置 |

`current_fixation == 0` 时表示中心点 O，没有左右侧，因此 switch bias 为 0。
tree bias 在该状态下也为 0。side、switch、class 和 tree 在每个 14 候选
choice set 内采用零均值编码；distance 在进入 logit 前同样中心化。中心化只
改变共同 logit 常数，因此默认模型的概率、NLL 与 belief 轨迹保持不变。

### 6.3 特征尺度

当前 exploration 和 choice 都固定使用 raw 尺度，不再支持
`stepwise_zscore` 分支。distance、side、switch、class、tree 这些 policy
feature 在 14 个候选节点内做 choice-set centered 编码；这只移除共同常数，
不改变 softmax 的相对概率。

### 6.4 Exploration logits 与概率

```python
def fixation_scores_from_regressors(continuous, bias, beta_v, beta_u, beta_d)
```

公式：

```text
S_i = beta_v * feature_mu_i
    + beta_u * feature_sigma_i
    - beta_d * feature_distance_i
    + bias_i
```

```python
def fixation_prob_from_features(...) -> np.ndarray:
    return softmax(S)
```

高层入口：

```python
def fixation_scores(mu, sigma, current_fixation, dist_matrix, ...)
def fixation_prob(mu, sigma, current_fixation, dist_matrix, ...)
```

高层入口会依次完成 raw 特征构造、归一化、bias 构造、打分和 softmax。

### 6.5 Stopping

```python
def decision_certainty(mu_path, sigma_path) -> float:
    ...
```

先找当前 belief 下均值最高和次高的两条路径：

```text
D_t = (mu_best - mu_second) / sqrt(sigma_best^2 + sigma_second^2 + 1e-8)
```

```python
def stop_probability(D_t, theta_stop, beta_s) -> float:
    return sigmoid(beta_s * (D_t - theta_stop))
```

当前主 grid 脚本主要拟合 exploration 和 choice；stopping 函数仍保留给分阶段拟合、仿真和测试使用。

### 6.6 Choice

```python
def build_choice_continuous_regressors(mu_path, sigma_path) -> np.ndarray:
    ...
```

返回 shape 为 `(8, 2)`：

```text
[mu_path_p, sigma_path_p]
```

```python
def choice_logits_from_regressors(continuous, beta_choice_v, beta_choice_u)
```

公式：

```text
S_p = beta_choice_v * feature_path_mu_p
    + beta_choice_u * feature_path_sigma_p
```

```python
def choice_prob(mu_path, sigma_path, beta_choice_v, beta_choice_u, model_spec=None, ...)
```

输出是 8 条合法路径上的 softmax 概率。  
`beta_choice_v` 约束为非负，`beta_choice_u` 允许正负。

---

## 7. Trial 前向回放

文件：`src/uncertainty/model/descriptive/generative.py`

### 7.1 初始化 belief

```python
def init_belief(node_rewards, dist_matrix, explore_params, model_spec=None):
    ...
```

流程：

1. 设置统一先验：
   - `mu_i = mu_prior`
   - `sigma_i = sigma_prior`
2. 以中心点 O，即 `fixation_node=0`，执行一次初始化贝叶斯更新；
3. 返回探索开始前的初始 belief。

### 7.2 单 trial raw 前向

```python
def run_trial_forward_raw(explore_params, node_rewards, fixation_seq, geom, model_spec=None) -> dict:
    ...
```

这是 teacher-forcing 回放：每一步都使用真实 fixation 序列触发 belief 更新。

每个 trial 的数据流：

```text
node_rewards + init params
    -> init_belief
    -> for each true fixation:
           record raw regressors before update
           bayesian_update using true fixation
           compute_path_stats
    -> belief trajectory + raw feature trajectory
```

返回内容：

```python
{
    "mu_traj": ndarray(T+1, 14),
    "sigma_traj": ndarray(T+1, 14),
    "mu_path_traj": ndarray(T+1, 8),
    "sigma_path_traj": ndarray(T+1, 8),
    "raw_reg_traj": ndarray(T, 14, 3),
    "current_fix_before": ndarray(T,),
    "fixation_seq": list[int],
    "model_spec": dict,
}
```

### 7.3 注视概率序列

```python
def finalize_trial_fix_prob_seq(raw_forward, explore_params, geom, model_spec=None):
    ...
```

该函数把 raw 特征变成每一步的 fixation probability：

```text
raw regressors
    -> bias vector
    -> fixation_scores_from_regressors
    -> softmax
```

### 7.4 批量前向

```python
def run_trials_forward(explore_params, trials, geom, model_spec=None):
    ...
```

每个 trial 依次完成信念回放和概率计算：

```text
run_trial_forward_raw
    -> finalize_trial_fix_prob_seq
```

---

## 8. Fitting 与 grid 脚本

### 8.1 `fit.py`

主要函数：

```python
def fit_exploration(...)
def compute_belief_trajectories(...)
def fit_stopping(...)
def fit_choice(...)
def fit_subject(...)
def fit_subject_from_saved(...)
```

拟合阶段：

1. `fit_exploration`：拟合 observation 参数、exploration value/uncertainty/distance 系数和可选 bias；
2. `compute_belief_trajectories`：用拟合后的 exploration 参数重放全部 trial；
3. `fit_stopping`：基于 `D_t` 序列拟合停止模型；
4. `fit_choice`：基于最终路径 belief 拟合选择模型。

### 8.2 `scripts/descriptive/` 当前结构

```text
scripts/descriptive/
  core/             # 底层单次拟合、多 seed 调度和通用分析函数
  predict_single/   # 当前保留的 predict-first single 模型族实验
```

当前主线优先使用：

- `core/fit_one.py`
- `core/fit_multiseed.py`
- `core/multiseed_analysis.py`
- `core/plot_single_fit_diagnostics.py`
- `predict_single/*`

### 8.3 当前正式拟合入口

关键输出：

- 每个拟合任务只写一个扁平 `.joblib` payload；
- payload 内统一保存 exploration 参数、belief 和 optimizer runs；
- `run["model_spec"]` 与 `run["seed"]` 记录实际模型规格和 fit seed；
- 不额外保存 summary CSV、JSON 或任务日志。

---

## 9. Reproducibility 约定

本轮重构的验收标准是：模型逻辑不变，确定性产物 exact match。

已经加入的验证工具位于 `tests/`，核心目标是保证固定主流程下的
likelihood、belief replay、结果 schema 和画图入口保持一致。

比较规则：

- `numpy.ndarray`：比较 dtype、shape、`np.array_equal`；
- Python 标量：比较类型和值；
- dict/list/tuple：比较键顺序与元素顺序；
- 统一 joblib：比较 schema、阶段字段、参数、belief 数组及 optimizer records；
- 忽略运行时字段：`elapsed_seconds`。

## 10. 数值稳定性

| 风险点 | 当前处理 |
|---|---|
| `exp` 上溢 | 输入裁剪到 `EXP_CLIP` |
| 方差或噪声为 0 | 下界 `1e-16` |
| `softmax` 上溢 | 减最大值后再指数化 |
| `log(0)` | 使用安全下界 |
| z-score 零方差 | 标准差过小时返回全 0 |
| stopping 分母为 0 | 分母加 `1e-8` |
| sigmoid 溢出 | 使用稳定分支实现 |

所有核心数组都显式转为 `np.float64`，并对固定 shape 做校验。

---

## 11. 归档说明

早期 optimal-agent 代码、脚本、测试和文档已经从主代码库移除，并归档到：

```text
archived_optimal_agent/20260903_optimal_agent_archive/
```

当前主流程只维护 descriptive model。

---

## 12. 当前实现的最小使用示例

### 12.1 构建几何

```python
from uncertainty.task import build_geometry

geom = build_geometry(l=1.0)
```

### 12.2 单 trial belief 回放

```python
from uncertainty.model.descriptive.generative import run_trial_forward_raw

raw = run_trial_forward_raw(
    explore_params=explore_params,
    node_rewards=trial["node_rewards"],
    fixation_seq=trial["fixation_seq"],
    geom=geom,
    model_spec=model_spec,
)
```

### 12.3 计算最终 choice 概率

```python
from uncertainty.model.descriptive import choice_prob

prob = choice_prob(
    mu_path=raw["mu_path_traj"][-1],
    sigma_path=raw["sigma_path_traj"][-1],
    beta_choice_v=choice_params["beta_choice_v"],
    beta_choice_u=choice_params["beta_choice_u"],
    model_spec=model_spec,
)
```

### 12.4 运行单个 exploration 拟合

```bash
python scripts/descriptive/core/fit_one.py \
  --joblib-path data/processed/Yaya_mask_clean.joblib \
  --output-dir outputs/descriptive \
  --biases distance,switch,class,tree \
  --optimizer de_lbfgsb \
  --n-global-restarts 1 \
  --seed 0
```

### 12.5 运行当前 predict-single 模型族拟合

```bash
python scripts/descriptive/predict_single/fit_models.py \
  --models dir_no-forget_free-u_d-cl-tr \
  --datasets all \
  --seed-batch-size 100 \
  --min-effective 20 \
  --max-seeds 300 \
  --max-workers 150
```

---

## 13. 维护规则

1. 修改 task 几何、合法路径顺序、节点编号语义时，必须同步更新测试和文档。
2. 修改 observation 或 belief 公式时，必须重新生成并比较回归基线。
3. 修改 descriptive policy 的特征列顺序、归一化方式或 bias 语义时，必须更新 batch NLL 和 Python 前向路径。
4. `core.py` 只作为兼容层，不再新增数值实现。
5. 已归档内容不再作为当前主流程依赖；如需恢复，应先检查接口、测试和文档。
