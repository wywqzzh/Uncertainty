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

本模型是 **descriptive model**，即描述并拟合真实行为，不是 optimal planning agent。  
因此当前实现不会向未来做 look-ahead，也不会主动规划信息采集策略。未来如果要实现最优 agent，应复用 task / observation / belief 边界，在新的 planning 模块中定义目标函数和策略搜索，不应改写当前 descriptive pipeline 的数值定义。

---

## 2. 重构后的模块边界

```text
src/uncertainty/model/
├── constants.py      # 维度、默认模型规格、参数边界、优化器选项、数值常量
├── geometry.py       # 任务几何、LEGAL_PATHS、左右侧节点、位置类别
├── task.py           # 任务静态契约 facade：常量、几何约定、编号/路径校验工具
├── observation.py    # 观测模型：obs_noise_sq 与 update_mode 参数选择
├── belief.py         # belief 更新：bayesian_update、路径层聚合、最终 belief 提取
├── descriptive.py    # 描述性策略：exploration / stopping / choice 特征、归一化、概率
├── core.py           # 兼容层：从 observation/belief/descriptive re-export 旧公共 API
├── forward.py        # trial 前向回放：初始化、belief 轨迹、fixation 概率序列
├── batch.py          # 批量 NLL：Numba 内核、数据预处理、分块并行
├── fit.py            # 分阶段拟合：exploration、stopping、choice、subject 级流程
├── simulate.py       # 生成式仿真：按给定参数采样 fixation、stop、choice
├── utils.py          # 数值稳定工具、输入校验、model_spec 管理
└── __init__.py       # 公共 API 聚合导出
```

### 2.1 边界含义

| 模块 | 责任 | 不负责 |
|---|---|---|
| `uncertainty.task` | 暴露任务固定契约：节点数、路径数、合法路径、几何构造、编号转换与校验 | 不定义新任务规则，不重排 `LEGAL_PATHS` |
| `model/primitives.py` | 共享 observation noise、贝叶斯更新、路径 belief 聚合 | 不计算行为概率，不拟合参数 |
| `model/descriptive/generative.py` | 描述模型的 fixation / stop / choice 概率与 trial 前向回放 | 不做优化搜索 |
| `model/descriptive/fitting.py` | 描述模型 NLL 与三阶段拟合 | 不处理 CLI I/O |
| `model/descriptive/simulation.py` | 给定描述模型参数进行行为仿真 | 不重新定义 NLL |
| `model/optimal_agent/generative.py` | optimal agent 的 planning、action value、trial/batch rollout | 不依赖 descriptive policy |
| `model/optimal_agent/fitting.py` | 用猴子注视序列拟合 optimal-agent policy 参数 | 不复制 planner 逻辑 |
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

`model_spec` 控制模型族：

```python
model_spec = {
    "update_mode": "single",
    "normalization": "raw" | "stepwise_zscore",
    "enabled_biases": tuple[str, ...],  # side / switch / class / tree
    "use_distance": bool,               # False 时 beta_d 不进入优化向量
    "sigma_prior_mode": "learn" | "fixed",
    "sigma_prior_value": float,
    "fixed_gamma_obs": float | None,   # 非 None 时 gamma_obs 不进入优化向量
}
```

`normalize_model_spec()` 会补齐默认值并规范化字符串。  
拟合网格通过不同 `model_spec` 比较模型族，但每个模型族内的前向计算顺序保持固定。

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

### 4.2 Update 参数选择

```python
def get_update_params(explore_params, stage, model_spec=None) -> tuple[float, float, float]:
    ...
```

`stage` 取值：

- `"init"`：中心点 O 的初始化更新；
- `"explore"`：自由探索 fixation 的更新。

`update_mode` 语义：

| update_mode | 参数化 |
|---|---|
| `single` | 初始化和探索共用 `log_sigma_min_obs`, `sigma_max_frac_obs`, `gamma_obs` |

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

### 6.3 归一化

Exploration：

```python
def normalize_exploration_continuous(continuous, normalization)
```

Choice：

```python
def normalize_choice_continuous(continuous, normalization)
```

两种模式：

| normalization | 含义 |
|---|---|
| `raw` | 不做归一化，直接使用原始尺度 |
| `stepwise_zscore` | 在当前决策集合内逐列 z-score |

决策集合：

- exploration 的 stepwise z-score 在当前 14 个候选节点内进行；
- choice 的 stepwise z-score 在当前 8 条合法路径内进行；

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
    -> normalization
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
  core/             # 当前通用拟合与诊断入口
  predict_single/   # 当前保留的 predict-first single 模型族实验
  maintenance/      # 结果盘点、筛选和清理工具
  archive/          # 不再作为主流程入口的历史/参考脚本
```

当前主线优先使用：

- `core/fit_subject_stages.py`
- `core/fit_exploration_multiseed.py`
- `core/plot_exploration_multiseed_analysis.py`
- `predict_single/*`

### 8.3 `scripts/descriptive/archive/fit_model_grid.py`

该脚本已归档。它曾负责把多个 dataset、normalization、sigma prior mode
组合成任务网格，并逐个拟合。当前 exploration 主实验不再优先使用该入口，
仅作为历史参考和回归工具保留。

关键输出：

- 每个拟合任务只写一个扁平 `.joblib` payload；
- payload 内统一保存 exploration 参数与 belief、可选 stopping、choice 和 optimizer runs；
- `run["model_spec"]` 与 `run["seed"]` 记录实际模型规格和 fit seed；
- 不额外保存 grid summary CSV 或任务日志；图片统一写入根目录 `figures/`。

如需重新使用，应优先确认它仍符合当前 single-only 模型设定。

---

## 9. Reproducibility 约定

本轮重构的验收标准是：模型逻辑不变，确定性产物 exact match。

已经加入的验证工具：

```text
tests/utils_regression.py
scripts/regression/verify_fit_model_grid_reference.py
scripts/regression/write_fit_model_grid_manifest.py
tests/test_fit_model_grid_regression.py
```

比较规则：

- `numpy.ndarray`：比较 dtype、shape、`np.array_equal`；
- Python 标量：比较类型和值；
- dict/list/tuple：比较键顺序与元素顺序；
- 统一 joblib：比较 schema、阶段字段、参数、belief 数组及 optimizer records；
- 忽略运行时字段：`elapsed_seconds`。

小切片黄金回归：

```text
tests/regression_data/fit_model_grid_slice/
```

覆盖：

- `update_mode`: `single`
- `normalization`: `raw`, `stepwise_zscore`
- `sigma_prior_mode`: `learn`, `fixed`, `both`

---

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

## 11. 与未来 optimal agent 的接口关系

未来如果要实现“最优情况下应该怎么盯点以减少不确定性并做出决定”的 agent，建议新增 planning 层，而不是修改当前 descriptive 层。

可复用部分：

- `uncertainty.task`：任务结构、合法路径、节点编号；
- `model/primitives.py`：给定 fixation 后的观测噪声模型与 belief transition；
- `model/descriptive/generative.py` 中的 choice 或 stopping helper 可作为对照，但不应作为 optimal policy 的定义。

应新增的部分：

```text
src/uncertainty/model/optimal_agent/generative.py
```

或后续包级结构：

```text
src/uncertainty/model/
  task.py
  observation.py
  belief.py
  descriptive.py
  planning.py
```

optimal agent 应显式定义：

- 状态：当前 belief、当前位置、已用 fixation 次数；
- 动作：下一眼可注视的节点；
- transition：调用 observation + belief update；
- 目标：减少路径选择不确定性、最大化期望 reward、或二者加权；
- 限制：每次 fixation 只能对距离相关范围产生有限信息，不通过学习观测噪声规避任务约束；
- stopping/choice：由规划目标派生，而不是沿用 descriptive 拟合参数。

这样可以保证两个系统边界清晰：

- descriptive model：解释猴子实际怎么做；
- optimal agent：定义任务约束下理想情况下应该怎么做。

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

### 12.4 运行 grid 拟合

```bash
python scripts/descriptive/archive/fit_model_grid.py \
  --datasets Yaya_mask \
  --update-modes single \
  --normalizations raw,stepwise_zscore \
  --sigma-prior-mode both \
  --optimizer de_lbfgsb \
  --backend numba \
  --n-global-restarts 10 \
  --global-restart-workers 10 \
  --observation-mode sampled_mean \
  --observation-samples 1 \
  --seed 0 \
  --max-workers 1
```


---

## 13. 维护规则

1. 修改 task 几何、合法路径顺序、节点编号语义时，必须同步更新测试和文档。
2. 修改 observation 或 belief 公式时，必须重新生成并比较回归基线。
3. 修改 descriptive policy 的特征列顺序、归一化方式或 bias 语义时，必须更新 batch NLL 和 Python 前向路径。
4. `core.py` 只作为兼容层，不再新增数值实现。
5. 新增 optimal agent 时，应通过新的 planning 模块接入，不应把规划逻辑混入 descriptive policy。
