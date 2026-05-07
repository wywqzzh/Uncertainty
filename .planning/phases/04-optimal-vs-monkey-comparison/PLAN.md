---
wave: 1
depends_on: [03-nonmyopic-voi-cost-sweep]
files_modified:
  - scripts/3.compare_agent.py
  - model/comparison.py
  - model/__init__.py
  - tests/test_comparison.py
autonomous: true
requirements: [COMP-01, COMP-02, COMP-03]
---

# Phase 4 Plan: 最优 vs 猴子对比分析

**目标**: 量化 VOI agent 与猴子模型的行为差距，产出论文核心对比数据。
覆盖 COMP-01（Uncertainty 轨迹上下界）、COMP-02（效率差距量化）、COMP-03（路径正确率对比）。

---

## Task 4.1: 实现 model/comparison.py 核心对比函数

<read_first>
- model/optimal.py — simulate_voi_batch, simulate_voi_trial 接口
- model/simulate.py — simulate_batch, simulate_trial 接口
- model/core.py — compute_path_stats, decision_certainty
- model/utils.py — bias_flags_from_spec, normalize_model_spec
- model/geometry.py — LEGAL_PATHS
</read_first>

### 理由

Phase 4 需要 3 类对比分析（COMP-01/02/03），它们共享数据加载、仿真运行、指标计算的基础设施。
将这些纯函数汇总到一个 `model/comparison.py` 模块中，供脚本调用。核心包括：
1. 数据准备函数（从 joblib 提取参数、构建仿真配置）
2. 隐含探索成本二分搜索（D-01/D-02/D-03）
3. 偏置分解仿真（D-07/D-08/D-09）
4. Uncertainty 轨迹对比指标（COMP-01）
5. 效率差距指标（COMP-02）
6. 路径正确率指标（COMP-03）

### 动作

#### 4.1.1: 数据加载与仿真配置构建函数

```
<action>
在 model/comparison.py 中实现:

def extract_fit_params(fit_data: dict) -> tuple[dict, dict, dict, dict, dict]:
    """从拟合输出 joblib 的 params dict 提取三阶段参数 + model_spec + normalization_stats。

    参数:
        fit_data: dict — 拟合输出的 joblib 字典，需包含:
            "params" 或 "explore_params" 键
            可选 "stop_params", "choice_params" 键
            可选 "metadata" → "model_spec" 键

    返回:
        (explore_params, stop_params, choice_params, model_spec, normalization_stats)

    搜索逻辑:
        - explore_params: 先找 data["params"]，再找 data["explore_params"]
        - stop_params: 先找 data["stop_params"]，否则从 data["metadata"] 推导默认值
        - choice_params: 先找 data["choice_params"]，否则从 data["metadata"] 推导默认值
        - model_spec: data["metadata"]["model_spec"] 或 None
        - normalization_stats: data.get("normalization_stats") 或 data.get("exploration_scaler")

def build_trial_configs_from_trials(trials: list[dict]) -> list[dict]:
    """从 load_subject_trials 返回的 trials 列表构建 simulate_voi_batch 所需的 trial_configs。

    每个 trial_config 仅包含 "node_rewards" 键。

def build_trial_configs_from_data(df_or_joblib) -> list[dict]:
    """从原始数据 joblib（DataFrame）构建 trial_configs。

    依赖 scripts/2.fit_subject_stages.py 的 load_subject_trials 模式。

def find_best_path(node_rewards: np.ndarray) -> tuple[int, int, int]:
    """根据节点真实奖励选出总价值最大的合法路径（复用 cost_sweep.py 逻辑）。
</action>
```

<acceptance_criteria>
- grep -q "def extract_fit_params" model/comparison.py
- grep -q "def build_trial_configs_from_trials" model/comparison.py
- grep -q "def find_best_path" model/comparison.py
- python -c "from model.comparison import extract_fit_params, build_trial_configs_from_trials, find_best_path"
</acceptance_criteria>

#### 4.1.2: 隐含探索成本二分搜索

```
<action>
在 model/comparison.py 中实现:

def find_implicit_cost(
    trial_configs: list[dict],
    explore_params: dict,
    geom: dict,
    avg_steps_target: float,
    model_spec: dict | None = None,
    cost_low: float = 0.0,
    cost_high: float = 5.0,
    tolerance: float = 0.5,
    max_iterations: int = 20,
    n_repeats: int = 200,
    seed: int = 0,
    depth: int = 1,
) -> dict:
    """二分搜索隐含探索成本（D-01/D-02/D-03）。

    在 [cost_low, cost_high] 区间搜索 cost_per_fixation 值，
    直到 VOI agent 平均步数与目标步数的差距 < tolerance 或迭代次数 > max_iterations。

    算法:
        1. 计算猴子平均步数作为 avg_steps_target（外部传入）
        2. 对 cost_mid = (cost_low + cost_high) / 2，运行 simulate_voi_batch
        3. 若 avg_steps_VOI(cost_mid) > avg_steps_target + tolerance → cost_low = cost_mid
        4. 若 avg_steps_VOI(cost_mid) < avg_steps_target - tolerance → cost_high = cost_mid
        5. 否则收敛，返回 cost_mid
        6. 最多迭代 max_iterations 次，取最近值

    单调性前提: avg_steps_VOI(cost) 随 cost 单调递减（由 VOI 停止逻辑保证）。
    精度要求: cost 步长精度 0.5 对应步数精度 < 0.5（D-01/D-02）。

    返回 dict:
        "implicit_cost": float — 最终收敛的 cost 值
        "avg_steps_voi": float — VOI agent 在该 cost 下的平均步数
        "avg_steps_target": float — 目标平均步数
        "n_iterations": int — 实际迭代次数
        "converged": bool — 是否满足 |avg_steps_VOI - avg_steps_target| < tolerance
        "cost_history": list[float] — 每次迭代尝试的 cost 值
        "steps_history": list[float] — 每次迭代对应的 avg_steps
</action>
```

<acceptance_criteria>
- grep -q "def find_implicit_cost" model/comparison.py
- grep -q "cost_low" model/comparison.py
- grep -q "cost_high" model/comparison.py
- grep -q "max_iterations" model/comparison.py
- grep -q "implicit_cost" model/comparison.py
- python -c "from model.comparison import find_implicit_cost"
</acceptance_criteria>

#### 4.1.3: 偏置分解仿真

```
<action>
在 model/comparison.py 中实现:

def make_no_bias_explore_params(
    explore_params: dict,
    model_spec: dict | None = None,
) -> dict:
    """将 explore_params 中的偏置参数设为 0（D-07/D-09）。

    根据 model_spec 的 enabled_biases 确定哪些偏置键需要清零:
        - "side" → beta_side = 0
        - "switch" → beta_switch = 0
        - "class" → beta_class1, beta_class2, beta_class3 = 0

    其他参数（sigma_min, alpha_obs, beta_v, beta_u, beta_d 等）保持不变。

    返回: 新 dict，不修改原始 explore_params。

def run_bias_decomposition(
    trial_configs: list[dict],
    explore_params: dict,
    stop_params: dict,
    choice_params: dict,
    node_rewards_list: list[np.ndarray],
    best_paths: list[tuple[int, int, int]],
    geom: dict,
    model_spec: dict | None = None,
    n_repeats: int = 200,
    seed: int = 0,
) -> dict:
    """运行偏置分解的三个仿真条件（D-08）。

    三个条件:
        1. 原猴子模型: simulate_batch(explore_params, stop_params, choice_params)
        2. 无偏置猴子: simulate_batch(no_bias_explore_params, stop_params, choice_params)
        3. VOI agent: simulate_voi_batch(explore_params, cost=implicit_cost)

    对每个条件输出:
        - avg_steps: 平均探索步数
        - path_accuracy: 路径正确率
        - avg_D_t: 最终 D_t 均值

    分解指标（D-08）:
        - bias_cost = orig_monkey_avg_steps - no_bias_monkey_avg_steps
          （偏置导致的步数代价）
        - strategy_gap = no_bias_monkey_avg_steps - voi_agent_avg_steps
          （纯 softmax 策略 vs VOI 策略的差距）
        - total_gap = orig_monkey_avg_steps - voi_agent_avg_steps
          （偏置 + 策略的总差距）

    参数 node_rewards_list 是每个 trial_config 对应的 node_rewards 数组列表。
    参数 best_paths 是每个 trial_config 对应的真实最佳路径列表。

    返回 dict 包含三个条件的结果 + 分解指标。
</action>
```

<acceptance_criteria>
- grep -q "def make_no_bias_explore_params" model/comparison.py
- grep -q "def run_bias_decomposition" model/comparison.py
- grep -q "beta_side" model/comparison.py
- grep -q "bias_cost" model/comparison.py
- grep -q "strategy_gap" model/comparison.py
- grep -q "total_gap" model/comparison.py
- python -c "from model.comparison import make_no_bias_explore_params, run_bias_decomposition"
</acceptance_criteria>

#### 4.1.4: Uncertainty 轨迹对比指标

```
<action>
在 model/comparison.py 中实现:

def compute_uncertainty_trajectories(
    voi_results: list[dict],
    monkey_results: list[dict],
) -> dict:
    """计算 Uncertainty 轨迹上下界（COMP-01）。

    从仿真结果提取每步 14 节点的平均 σ（均值 ± SEM）。

    输入 voi_results 和 monkey_results 为 simulate_voi_batch / simulate_batch 的返回列表。
    每个结果的 sigma_traj 为 ndarray(T+1, 14)。

    计算逻辑:
        1. 对每个结果，sigma_traj[t, :] 为第 t 步 14 个节点的 σ
        2. 计算每步平均: avg_sigma[t] = mean(sigma_traj[t, :])  (对 14 节点求平均)
        3. 对所有试次求均值和 SEM:
           - mean_sigma[t] = mean(所有试次的 avg_sigma[t])
           - sem_sigma[t] = std(所有试次的 avg_sigma[t]) / sqrt(n_trials)
        4. 不同试次长度不同（有的早停），短于 max_t 的试次
           仅贡献到其 len(fixation_seq) 步

    返回 dict:
        "voi_mean": ndarray(max_T,) — VOI agent 每步平均 σ
        "voi_sem": ndarray(max_T,) — VOI agent SEM
        "monkey_mean": ndarray(max_T,) — 猴子模型每步平均 σ
        "monkey_sem": ndarray(max_T,) — 猴子模型 SEM
        "n_voi_per_step": ndarray(max_T, int) — VOI agent 每步有效试次数
        "n_monkey_per_step": ndarray(max_T, int) — 猴子模型每步有效试次数
</action>
```

<acceptance_criteria>
- grep -q "def compute_uncertainty_trajectories" model/comparison.py
- grep -q "voi_mean" model/comparison.py
- grep -q "voi_sem" model/comparison.py
- grep -q "monkey_mean" model/comparison.py
- grep -q "n_voi_per_step" model/comparison.py
- python -c "from model.comparison import compute_uncertainty_trajectories"
</acceptance_criteria>

#### 4.1.5: 效率差距指标

```
<action>
在 model/comparison.py 中实现:

def compute_efficiency_metrics(
    voi_results: list[dict],
    monkey_results: list[dict],
    best_paths: list[tuple[int, int, int]],
) -> dict:
    """计算效率差距指标（COMP-02）。

    指标:
        - avg_steps_voi: VOI agent 平均探索步数
        - avg_steps_monkey: 猴子模型平均探索步数
        - steps_diff: avg_steps_monkey - avg_steps_voi（步数差距）
        - steps_distribution: 两个步数分布列表（用于后续 KS 检验）
        - info_gain_per_step_voi: VOI agent 每步平均信息增益
        - info_gain_per_step_monkey: 猴子模型每步平均信息增益（需从 VOI 序列计算）

    KS 检验:
        - ks_stat: scipy.stats.ks_2samp 的统计量
        - ks_pvalue: p 值
        - wasserstein: scipy.stats.wasserstein_distance

    注意: monkey_results 是 simulate_batch 产出，不含 voi_seq，
    信息增益需另行计算或用末态 σ 差值近似。

    返回 dict 包含上述指标。
</action>
```

<acceptance_criteria>
- grep -q "def compute_efficiency_metrics" model/comparison.py
- grep -q "ks_stat" model/comparison.py
- grep -q "wasserstein" model/comparison.py
- grep -q "steps_diff" model/comparison.py
- python -c "from model.comparison import compute_efficiency_metrics"
</acceptance_criteria>

#### 4.1.6: 路径正确率指标

```
<action>
在 model/comparison.py 中实现:

def compute_path_accuracy(
    voi_results: list[dict],
    monkey_results: list[dict],
    best_paths: list[tuple[int, int, int]],
) -> dict:
    """计算路径正确率对比（COMP-03）。

    指标:
        - voi_accuracy: VOI agent 正确率 = mean(chosen_path == best_path)
        - monkey_accuracy: 猴子模型正确率
        - voi_path_distribution: dict[tuple, int] — VOI agent 路径选择频率
        - monkey_path_distribution: dict[tuple, int] — 猴子模型路径选择频率
        - accuracy_diff: monkey_accuracy - voi_accuracy
        - voi_ci_low, voi_ci_high: VOI agent 正确率的 95% CI（Wilson score interval）
        - monkey_ci_low, monkey_ci_high: 猴子模型正确率的 95% CI

    best_paths 与 results 按 trial_config × n_repeats 对齐——
    每个 trial_config 的 best_path 复制 n_repeats 次。

    返回 dict 包含上述指标。
</action>
```

<acceptance_criteria>
- grep -q "def compute_path_accuracy" model/comparison.py
- grep -q "voi_accuracy" model/comparison.py
- grep -q "monkey_accuracy" model/comparison.py
- grep -q "accuracy_diff" model/comparison.py
- grep -q "voi_ci_low" model/comparison.py
- python -c "from model.comparison import compute_path_accuracy"
</acceptance_criteria>

---

## Task 4.2: 实现脚本 scripts/3.compare_agent.py

<read_first>
- scripts/3.cost_sweep.py — CLI 模式、joblib 读取模式、输出格式参考
- scripts/2.fit_subject_stages.py — 数据加载模式（load_subject_trials）
- model/comparison.py — Task 4.1 产出的核心对比函数
- model/optimal.py — simulate_voi_batch 接口
- model/simulate.py — simulate_batch 接口
</read_first>

### 理由

3 个对比分析共享同一套仿真数据（VOI agent + 猴子模型 + 真实数据），
合并为单一脚本避免重复仿真。脚本一次运行产出全部 COMP-01/02/03 指标。
遵循 D-04/D-05 的数据接口设计。

### 动作

```
<action>
创建 scripts/3.compare_agent.py:

CLI 参数:
    --data-path: str — 真实数据 joblib 路径（data/*_clean.joblib）
    --fit-path: str — 拟合结果 joblib 路径（包含 explore_params/stop_params/choice_params）
    --output-dir: str — 输出目录，默认 outputs/comparison
    --n-repeats: int — 每配置重复次数，默认 200（D-03）
    --max-steps: int — 最大探索步数，默认 20
    --seed: int — 随机种子，默认 0
    --depth: int — VOI 深度，1 或 2，默认 1
    --stop-mode: str — 停止模式 voi/dt，默认 voi

主流程 run_comparison(args):
    1. 加载真实数据（D-04: 从 data/*_clean.joblib 加载试次数据）
       — 用 scripts/2.fit_subject_stages.py 的 load_subject_trials 函数
    2. 加载拟合结果（D-05: 从 --fit-path 加载 explore_params 等）
    3. 提取 model_spec、explore_params、stop_params、choice_params
    4. 构建几何 geom = build_geometry(l=1.0)
    5. 构建 trial_configs = build_trial_configs_from_trials(trials)
    6. 计算每个 trial_config 的 best_paths
    7. 统计真实数据的平均步数 avg_steps_data
    8. 运行猴子模型仿真: simulate_batch(explore_params, stop_params, choice_params, ...)
       n_repeats 次，seed=seed
    9. 二分搜索隐含成本: find_implicit_cost(trial_configs, explore_params, geom,
       avg_steps_target=avg_steps_data, ...)
    10. 运行 VOI agent 仿真（使用隐含成本）: simulate_voi_batch(trial_configs,
        explore_params, geom, cost_per_fixation=implicit_cost, ...)
    11. 计算 Uncertainty 轨迹: compute_uncertainty_trajectories(voi_results, monkey_results)
    12. 计算效率差距: compute_efficiency_metrics(voi_results, monkey_results, best_paths)
    13. 计算路径正确率: compute_path_accuracy(voi_results, monkey_results, best_paths)
    14. 偏置分解: run_bias_decomposition(...)
    15. 汇总输出 joblib:
        output = {
            "metadata": {
                "data_path": args.data_path,
                "fit_path": args.fit_path,
                "model_spec": model_spec,
                "implicit_cost": implicit_cost_result,
                "n_repeats": n_repeats,
                "seed": seed,
                "depth": depth,
                "stop_mode": stop_mode,
                "elapsed_seconds": ...,
            },
            "data_summary": {
                "avg_steps_data": avg_steps_data,
                "n_trials": len(trials),
                "path_accuracy_data": 真实数据正确率,
            },
            "uncertainty_trajectories": uncertainty_result,
            "efficiency_metrics": efficiency_result,
            "path_accuracy": accuracy_result,
            "bias_decomposition": decomposition_result,
            "raw_results": {
                "voi_results": voi_results,
                "monkey_results": monkey_results,
            },
        }
    16. 保存为 comparison_{dataset}_{timestamp}.joblib
    17. 打印汇总表:
        — 隐含探索成本
        — 三方步数对比（数据/猴子模拟/VOI agent）
        — 三方正确率对比 + CI
        — 偏置分解（偏置代价/策略差距/总差距）

真实数据路径默认值逻辑:
    若用户指定 --data-path 则用指定值；
    否则从 --fit-path 的 metadata 中推导 data_path（如果有 source_path）；
    若也没有，则报错要求指定 --data-path。

拟合结果 joblib 加载逻辑:
    --fit-path 指向单个拟合输出的 joblib 文件（如 xxx_exploration_params.joblib）。
    该文件包含 params、metadata 等键。
    stop_params 和 choice_params 需在前缀同目录下查找对应文件:
        如 fit-path = xxx_exploration_params.joblib
        则 stopping = xxx_stopping_params.joblib, choice = xxx_choice_params.joblib
    若文件不存在，使用 DEFAULT_STOP_PARAMS / DEFAULT_CHOICE_PARAMS。
</action>
```

<acceptance_criteria>
- test -f scripts/3.compare_agent.py
- grep -q "def run_comparison" scripts/3.compare_agent.py
- grep -q "def main" scripts/3.compare_agent.py
- grep -q "\-\-data-path" scripts/3.compare_agent.py
- grep -q "\-\-fit-path" scripts/3.compare_agent.py
- grep -q "find_implicit_cost" scripts/3.compare_agent.py
- grep -q "compute_uncertainty_trajectories" scripts/3.compare_agent.py
- grep -q "compute_efficiency_metrics" scripts/3.compare_agent.py
- grep -q "compute_path_accuracy" scripts/3.compare_agent.py
- grep -q "run_bias_decomposition" scripts/3.compare_agent.py
- grep -q "joblib.dump" scripts/3.compare_agent.py
- python -c "import ast; ast.parse(open('scripts/3.compare_agent.py').read())"
</acceptance_criteria>

---

## Task 4.3: 更新 model/__init__.py 导出

<read_first>
- model/__init__.py — 当前导出结构
- model/comparison.py — Task 4.1 新增模块的所有公开函数
</read_first>

### 动作

```
<action>
在 model/__init__.py 中添加:

from .comparison import (
    extract_fit_params,
    build_trial_configs_from_trials,
    find_best_path,
    find_implicit_cost,
    make_no_bias_explore_params,
    run_bias_decomposition,
    compute_uncertainty_trajectories,
    compute_efficiency_metrics,
    compute_path_accuracy,
)

在 __all__ 中添加上述 9 个符号。
</action>
```

<acceptance_criteria>
- grep -q "from .comparison import" model/__init__.py
- grep -q "find_implicit_cost" model/__init__.py
- grep -q "compute_uncertainty_trajectories" model/__init__.py
- grep -q "compute_efficiency_metrics" model/__init__.py
- grep -q "compute_path_accuracy" model/__init__.py
- python -c "from model import find_implicit_cost, compute_uncertainty_trajectories, compute_efficiency_metrics, compute_path_accuracy, run_bias_decomposition"
</acceptance_criteria>

---

## Task 4.4: 实现测试 tests/test_comparison.py

<read_first>
- model/comparison.py — Task 4.1 的全部函数及接口
- model/optimal.py — simulate_voi_batch 测试参考
- model/simulate.py — simulate_batch 测试参考
- tests/test_optimal.py — 测试风格参考
</read_first>

### 理由

对比分析是论文核心产出的计算基础，必须有独立测试保证正确性。
重点测试: 二分搜索收敛性、偏置分解数值一致性、轨迹/效率/正确率指标正确性。

### 动作

```
<action>
创建 tests/test_comparison.py:

class TestExtractFitParams(unittest.TestCase):
    """测试从拟合 joblib 提取参数。"""
    - test_extract_from_params_dict: 输入 {"params": {...}} 返回正确
    - test_extract_with_missing_stages: 缺少 stop_params 时返回默认值
    - test_extract_model_spec: 正确提取 metadata 中的 model_spec

class TestBuildTrialConfigs(unittest.TestCase):
    """测试从 trials 列表构建 trial_configs。"""
    - test_from_trials_list: 输入标准 trials 格式
    - test_output_shape: 每个 config 包含 "node_rewards" 键，shape=(14,)

class TestFindBestPath(unittest.TestCase):
    """测试真实最佳路径计算。"""
    - test_known_rewards: 已知 reward 配置下选出最佳路径
    - test_tie_breaking: 平局时返回编号最小的路径

class TestFindImplicitCost(unittest.TestCase):
    """测试隐含探索成本二分搜索。"""
    - test_convergence: 用固定 explore_params + 小 n_repeats 确认收敛
    - test_monotonicity: cost 越大 avg_steps 越小
    - test_extreme_cost: cost=0 步数最多，cost 大步数最少
    - test_max_iterations: 超过 max_iterations 时返回最近值

class TestMakeNoBiasExploreParams(unittest.TestCase):
    """测试偏置参数清零。"""
    - test_zero_side_bias: enabled_biases 含 side 时 beta_side=0
    - test_zero_all_biases: 三个偏置全开时全部清零
    - test_preserve_other_params: beta_v/beta_u/beta_d 不变
    - test_no_biases_enabled: enabled_biases 为空时不改变任何参数

class TestRunBiasDecomposition(unittest.TestCase):
    """测试偏置分解仿真。"""
    - test_decomposition_sum: bias_cost + strategy_gap ≈ total_gap
    - test_voi_fewer_steps: VOI agent 平均步数 ≤ 猴子模拟

class TestComputeUncertaintyTrajectories(unittest.TestCase):
    """测试 Uncertainty 轨迹计算。"""
    - test_output_shapes: voi_mean/voi_sem 为 1D array
    - test_monkey_higher_sigma: 猴子轨迹 SEM ≥ VOI 轨迹 SEM
    - test_per_step_counts: n_per_step 单调递减（长轨迹试次更多）

class TestComputeEfficiencyMetrics(unittest.TestCase):
    """测试效率差距指标。"""
    - test_ks_output: ks_stat 和 ks_pvalue 在合法范围
    - test_steps_diff_sign: 猴子步数 ≥ VOI 步数

class TestComputePathAccuracy(unittest.TestCase):
    """测试路径正确率。"""
    - test_accuracy_range: 0 ≤ accuracy ≤ 1
    - test_ci_coverage: CI 宽度 > 0
    - test_voi_higher_accuracy: VOI 正确率 ≥ 猴子正确率（cost 合理时）

所有测试使用标准 model_spec（separate + stepwise_zscore + 全偏置），
构建小规模 reward 配置（5 个 configs × 10 repeats）快速验证。
</action>
```

<acceptance_criteria>
- test -f tests/test_comparison.py
- grep -q "TestExtractFitParams" tests/test_comparison.py
- grep -q "TestFindImplicitCost" tests/test_comparison.py
- grep -q "TestMakeNoBiasExploreParams" tests/test_comparison.py
- grep -q "TestRunBiasDecomposition" tests/test_comparison.py
- grep -q "TestComputeUncertaintyTrajectories" tests/test_comparison.py
- grep -q "TestComputeEfficiencyMetrics" tests/test_comparison.py
- grep -q "TestComputePathAccuracy" tests/test_comparison.py
- python -m unittest tests.test_comparison -v 2>&1 | grep -q "OK"
</acceptance_criteria>

---

## Task 4.5: 端到端验证

<read_first>
- scripts/3.compare_agent.py — 完整脚本
- model/comparison.py — 所有对比函数
- tests/test_comparison.py — 单元测试
</read_first>

### 理由

端到端验证确保脚本可正确运行，从数据加载到指标产出全链路通。
使用小规模参数快速验证，而非完整数据集。

### 动作

```
<action>
1. 运行全部测试: python -m unittest discover -s tests -p "test_*.py"
   确认所有现有测试 + 新测试通过

2. 对 scripts/3.compare_agent.py 做语法验证:
   python -c "import ast; ast.parse(open('scripts/3.compare_agent.py').read())"

3. 运行脚本的 --help 验证 CLI 解析正确:
   python scripts/3.compare_agent.py --help

4. 验证 model/comparison.py 的 import:
   python -c "from model.comparison import (
       extract_fit_params, build_trial_configs_from_trials, find_best_path,
       find_implicit_cost, make_no_bias_explore_params, run_bias_decomposition,
       compute_uncertainty_trajectories, compute_efficiency_metrics, compute_path_accuracy
   )"

5. 验证 model/__init__.py 的导出:
   python -c "from model import find_implicit_cost, compute_uncertainty_trajectories"
</action>
```

<acceptance_criteria>
- python -m unittest discover -s tests -p "test_*.py" 2>&1 | grep -q "OK"
- python scripts/3.compare_agent.py --help 2>&1 | grep -q "data-path"
- python -c "from model import find_implicit_cost" 2>&1 | wc -l = 0 (无错误输出)
</acceptance_criteria>

---

## must_haves（目标后向验证）

1. **COMP-01**: `compute_uncertainty_trajectories()` 输出 VOI agent 与猴子模型的 σ 轨迹上下界，VOI agent 轨迹 ≤ 猴子模型轨迹（等步数条件下信息获取效率高）
2. **COMP-02**: `find_implicit_cost()` 通过二分搜索反推隐含探索成本，输出效率差距指标（步数差、KS 距离、Wasserstein 距离）
3. **COMP-03**: `compute_path_accuracy()` 输出三方路径正确率对比 + 95% CI
4. **偏置分解**: `run_bias_decomposition()` 量化偏置 vs 策略的贡献比例（D-08: bias_cost + strategy_gap = total_gap）
5. **脚本**: `scripts/3.compare_agent.py` 一次运行产出全部对比数据，输出可被 Phase 7 VIS-02 消费
6. **公平对比**: 所有仿真共享 σ_min/α_obs/σ_prior + init_belief（研究 #4.5），VOI agent 不跳过初始化
7. **数值稳定性**: 二分搜索的 cost 值在 [0, 5.0] 有界，最多 20 次迭代
