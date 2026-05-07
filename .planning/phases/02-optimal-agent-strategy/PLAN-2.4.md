---
wave: 2
depends_on: [PLAN-2.1, PLAN-2.2, PLAN-2.3]
files_modified: [tests/test_optimal.py]
autonomous: true
requirements: [STOP-01, STOP-02, CHOICE-01, CHOICE-02, SIM-01, SIM-02, SIM-03]
---

# Plan 2.4: 单元测试 tests/test_optimal.py

为 `model/optimal.py` 全部公开函数编写单元测试。

## Tasks

<task id="T2.4.1" title="编写停止检查测试类 TestVoiStopCheck 和 TestDtStopCheck">
<read_first>
- tests/test_voi.py（测试风格参考）
- model/optimal.py（voi_stop_check / dt_stop_check 实现）
</read_first>

<actions>
- 创建 `tests/test_optimal.py`，顶部写入 `from __future__ import annotations`、中文模块 docstring
- 导入必要模块：`unittest`, `numpy as np`, `model.optimal`, `model.geometry`, `model.core`, `model.forward`
- 实现 `TestVoiStopCheck(unittest.TestCase)`：
  - `test_stop_when_max_voi_below_cost`：`voi_stop_check(0.01, 0.05)` → True
  - `test_continue_when_max_voi_above_cost`：`voi_stop_check(0.01, 0.001)` → False
  - `test_zero_cost_stops_only_when_zero_voi`：`voi_stop_check(0.0, 0.0)` → True，`voi_stop_check(0.001, 0.0)` → False
  - `test_high_cost_always_stops`：`voi_stop_check(1e-100, 1e6)` → True
  - `test_negative_cost_raises`：`voi_stop_check(0.5, -0.1)` → ValueError
- 实现 `TestDtStopCheck(unittest.TestCase)`：
  - `test_stop_when_D_t_above_threshold`：`dt_stop_check(0.95, 0.9)` → True
  - `test_continue_when_D_t_below_threshold`：`dt_stop_check(0.85, 0.9)` → False
  - `test_exact_threshold_not_stopping`：`dt_stop_check(0.9, 0.9)` → False（严格 >，不含等号）
  - `test_zero_threshold_stops_on_positive_D`：`dt_stop_check(0.01, 0.0)` → True
  - `test_negative_threshold_raises`：`dt_stop_check(0.5, -1.0)` → ValueError
</actions>

<acceptance_criteria>
- `grep -q "class TestVoiStopCheck" tests/test_optimal.py`
- `grep -q "class TestDtStopCheck" tests/test_optimal.py`
- `grep -c "def test_" tests/test_optimal.py` ≥ 10（至少包含停止检查的 10 个测试）
- `python -m unittest tests.test_optimal.TestVoiStopCheck tests.test_optimal.TestDtStopCheck` → OK
</acceptance_criteria>
</task>

<task id="T2.4.2" title="编写路径选择测试类 TestVoiChoosePath 和 TestVoiPathProbs">
<read_first>
- tests/test_optimal.py（刚创建，追加内容）
- model/optimal.py（voi_choose_path / voi_path_probs 实现）
- model/geometry.py（LEGAL_PATHS 格式）
</read_first>

<actions>
- 实现 `TestVoiChoosePath(unittest.TestCase)`：
  - `setUp`：构建几何 `build_geometry(l=1.0)`
  - `test_returns_tuple_of_three_ints`：返回值为 `tuple[int,int,int]`
  - `test_known_reward_chooses_highest`：手工构造 reward 使某条路径 value 最大，验证选择
  - `test_tie_breaking`：构造两条路径 value 完全相同的 reward，验证选择编号最小路径
  - `test_result_is_legal_path`：返回值在 LEGAL_PATHS 中
- 实现 `TestVoiPathProbs(unittest.TestCase)`：
  - `setUp`：同上
  - `test_output_shape`：`voi_path_probs(...)` 返回 shape=(8,) float64
  - `test_sums_to_one`：输出 sum ≈ 1.0（容差 1e-12）
  - `test_argmax_matches_choose_path`：`np.argmax(probs)` 选择的路径与 `voi_choose_path` 一致
  - `test_beta_choice_v_affects_concentration`：`beta_choice_v=100.0` 时 probs 更集中（接近 one-hot），`beta_choice_v=0.01` 时更均匀
  - `test_no_nan_or_inf`：极端参数下无 NaN/Inf
</actions>

<acceptance_criteria>
- `grep -q "class TestVoiChoosePath" tests/test_optimal.py`
- `grep -q "class TestVoiPathProbs" tests/test_optimal.py`
- `python -m unittest tests.test_optimal.TestVoiChoosePath tests.test_optimal.TestVoiPathProbs` → OK
</acceptance_criteria>
</task>

<task id="T2.4.3" title="编写仿真测试类 TestSimulateVoiTrial">
<read_first>
- tests/test_optimal.py（追加内容）
- model/optimal.py（simulate_voi_trial 实现）
- model/forward.py（init_belief、run_trial_forward_raw）
- model/core.py（bayesian_update）
- CONTEXT.md D-12（输出格式）
</read_first>

<actions>
- 实现 `TestSimulateVoiTrial(unittest.TestCase)`：
  - `setUp`：构建几何、标准 explore_params（与 test_voi.py 对齐）、model_spec
  - `test_output_contains_all_keys`：返回 dict 包含 D-12 规定的全部 10 个键
  - `test_trajectory_shapes`：
    - `mu_traj.shape[1] == 14`
    - `sigma_traj.shape[1] == 14`
    - `mu_path_traj.shape[1] == 8`
    - `sigma_path_traj.shape[1] == 8`
    - `mu_traj.shape[0] == len(fixation_seq) + 1`
    - `D_t_seq` 长度 = `len(fixation_seq) + 1`
    - `voi_seq` 长度 = `len(fixation_seq) + 1`
  - `test_voi_mode_stops_correctly`：`stop_mode="voi"` + `cost_per_fixation=0.1`，仿真在某步自然停止，`forced_stop=False`
  - `test_dt_mode_stops_correctly`：`stop_mode="dt"` + `dt_threshold=1.5`，仿真在某步自然停止
  - `test_forced_stop_on_max_steps`：`max_steps=2` 且低 cost，agent 探索 2 步后被迫停止，`forced_stop=True`
  - `test_cost_zero_explores_most`：`cost_per_fixation=0.0` 时的探索步数 ∶ ≥ `cost_per_fixation=0.1` 时的步数
  - `test_cost_huge_explores_least`：`cost_per_fixation=1e6` 时 forced_stop=True，探索步数极少
  - **SIM-03 核心测试** `test_belief_consistency_with_monkey_model`：
    - 用 `simulate_voi_trial` 生成一个试次，记录 `fixation_seq`
    - 用 `run_trial_forward_raw(explore_params, node_rewards, fixation_seq, geom, model_spec)` 回放相同注视序列
    - 对比 `mu_traj` 和 `sigma_traj` 逐元素：`max_diff < 1e-12`
    - 此测试证明 VOI agent 的贝叶斯更新与猴子模型完全一致
  - `test_sigma_never_increases`：轨迹中 `sigma_traj[t+1] <= sigma_traj[t]` 逐节点（贝叶斯更新不变量）
  - `test_global_scaling_warning`：`model_spec={"normalization": "global_scaling"}` 发出 warning
</actions>

<acceptance_criteria>
- `grep -q "class TestSimulateVoiTrial" tests/test_optimal.py`
- `grep -q "test_belief_consistency_with_monkey_model" tests/test_optimal.py`
- `grep -q "run_trial_forward_raw" tests/test_optimal.py`
- `grep -q "test_voi_mode_stops_correctly" tests/test_optimal.py`
- `grep -q "test_dt_mode_stops_correctly" tests/test_optimal.py`
- `grep -q "test_forced_stop_on_max_steps" tests/test_optimal.py`
- `python -m unittest tests.test_optimal.TestSimulateVoiTrial` → OK
</acceptance_criteria>
</task>

<task id="T2.4.4" title="编写批量仿真测试类 TestSimulateVoiBatch">
<read_first>
- tests/test_optimal.py（追加内容）
- model/optimal.py（simulate_voi_batch 实现）
</read_first>

<actions>
- 实现 `TestSimulateVoiBatch(unittest.TestCase)`：
  - `setUp`：与 TestSimulateVoiTrial 相同的几何和参数
  - `test_output_is_list_of_dicts`：返回 `list[dict]`，每个元素包含 trial 输出键
  - `test_length_matches_config`：`len(trial_configs) * n_repeats == len(results)`
  - `test_deterministic_repeats`：同一 `trial_config` + `n_repeats=5`，5 个结果完全相同
  - `test_seed_reproducibility`：`seed=42` 两次调用输出完全一致
  - `test_empty_configs`：`trial_configs=[]` 返回 `[]`
  - `test_multiple_configs`：2 个不同 `trial_configs` 各 `n_repeats=1`，输出 2 个不同结果
</actions>

<acceptance_criteria>
- `grep -q "class TestSimulateVoiBatch" tests/test_optimal.py`
- `grep -q "test_deterministic_repeats" tests/test_optimal.py`
- `grep -q "test_seed_reproducibility" tests/test_optimal.py`
- `python -m unittest tests.test_optimal.TestSimulateVoiBatch` → OK
</acceptance_criteria>
</task>

<task id="T2.4.5" title="编写交叉验证测试类 TestVoiMonkeyCrossValidation">
<read_first>
- tests/test_optimal.py（追加内容）
- model/optimal.py（simulate_voi_trial）
- model/forward.py（run_trial_forward_raw）
- model/core.py（bayesian_update, compute_path_stats, decision_certainty）
</read_first>

<actions>
- 实现 `TestVoiMonkeyCrossValidation(unittest.TestCase)`：
  - `setUp`：创建 10 组随机 reward 配置
  - `test_belief_traj_match_10_random_configs`：
    - 对 10 组随机 reward + 中等参数，用 `simulate_voi_trial` 生成试次
    - 提取 `fixation_seq`，用 `run_trial_forward_raw` 重新回放
    - 对比 `mu_traj` 和 `sigma_traj` 最大绝对差 < 1e-12
  - `test_path_stats_consistent`：仿真结束时 `voi_choose_path` 选择的路径，其 `mu_path` 确实最大
  - `test_D_t_monotone_increasing`：`D_t_seq` 逐元素递增（探索增加信息，确定度只增不减）
    - 注：严格递增可能不满足（某些注视可能不增加 D_t），改为非递减检验
  - `test_multiple_update_modes`：对 `update_mode="single"/"init_sigma"/"separate"` 三种模式各运行一次仿真，确认参数正确传播、无报错
</actions>

<acceptance_criteria>
- `grep -q "class TestVoiMonkeyCrossValidation" tests/test_optimal.py`
- `grep -q "test_belief_traj_match_10_random_configs" tests/test_optimal.py`
- `grep -q "test_multiple_update_modes" tests/test_optimal.py`
- `python -m unittest tests.test_optimal.TestVoiMonkeyCrossValidation` → OK
- 10 个随机配置下两种路径的 belief 轨迹最大差 < 1e-12
</acceptance_criteria>
</task>

<task id="T2.4.6" title="运行全部测试确认无回归">
<read_first>
- tests/test_optimal.py（全部测试类完成）
- tests/test_voi.py（确认既有测试不受影响）
</read_first>

<actions>
- 运行 `python -m unittest tests.test_optimal -v`，确认全部 6 个测试类绿色通行
- 运行 `python -m unittest tests.test_voi`，确认 Phase 1 测试无回归
- 运行 `python -m unittest discover -s tests -p "test_*.py" -v`，确认全局无回归
</actions>

<acceptance_criteria>
- `python -m unittest tests.test_optimal` → 全部 OK，0 failures
- `python -m unittest tests.test_voi` → 全部 OK（Phase 1 无回归）
- 测试类数量 ≥ 6（TestVoiStopCheck, TestDtStopCheck, TestVoiChoosePath, TestVoiPathProbs, TestSimulateVoiTrial, TestSimulateVoiBatch, TestVoiMonkeyCrossValidation → 7 个）
- 测试方法数量 ≥ 30
</acceptance_criteria>
</task>

## Verification

1. `python -m unittest tests.test_optimal -v` → 全部绿色通行
2. 覆盖 `stop_mode="voi"` 和 `stop_mode="dt"` 两种模式
3. 10 个随机 reward 配置下，VOI agent 与猴子模型的 belief 轨迹最大差 < 1e-12（SIM-03）
4. 3 种 update_mode 均有独立测试
5. seed=42 两次运行产出完全一致的 fixation_seq 和 chosen_path
6. Phase 1 测试无回归

## must_haves

1. 7 个测试类全部绿色通行
2. SIM-03 交叉验证测试 `test_belief_traj_match_10_random_configs` 通过，最大差 < 1e-12
3. 覆盖 voi/dt 两种停止模式
4. 覆盖 3 种 update_mode 的参数传播
5. 确定性测试（重复运行 / seed 可重复性）
6. 极端参数测试（cost=0, cost=∞, max_steps=1）
7. `voi_path_probs` 不含 β_u 或 z-score（D-10 约束验证）
