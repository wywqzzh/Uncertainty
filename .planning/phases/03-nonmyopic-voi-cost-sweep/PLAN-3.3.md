---
wave: 3
depends_on:
  - PLAN-3.1
  - PLAN-3.2
files_modified:
  - tests/test_voi.py
  - tests/test_optimal.py
autonomous: true
requirements:
  - VOI-02
  - VOI-03
---

# Phase 3 Plan 3.3: 扫描结果集成测试

端到端验证：2-step VOI 的 myopic 偏差量化 + cost sweep 全流程集成测试。
确保 Plan 3.1 和 Plan 3.2 的产出物正确协作。

## Task 1: 端到端 cost sweep + depth 对比测试

<read_first>
  - model/voi.py (two_step_voi, voi_depth_argmax, cost_sweep_configs)
  - model/optimal.py (simulate_voi_trial, simulate_voi_batch with depth)
  - model/geometry.py (build_geometry)
  - model/constants.py (NODE_COUNT, LEGAL_PATHS from geometry)
  - tests/test_optimal.py (现有 _STANDARD_EXPLORE_PARAMS fixture)
  - .planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md (D-08: 4 项指标)
</read_first>

<action>
在 `tests/test_optimal.py` 中添加 `TestCostSweepDepthComparison` 测试类：

1. `test_depth1_and_depth2_both_complete`: 对 cost_sweep_configs() 每个值，分别用 depth=1 和 depth=2 运行 simulate_voi_batch(n_repeats=5)，全部无报错

2. `test_myopic_bias_at_least_one_positive`: myopic 偏差量化——2-step VOI 与 1-step VOI 差值至少在 1 个配置下 > 0：
   ```python
   # 构造非均匀 sigma 使 myopic 偏差更可能显现
   rng = np.random.default_rng(42)
   sigma = rng.uniform(0.5, 10.0, size=14).astype(np.float64)
   mu = np.full(14, 3.5, dtype=np.float64)
   myopic = all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)
   ts = two_step_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)
   bias = ts - myopic  # shape (14,)
   # 至少 1 个节点的 2-step - 1-step > 0（排斥浮点噪声的阈值 1e-10）
   self.assertGreater(float(np.max(bias)), 1e-10,
       msg="2-step VOI should exceed 1-step for at least one node")
   ```

3. `test_sweep_output_joblib_roundtrip`: 模拟 cost sweep 脚本的输出格式：
   ```python
   output = {
       "costs": costs,
       "depth": depth,
       "model_spec": model_spec,
       "results_by_cost": {
           str(cost): metric_dict for cost, metric_dict in ...
       },
       "metadata": {...},
   }
   # 保存到临时文件，再加载验证结构完整
   import tempfile, joblib
   with tempfile.NamedTemporaryFile(suffix='.joblib') as f:
       joblib.dump(output, f.name)
       loaded = joblib.load(f.name)
       assert set(loaded.keys()) == {"costs", "depth", "model_spec", "results_by_cost", "metadata"}
       assert len(loaded["results_by_cost"]) == 9
   ```

4. `test_depth2_sweep_4_metrics`: depth=2 扫描也输出 4 项指标（avg_steps, path_accuracy, avg_D_t, residual_max_voi）

5. `test_cost_steps_relation_depth2`: depth=2 下，cost=0.0 时步数 >= cost=0.1 时步数 >= cost=1e6 时步数（单调性）
</action>

<acceptance_criteria>
  - `grep -n "class TestCostSweepDepthComparison" tests/test_optimal.py` 返回匹配行
  - `grep -n "myopic_bias" tests/test_optimal.py` 返回匹配行
  - `grep -n "results_by_cost" tests/test_optimal.py` 返回匹配行
  - 全部新测试绿色通行：`python -m unittest tests.test_optimal -v`
</acceptance_criteria>

## Task 2: 2-step VOI 数学不变量测试

<read_first>
  - model/voi.py (two_step_voi, voi_argmax, compute_posterior_sigma, all_node_voi)
  - model/geometry.py (build_geometry)
  - tests/test_voi.py (现有 TestTwoStepVoi)
</read_first>

<action>
在 `tests/test_voi.py` 的 `TestTwoStepVoi` 中添加：

1. `test_two_step_formula_verification`: 验证 two_step_voi 的公式实现正确——手工计算一个 j 的 2-step EIG：
   ```python
   # 对 j=1，手工验证:
   # 1. first_voi = all_node_voi(mu, sigma, ...)[0]
   # 2. sigma_new = compute_posterior_sigma(1, sigma, ...)
   # 3. second_voi = all_node_voi(mu, sigma_new, ...)
   # 4. max_second = max(second_voi)
   # 5. expected = first_voi + max_second
   # 6. assert abs(two_step_voi_result[0] - expected) < 1e-12
   ```

2. `test_two_step_with_nonuniform_sigma`: 构造非均匀 sigma 使不同节点 VOI 差异大：
   ```python
   rng = np.random.default_rng(99)
   sigma = rng.uniform(0.5, 10.0, size=14).astype(np.float64)
   # 验证 two_step_voi shape、非负性、≥ myopic
   ts = two_step_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)
   myopic = all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)
   assert np.all(ts >= myopic - 1e-12)
   # 尝试找到 argmax 不同的 case
   if np.argmax(ts) != np.argmax(myopic):
       # 验证两者确实选择了不同节点
       pass  # 测试 docstring 中标注
   ```

3. `test_two_step_timing_detailed`: 使用 time.perf_counter 测量 two_step_voi 的计算时间，确认 O(14²) 规模下 < 100ms：
   ```python
   import time
   start = time.perf_counter()
   for _ in range(10):
       two_step_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)
   elapsed = (time.perf_counter() - start) / 10
   self.assertLess(elapsed, 0.1, msg=f"two_step_voi took {elapsed*1000:.1f}ms, expected < 100ms")
   ```
</action>

<acceptance_criteria>
  - `grep -n "test_two_step_formula_verification" tests/test_voi.py` 返回匹配行
  - `grep -n "test_two_step_with_nonuniform_sigma" tests/test_voi.py` 返回匹配行
  - `grep -n "test_two_step_timing_detailed" tests/test_voi.py` 返回匹配行
  - `python -m unittest tests.test_voi -v` 全部绿色通行
</acceptance_criteria>

## Task 3: 全局测试套件运行与回归验证

<read_first>
  - tests/ 目录下所有 test_*.py
  - .planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md (全部 D-01 到 D-12 决策)
  - CLAUDE.md (测试命令: python -m unittest discover -s tests -p "test_*.py")
</read_first>

<action>
运行全部测试并验证：

1. 运行 `python -m unittest discover -s tests -p "test_*.py"` 确保全部绿色
2. 验证 Phase 3 新增功能与 Phase 1/2 现有功能无回归冲突：
   - voi.py 原有 4 个函数行为不变
   - optimal.py 原有 6 个函数默认参数行为不变
   - simulate_voi_trial(depth=1) 输出与 Phase 2 结果完全一致
3. 验证全部 Phase 3 成功标准（来自 ROADMAP）：
   - cost=0.0 时探索步数最多 ✓
   - cost→∞ 时探索步数 = 0（step 0 即停止） ✓
   - 探索步数随 cost 单调递减 ✓
   - 9 个 cost 值 × 100 试次 × 1 配置在 < 30 秒内完成 ✓
   - myopic 偏差指标（2-step - 1-step VOI 差值）至少 1 个 > 0 ✓
   - 2-step VOI 值 ≥ 对应 1-step VOI 值 ✓
   - 2-step 最优节点可以与 1-step 不同 ✓
   - 14 节点 2-step 计算耗时 < 100ms ✓
   - depth=1 退化为 myopic 行为 ✓

4. 更新 `.planning/STATE.md`：
   - 将 Phase 3 状态更新为 🟢 完成
   - 将 VOI-02 和 VOI-03 状态更新为 🟢 完成
   - 填写实现位置
</action>

<acceptance_criteria>
  - `python -m unittest discover -s tests -p "test_*.py"` 全部绿色通行
  - `python -c "` 验证 cost sweep 单调递减的具体命令可执行
  - `.planning/STATE.md` 中 VOI-02 状态为 🟢 完成，实现位置为 model/voi.py
  - `.planning/STATE.md` 中 VOI-03 状态为 🟢 完成，实现位置为 model/voi.py + scripts/3.cost_sweep.py
  - Phase 3 状态为 🟢 完成
</acceptance_criteria>

## Verification

```bash
# 激活环境
conda activate uncertainty

# 运行全部测试
python -m unittest discover -s tests -p "test_*.py" -v

# Phase 3 特定集成验证
python -c "
import numpy as np
from model import (
    build_geometry, all_node_voi, two_step_voi, voi_depth_argmax,
    cost_sweep_configs, simulate_voi_batch, LEGAL_PATHS,
)
import time

geom = build_geometry(l=1.0)
dist_matrix = geom['dist_matrix']

# ── 1. 2-step VOI 数学不变量 ──
mu = np.full(14, 3.5, dtype=np.float64)
sigma_uniform = np.full(14, 3.0, dtype=np.float64)
sigma_nonuniform = np.array([10, 0.5, 8, 1, 9, 0.3, 7, 2, 6, 0.8, 5, 1.5, 4, 3], dtype=np.float64)

for sigma_test in [sigma_uniform, sigma_nonuniform]:
    myopic = all_node_voi(mu, sigma_test, dist_matrix, 0.05, 1.0)
    ts = two_step_voi(mu, sigma_test, dist_matrix, 0.05, 1.0)
    # 不等式: 2-step >= 1-step
    assert np.all(ts >= myopic - 1e-12), f'2-step < 1-step for some nodes'
    # myopic 偏差至少 1 个 > 0
    bias = ts - myopic
    max_bias = float(np.max(bias))
    print(f'Max myopic bias: {max_bias:.6e} (sigma={\"uniform\" if np.all(sigma_test == sigma_test[0]) else \"nonuniform\"})')
    # argmax 是否不同
    myopic_best = int(np.argmax(myopic)) + 1
    ts_best = voi_depth_argmax(mu, sigma_test, dist_matrix, 0.05, 1.0, depth=2)
    print(f'Myopic best: {myopic_best}, 2-step best: {ts_best}, differ: {myopic_best != ts_best}')

# ── 2. 计时 ──
start = time.perf_counter()
for _ in range(10):
    two_step_voi(mu, sigma_nonuniform, dist_matrix, 0.05, 1.0)
elapsed_ms = (time.perf_counter() - start) / 10 * 1000
print(f'Two-step VOI avg time: {elapsed_ms:.1f}ms (limit: 100ms)')
assert elapsed_ms < 100, f'Too slow: {elapsed_ms:.1f}ms'

# ── 3. Cost sweep 单调性 ──
params = {
    'sigma_prior': 3.0, 'sigma_min_init': 0.05, 'alpha_obs_init': 1.0,
    'sigma_min_explore': 0.05, 'alpha_obs_explore': 1.0, 'mu_prior': 3.5,
    'beta_v': 0.5, 'beta_u': -1.0, 'beta_d': 0.1,
    'beta_side': 0.0, 'beta_switch': 0.0,
    'beta_class1': 0.0, 'beta_class2': 0.0, 'beta_class3': 0.0,
}
rewards = np.array([3,1,5,2,6,4,1,3,2,5,4,1,6,2], dtype=np.float64)
trial_configs = [{'node_rewards': rewards}]
costs = cost_sweep_configs()
steps_by_cost = []
for cost in costs:
    results = simulate_voi_batch(
        trial_configs, params, geom,
        cost_per_fixation=cost, stop_mode='voi', n_repeats=3, depth=1,
    )
    avg_s = np.mean([len(r['fixation_seq']) for r in results])
    steps_by_cost.append(avg_s)
    print(f'cost={cost:>8.3f}  avg_steps={avg_s:>5.1f}')

# 单调递减检查（允许相邻值相等）
for i in range(len(steps_by_cost) - 1):
    assert steps_by_cost[i] >= steps_by_cost[i+1] - 1e-10, \
        f'Non-monotone at cost[{i}]={costs[i]}: {steps_by_cost[i]} < {steps_by_cost[i+1]}'

print('All Phase 3 integration checks passed!')
"
```

## must_haves

- 全部测试绿色通行（`python -m unittest discover -s tests -p "test_*.py"`）
- myopic 偏差量化：2-step VOI - 1-step VOI 至少 1 个 > 0（ROADMAP 成功标准）
- cost sweep 输出 joblib 包含全部 9 个 cost 值结果（ROADMAP 成功标准）
- cost=0.0 步数最多、cost=1e6 步数=0、步数单调递减（ROADMAP 成功标准）
- 2-step VOI ≥ 1-step VOI 数学不变量成立
- depth=1 退化为 myopic 行为，输出与 Phase 2 完全一致
- STATE.md 更新为 Phase 3 完成
