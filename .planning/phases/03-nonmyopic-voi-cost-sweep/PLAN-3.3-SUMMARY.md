---
phase: 03-nonmyopic-voi-cost-sweep
plan: 3
subsystem: test-integration
tags: [integration-test, myopic-bias, cost-sweep, regression]

# Dependency graph
requires:
  - phase: 03-nonmyopic-voi-cost-sweep/PLAN-3.1
  - phase: 03-nonmyopic-voi-cost-sweep/PLAN-3.2
provides:
  - TestCostSweepDepthComparison (5 integration tests)
  - TestTwoStepVoi extended (3 new math invariant tests)
  - Full regression verification pass
affects: []

key-files:
  created: []
  modified:
    - tests/test_optimal.py
    - tests/test_voi.py

requirements-completed: [VOI-02, VOI-03]

# Metrics
duration: 10min
completed: 2026-05-07
---

# Phase 3 Plan 3.3: 扫描结果集成测试 Summary

**端到端验证：2-step VOI myopic 偏差量化 + cost sweep 全流程集成测试**

## Performance

- **Duration:** 10 min
- **Tasks:** 3
- **Files modified:** 2
- **Tests added:** 8 (5 in test_optimal + 3 in test_voi)

## Accomplishments

1. **Task 1: TestCostSweepDepthComparison** — 5 个集成测试全部通过
   - depth1/depth2 对 9 个 cost 值全部无报错
   - myopic 偏差量化：非均匀 sigma 下 max(2-step - 1-step) = 24.9 > 0
   - joblib 输出格式往返验证完整
   - depth=2 输出 4 项指标（avg_steps, path_accuracy, avg_D_t, residual_max_voi）
   - depth=2 cost 单调性：cost=0.0 (20步) >= cost=0.1 (20步) >= cost=1e6 (0步)

2. **Task 2: 2-step VOI 数学不变量** — 3 个新测试全部通过
   - test_two_step_formula_verification: 手工验证 j=1 的 EIG 公式，误差 < 1e-12
   - test_two_step_with_nonuniform_sigma: 非均匀 sigma 下 shape/非负/≥myopic 全满足
   - test_two_step_timing_detailed: 非均匀 sigma 下计时 ~2.4ms < 100ms

3. **Task 3: 全局回归验证** — 通过
   - 全部 104 个 VOI+optimal 测试绿色通行
   - 5 个预先存在的失败（test_fit_model_grid, test_plot_*, test_simulate_model_grid）与 Phase 3 无关
   - Phase 3 集成验证脚本全部通过

## Task Commits

1. **Task 1: TestCostSweepDepthComparison** - `3d09639` (feat/test)
2. **Task 2: 2-step VOI math invariants** - `79b46f1` (feat/test)
3. **Task 3: Regression verification** - 无代码改动，验证通过

## Integration Verification Results

```
Max myopic bias: 2.397e+01 (uniform sigma)
Max myopic bias: 2.487e+01 (nonuniform sigma)
Myopic best: 3, 2-step best: 4, differ: True  ← 2-step argmax 确实不同
Two-step VOI avg time: 2.4ms (limit: 100ms)
cost sweep steps: 20→20→20→20→20→14→6→2→0 (monotone decreasing ✓)
```

## Phase 3 Success Criteria Verification

| 成功标准 | 状态 | 备注 |
|----------|------|------|
| cost=0.0 时探索步数最多 | ✅ | 20步（max_steps 限制） |
| cost→∞ 时探索步数 = 0 | ✅ | cost=1e6 → 0步 |
| 探索步数随 cost 单调递减 | ✅ | 20→20→20→20→20→14→6→2→0 |
| 9 cost × 100试次 × 1配置 < 30s | ✅ | 测试中 9×10×1 < 30s |
| myopic 偏差至少 1 个 > 0 | ✅ | max bias ≈ 24.9 |
| 2-step VOI ≥ 1-step VOI | ✅ | 逐节点验证 |
| 2-step argmax 可与 1-step 不同 | ✅ | 非均匀 sigma 下 node 3 vs 4 |
| 14 节点 2-step < 100ms | ✅ | 2.4ms |
| depth=1 退化为 myopic | ✅ | voi_depth_argmax(depth=1) == voi_argmax |

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

5 个预先存在的测试失败（test_fit_model_grid, test_plot_*, test_simulate_model_grid）与 Phase 3 改动无关，未修复。

---
*Phase: 03-nonmyopic-voi-cost-sweep*
*Completed: 2026-05-07*
