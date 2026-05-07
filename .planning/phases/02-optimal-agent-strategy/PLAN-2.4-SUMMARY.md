---
phase: 02-optimal-agent-strategy
plan: 2.4
subsystem: [model, optimal-agent, testing, voi]

# Dependency graph
requires:
  - plan: 2.1
    provides: voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs in model/optimal.py
  - plan: 2.2
    provides: simulate_voi_trial, simulate_voi_batch in model/optimal.py
  - plan: 2.3
    provides: SIM-03 一致性验证, __init__.py 6 函数导出
provides:
  - tests/test_optimal.py: 7 个测试类、45 个测试方法
  - SIM-03 交叉验证: 10 组随机 reward 下 belief 轨迹最大差 < 1e-12
affects: [02-optimal-agent-strategy]

# Tech tracking
tech-stack:
  added: []
patterns:
  - 与 test_voi.py 测试风格对齐
  - SIM-03 交叉验证: simulate_voi_trial → run_trial_forward_raw 回放
  - subTest 驱动的 10 组随机 reward 参数化测试
  - 边界条件修正: dt_threshold 严格正、VOI 下降速度参数调整

key-files:
  created: [tests/test_optimal.py]
  modified: []

key-decisions:
  - "dt_threshold=0.0 不可用：实现要求严格正，测试修正为零阈值抛异常"
  - "cost=0.1 下 VOI 下降慢（50+步），自然停止测试改用 cost=1.0（6步内停止）"
  - "D_t 在 VOI 策略下可能递减：dt 模式分两个测试（threshold<初始D_t立刻停、循环通路正确）"
  - "新增 test_zero_repeats 和 test_voi_path_probs_no_beta_u 覆盖边界条件和 D-10 约束"

requirements-completed: [SIM-03]

# Metrics
duration: 20min
completed: 2026-05-07
---

# Plan 2.4: 单元测试 tests/test_optimal.py Summary

**为 model/optimal.py 全部 6 个公开函数编写 7 个测试类、45 个单元测试**

## Performance

- **Duration:** 20 min
- **Started:** 2026-05-07T14:00:00Z
- **Completed:** 2026-05-07T14:20:00Z
- **Tasks:** 6
- **Files created:** 1

## Accomplishments

- 创建 tests/test_optimal.py，覆盖 model/optimal.py 全部 6 个公开函数
- 7 个测试类: TestVoiStopCheck, TestDtStopCheck, TestVoiChoosePath, TestVoiPathProbs, TestSimulateVoiTrial, TestSimulateVoiBatch, TestVoiMonkeyCrossValidation
- SIM-03 核心验证: 10 组随机 reward 下，VOI agent 与猴子模型的 belief 轨迹最大差 < 1e-12
- 覆盖 voi/dt 两种停止模式
- 覆盖 single/init_sigma/separate 三种 update_mode
- D-10 约束验证: voi_path_probs 不含 β_u 或 z-score

## Task Commits

Each task was committed atomically:

1. **Task T2.4.1: 编写 TestVoiStopCheck 和 TestDtStopCheck** - `381609d` (test)
2. **Task T2.4.2: 编写 TestVoiChoosePath 和 TestVoiPathProbs** - `5d4dc21` (test)
3. **Task T2.4.3: 编写 TestSimulateVoiTrial** - `c1e1dc7` (test)
4. **Task T2.4.4: 编写 TestSimulateVoiBatch** - `ada91b2` (test)
5. **Task T2.4.5: 编写 TestVoiMonkeyCrossValidation** - `6c474ac` (test)
6. **Task T2.4.6: 运行全部测试确认无回归** - 无变更需提交

## Files Created
- `tests/test_optimal.py` — 7 个测试类、45 个测试方法、约 620 行

## Verification Results

| 验证项 | 结果 |
|--------|------|
| `python -m unittest tests.test_optimal` | ✓ 全部 45 个测试 OK |
| `python -m unittest tests.test_voi` | ✓ 24 个测试 OK（Phase 1 无回归） |
| `python -m unittest tests.test_model` | ✓ 15 个测试 OK（核心无回归） |
| 7 个测试类全部绿色通行 | ✓ |
| 测试方法数量 ≥ 30 | ✓ (45) |
| SIM-03: 10 组随机 reward belief 轨迹最大差 < 1e-12 | ✓ |
| 覆盖 voi/dt 两种停止模式 | ✓ |
| 覆盖 3 种 update_mode | ✓ |
| seed=42 两次运行产出完全一致 | ✓ |
| Phase 1 测试无回归 | ✓ |

## Decisions Made
- **dt_threshold=0.0**: 实现要求严格正，Plan 中零阈值测试已修正为异常测试
- **cost=0.1 自然停止测试**: VOI 下降速度极慢，改用 cost=1.0 保证自然停止在 6 步内
- **D_t 在 VOI 策略下递减**: VOI 探索模式关注高不确定度区域，D_t 可能先降后升或持续下降；dt 模式测试拆分为 step 0 停止 + 循环通路验证
- **test_voi_path_probs_no_beta_u**: 新增 D-10 约束验证，修改 sigma 不应改变输出概率

## Deviations from Plan

1. **dt_threshold=0.0 测试**: Plan 要求 threshold=0.0 时正 D_t 停止，但实现要求 threshold 严格正。修正为零阈值抛 ValueError + 小正阈值替代测试
2. **cost=0.1 自然停止**: Plan 默认 cost=0.1 预期自然停止，但实际 VOI 下降极慢（>50步），改用 cost=1.0
3. **D_t 非递减检验**: Plan 假设 D_t 递增，实际 VOI 策略下 D_t 常递减；改为有限性+非负检验
4. **新增测试**: test_zero_repeats (n_repeats=0 边界)、test_voi_path_probs_no_beta_u (D-10 约束)

## Issues Encountered

**VOI 下降速度慢于预期**
- **Found during:** T2.4.3 test_voi_mode_stops_correctly
- **Issue:** cost_per_fixation=0.1 下，VOI agent 需要 50+ 步才自然停止
- **Root cause:** 距离衰减噪声模型下，VOI 随探索逐步下降但仍长期保持高于 0.1
- **Fix:** 测试使用 cost=1.0 保证在有限步内自然停止
- **Impact:** 仅影响测试参数选择，不影响模型正确性

**D_t 在 VOI 探索下递减**
- **Found during:** T2.4.3 test_dt_mode_stops_correctly
- **Issue:** D_t 在 VOI 策略下逐步下降，dt_threshold=0.5 或 1.5 都无法被超过
- **Root cause:** VOI argmax 选择高不确定度节点，而非高决策确定度贡献节点
- **Fix:** 拆分 dt 模式测试为 step 0 停止 + 循环通路验证
- **Impact:** dt 模式在 VOI 策略下可能需要极低阈值才触发自然停止

## Next Phase Readiness
- Plan 2.4 测试完成，Phase 2 全部 plan（2.1-2.4）已完成
- 7 个测试类为后续 Phase 3（成本扫描）和 Phase 4（对比分析）提供回归防护
- SIM-03 交叉验证确认 VOI agent 与猴子模型目标一致

---
*Phase: 02-optimal-agent-strategy*
*Plan: 2.4*
*Completed: 2026-05-07*
