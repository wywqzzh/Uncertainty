---
phase: 01-voi-closed-form
plan: 1.2
subsystem: core-math
tags: [numpy, numerical-stability, voi, bayesian]

# Dependency graph
requires:
  - phase: 01-voi-closed-form
    provides: Plan 1.1 实现的 VOI 四个核心函数（compute_posterior_sigma, single_node_voi, all_node_voi, voi_argmax）
provides:
  - 数值稳定性加固后的 VOI 模块（极小/极大 σ、高 α_obs 下无 NaN/Inf）
  - np.log1p 替代 safe_log(1+x) 的精度优化
  - 1/σ² 精度下溢保护和 EPS 裁剪
  - 完整输入校验（对齐 core.py 风格）
affects: [P2, P3]

# Tech tracking
tech-stack:
  added: []
patterns:
  - "precision underflow guard: np.where(σ² < 1e-100, 0.0, 1/σ²)"
  - "np.log1p with clip: np.log1p(np.clip(ratio, 0.0, 1e6))"
  - "result non-negative guard: np.clip(sum, 0.0, None)"

key-files:
  created: []
  modified:
    - model/voi.py

key-decisions:
  - "σ² < 1e-100 时精度设为 0：σ=1e-5 先验极确信，观测无影响，安全近似"
  - "σ_new ≥ EPS (1e-12) 与 core.py bayesian_update 一致，防止 log(σ)→-inf"
  - "np.log1p 替代 safe_log(1+x)：对 ratio < 1e6 精度更高，1e6 上限与 skip_mask 阈值一致"
  - "voi_argmax 不重复输入校验：由 all_node_voi 内部统一校验"

requirements-completed: [VOI-01]

# Metrics
duration: 28min
completed: 2026-05-06
---

# Phase 1 Plan 1.2: 数值稳定性与边界条件处理 Summary

**加固 VOI 模块极端参数下的数值稳定性：1/σ² 下溢保护、np.log1p 精度优化、EPS 裁剪对齐、完整输入校验**

## Performance

- **Duration:** 28 min
- **Started:** 2026-05-06T15:09:03Z
- **Completed:** 2026-05-06T15:36:56Z
- **Tasks:** 4
- **Files modified:** 1

## Accomplishments
- compute_posterior_sigma 在极端 σ (1e-10, 1e6) 下无 NaN/Inf，精度下溢保护 σ²<1e-100→0
- single_node_voi 和 all_node_voi 用 np.log1p(np.clip(ratio, 0.0, 1e6)) 替代 safe_log(1+x)，小 ratio 精度提升
- all_node_voi 结果保证非负（np.clip 防御浮点舍入）
- σ_new 裁剪到 ≥ EPS (1e-12)，与 core.py bayesian_update 一致
- 输入校验覆盖全部参数，错误消息格式与 core.py 对齐；废弃 import 清理

## Task Commits

Each task was committed atomically:

1. **Task 1: 强化 compute_posterior_sigma 的数值保护** - `4087d1b` (fix)
2. **Task 2: 强化 single_node_voi 的 log 空间计算** - `82644b9` (fix)
3. **Task 3: 强化 all_node_voi 的向量化数值保护** - `47eae7c` (fix)
4. **Task 4: 完善输入校验** - `95111f7` (fix)

## Files Created/Modified
- `model/voi.py` - 四个核心 VOI 函数的数值稳定性加固和输入校验完善

## Decisions Made
- σ² < 1e-100 时精度设为 0：σ=1e-5 对应先验极确信，观测精度贡献可忽略，安全近似
- σ_new ≥ EPS (1e-12)：与 core.py bayesian_update 的 1e-16 上调到 1e-12，因为下游 log(σ) 在 σ=1e-16 时产生 -36.8，接近 float64 精度极限
- np.log1p 的 clip 上限 1e6 与 skip_mask 阈值一致：大于 1e6 的 ratio 已被 skip，clip 上限确保 log1p 内部不会溢出
- voi_argmax 不重复校验：由 all_node_voi 统一校验，避免冗余

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- VOI 模块数值稳定性完整，ready for Plan 1.3（如有）或进入 Phase 2（最优 Agent 策略与仿真）
- 所有极端参数组合（σ=1e-10, σ=1e6, α_obs=0.5, σ_min=1e-8）下无 NaN/Inf
- 核心 unittest 全部通过（test_model: 15/15 OK, test_core_math: 48/48 OK）

---
*Phase: 01-voi-closed-form*
*Completed: 2026-05-06*
