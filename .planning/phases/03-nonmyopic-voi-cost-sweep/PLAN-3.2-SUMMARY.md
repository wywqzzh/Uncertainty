---
phase: 03-nonmyopic-voi-cost-sweep
plan: 2
subsystem: model-analysis
tags: [voi, cost-sweep, parameterization, simulation]

# Dependency graph
requires:
  - phase: 02-optimal-agent-strategy
    provides: simulate_voi_trial, simulate_voi_batch, voi_depth_argmax
provides:
  - cost_sweep_configs() function returning 9 cost values
  - scripts/3.cost_sweep.py CLI for cost × depth sweep
  - 4-metric output format (avg_steps, path_accuracy, avg_D_t, residual_max_voi)
affects: [04-comparative-analysis]

# Tech tracking
tech-stack:
  added: []
  patterns: [cost-parameterization-sweep, joblib-output-format]

key-files:
  created:
    - scripts/3.cost_sweep.py
  modified:
    - model/voi.py
    - model/__init__.py
    - tests/test_voi.py
    - tests/test_optimal.py

key-decisions:
  - "1e6 replaces infinity for cost upper bound (JSON-serializable, far exceeds typical VOI range)"
  - "9 cost values on log-like scale: [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6]"
  - "Same sweep script supports both depth=1 (myopic) and depth=2 (2-step lookahead) via --depth flag"

patterns-established:
  - "Cost sweep pattern: cost_sweep_configs() → loop over costs → simulate_voi_batch → compute_sweep_metrics"
  - "Joblib output dict: results_by_cost keyed by cost string, metadata includes depth/n_repeats/seed"

requirements-completed: [VOI-03]

# Metrics
duration: 15min
completed: 2026-05-07
---

# Phase 3 Plan 3.2: 成本参数扫描框架 Summary

**cost_sweep_configs 9 值参数化 + cost × depth 扫描脚本 + 4 项输出指标**

## Performance

- **Duration:** 15 min
- **Started:** 2026-05-07T01:35:00Z
- **Completed:** 2026-05-07T01:51:08Z
- **Tasks:** 4
- **Files modified:** 5

## Accomplishments
- Implemented cost_sweep_configs() returning 9 cost values per D-06
- Created scripts/3.cost_sweep.py with full CLI (--depth, --joblib-path, --n-repeats, --reward-config)
- 4 output metrics (avg_steps, path_accuracy, avg_D_t, residual_max_voi) verified with real simulation
- Verified cost monotonicity: exploration steps decrease as cost increases (20→14→6→2→0)

## Task Commits

Each task was committed atomically:

1. **Task 1+2: cost_sweep_configs function + __init__.py export** - `e75f05c` (feat)
2. **Task 3: cost sweep script** - `a274d83` (feat)
3. **Task 4: unit and integration tests** - `6eb5d14` (test)

**Plan metadata:** no separate metadata commit

## Files Created/Modified
- `model/voi.py` - Added cost_sweep_configs() function (9 cost values per D-06)
- `model/__init__.py` - Export cost_sweep_configs in import and __all__
- `scripts/3.cost_sweep.py` - New CLI script for cost × depth sweep simulation
- `tests/test_voi.py` - Added TestCostSweepConfigs (5 tests)
- `tests/test_optimal.py` - Added TestCostSweepIntegration (6 tests)

## Decisions Made
- 1e6 replaces ∞ for cost upper bound: JSON-serializable and far exceeds typical VOI range (~0.01-10)
- Dense sampling in 0.001-1.0 range where VOI-agent stopping is most cost-sensitive
- Default reward generation: 100 random configs in [1, 6] when joblib lacks trials
- joblib output preserves all_results for downstream Phase 4 analysis

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Cost sweep framework complete, ready for Phase 4 comparative analysis
- All 96 tests pass (39 in test_voi + 57 in test_optimal)
- cost=0.0 → max exploration, cost=1e6 → 0 steps, monotone decreasing verified
- Both depth=1 and depth=2 sweep modes functional

---
*Phase: 03-nonmyopic-voi-cost-sweep*
*Completed: 2026-05-07*
