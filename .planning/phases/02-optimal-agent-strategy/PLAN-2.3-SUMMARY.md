---
phase: 02-optimal-agent-strategy
plan: 2.3
subsystem: [model, optimal-agent, simulation, voi]
tags: [verification, exports, consistency]

# Dependency graph
requires:
  - plan: 2.2
    provides: simulate_voi_trial, simulate_voi_batch in model/optimal.py
provides:
  - SIM-03 一致性验证确认
  - __init__.py 6 函数导出确认
  - __all__ 字母排序修复
affects: [02-optimal-agent-strategy, 04-comparison-analysis]

# Tech tracking
tech-stack:
  added: []
patterns:
  - 交叉验证: optimal.py 核心函数全部来自共享模块，无本地重实现
  - __all__ 字母排序约定

key-files:
  created: []
  modified: [model/optimal.py, model/__init__.py]

key-decisions:
  - "SIM-03 验证结果: bayesian_update/init_belief/get_update_params 来自共享模块，无事"
  - "obs_noise_sq 由 voi.py 间接调用，optimal.py 不直接导入或重实现"
  - "__all__ 排序修复: LEGAL_PATHS 与 LEFT_NODE_IDS 互换位置"

requirements-completed: [SIM-03]

# Metrics
duration: 5min
completed: 2026-05-07
---

# Plan 2.3: 共享核心验证与 __init__.py 导出 Summary

**交叉确认 optimal.py 核心函数来自共享模块（无重实现），修复 __all__ 排序，验证 6 个公开函数导出**

## Performance

- **Duration:** 5 min
- **Started:** 2026-05-07T13:15:00Z
- **Completed:** 2026-05-07T13:20:00Z
- **Tasks:** 2
- **Files modified:** 2

## Accomplishments
- T2.3.1: 确认 optimal.py 中 bayesian_update、init_belief、get_update_params 来自共享模块（core.py / forward.py），obs_noise_sq 由 voi.py 间接调用，无本地重实现
- T2.3.2: 确认 __init__.py 正确导出 6 个 optimal 模块公开函数，修复 __all__ 字母排序

## Task Commits

Each task was committed atomically:

1. **Task T2.3.1: 交叉验证 VOI agent 与猴子模型的 belief 轨迹一致性** - `0fb3372` (docs)
2. **Task T2.3.2: 更新 __init__.py 添加 optimal 模块导出** - `c86580e` (fix)

## Files Modified
- `model/optimal.py` - 添加 SIM-03 一致性验证注释（依赖来源声明）
- `model/__init__.py` - 修复 __all__ 排序（LEGAL_PATHS / LEFT_NODE_IDS 互换）

## Verification Results

| 验证项 | 结果 |
|--------|------|
| `grep "from .core import" model/optimal.py` 含 `bayesian_update` | ✓ |
| `grep "from .forward import" model/optimal.py` 含 `init_belief`, `get_update_params` | ✓ |
| `grep "from .voi import" model/optimal.py` 含 `all_node_voi`, `voi_argmax` | ✓ |
| `grep -c "def bayesian_update" model/optimal.py` → 0 | ✓ |
| `grep -c "def obs_noise_sq" model/optimal.py` → 0 | ✓ |
| `from model import voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs, simulate_voi_trial, simulate_voi_batch` | ✓ |
| `simulate_voi_trial.__module__` 输出 `model.optimal` | ✓ |
| `__all__` 列表按字母排序 | ✓ |
| 6 个函数全部在 `__all__` 中 | ✓ |
| 现有测试无新增失败 | ✓ |

## Decisions Made
- **SIM-03 一致性验证方式**: 通过 import 来源追踪 + `def` 定义计数双验证，确认无重实现
- **__all__ 排序修复**: 仅交换 LEGAL_PATHS 和 LEFT_NODE_IDS 的位置，最小改动

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

**__all__ 字母排序偏差**
- **Found during:** T2.3.2 验证
- **Issue:** `LEGAL_PATHS` 排在 `LEFT_NODE_IDS` 前面，但字母序 `LEFT` < `LEGA`（`F` < `G`）
- **Fix:** 交换两者位置
- **Impact:** 无功能影响，仅文档约定

## Next Phase Readiness
- Plan 2.4（测试）可基于已确认的共享模块依赖设计信念轨迹一致性测试
- 6 个公开函数已可从 `model` 包直接导入，测试代码可直接使用

---
*Phase: 02-optimal-agent-strategy*
*Plan: 2.3*
*Completed: 2026-05-07*
