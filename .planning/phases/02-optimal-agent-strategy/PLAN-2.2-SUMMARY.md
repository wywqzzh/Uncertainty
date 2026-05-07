---
phase: 02-optimal-agent-strategy
plan: 2.2
subsystem: [model, optimal-agent, simulation, voi]
tags: [numpy, bayesian, decision-theory, voi, simulation]

# Dependency graph
requires:
  - phase: 01-voi-closed-form
    provides: all_node_voi, voi_argmax, compute_posterior_sigma in model/voi.py
  - plan: 2.1
    provides: voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs in model/optimal.py
provides:
  - simulate_voi_trial: VOI agent 单试次仿真循环
  - simulate_voi_batch: VOI agent 批量仿真
  - model/optimal.py: 新增两个仿真函数
affects: [02-optimal-agent-strategy, 04-comparison-analysis]

# Tech tracking
tech-stack:
  added: []
patterns:
  - 与猴子模型 simulate_trial 返回 dict 格式对齐
  - 复用 init_belief + bayesian_update（无重实现）
  - 纯确定性仿真：同一输入必定产出同一输出
  - global_scaling 发 warning 但不报错

key-files:
  created: []
  modified: [model/optimal.py, model/__init__.py]

key-decisions:
  - "simulate_voi_trial 返回 10 个键: mu_traj, sigma_traj, mu_path_traj, sigma_path_traj, D_t_seq, voi_seq, fixation_seq, chosen_path, forced_stop, choice_probs (D-12)"
  - "cost=0.0 时纯信息驱动：VOI 停止检查仅在 max_voi=0 时返回 True，实际中 VOI 很少降至 0，导致 max_steps 兜底触发 forced_stop"
  - "batch 仿真保留 seed 参数以备未来随机组件，当前纯确定性"

requirements-completed: [SIM-01, SIM-02, SIM-03]

# Metrics
duration: 15min
completed: 2026-05-07
---

# Plan 2.2: 单试次与批量仿真 Summary

**VOI agent 完整仿真循环：从初始化到注视选择（VOI argmax）、停止判断（VOI/D_t/max_steps）、路径选择（argmax）的全链路实现**

## Performance

- **Duration:** 15 min
- **Started:** 2026-05-07T13:00:00Z
- **Completed:** 2026-05-07T13:15:00Z
- **Tasks:** 2
- **Files modified:** 2

## Accomplishments
- 实现 simulate_voi_trial: VOI agent 单试次仿真，完整循环 init_belief → voi_argmax 注视 → bayesian_update → 停止检查 → voi_choose_path
- 实现 simulate_voi_batch: VOI agent 批量仿真，纯确定性重复调用
- 输出 dict 包含 D-12 规定的全部 10 个字段，shape 正确
- 复用 core.bayesian_update 和 forward.init_belief，无重实现（SIM-03）

## Task Commits

Each task was committed atomically:

1. **Task T2.2.1: 实现 simulate_voi_trial 单试次仿真** - `6bf7ae8` (feat)
2. **Task T2.2.2: 实现 simulate_voi_batch 批量仿真** - `cf12676` (feat)

## Files Modified
- `model/optimal.py` - 新增: simulate_voi_trial（单试次仿真循环）+ simulate_voi_batch（批量仿真）
- `model/__init__.py` - 修改: 添加 simulate_voi_trial、simulate_voi_batch 导出

## Verification Results

| 验证项 | 结果 |
|--------|------|
| import 成功 | ✓ |
| 返回 dict 包含全部 10 个键 | ✓ |
| mu_traj.shape[1]==14, sigma_traj.shape[1]==14 | ✓ |
| mu_path_traj.shape[1]==8, sigma_path_traj.shape[1]==8 | ✓ |
| len(fixation_seq)+1 == len(D_t_seq) | ✓ |
| len(voi_seq) == len(D_t_seq) | ✓ |
| cost=0.0 时 VOI 停止检查不提前触发 | ✓ |
| cost=1e6 时 forced_stop=False（step 0 即停） | ✓ |
| stop_mode="voi" 和 "dt" 均可运行 | ✓ |
| 批量 n_repeats=100 < 5 秒（0.62s） | ✓ |
| 复用 init_belief + bayesian_update，无重实现 | ✓ |
| global_scaling 发 warning 但不报错 | ✓ |
| 猴子模型测试未受影响 | ✓ |

## Decisions Made
- **cost=0.0 边界行为**: VOI 停止检查仅在 max_voi==0.0 时返回 True。在实际参数下，VOI 很难降至精确 0（距离衰减机制保证总有微弱辐射增益），因此 cost=0.0 + 有限 max_steps 最终触发 force_stop。这是数学性质而非 bug。
- **simulate_voi_batch seed 参数**: 当前纯确定性实现中 seed 不影响输出，但保留参数接口与猴子模型一致，便于未来引入随机 tie-breaking。

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered

**cost=0.0 + max_steps=20 时 forced_stop=True**
- 与 PLAN 验收标准 "cost=0.0 时不提前停止" 表面上冲突
- 实际含义: "不在 VOI 停止检查处停止"（而非"最终不 forced_stop"）
- 验证确认: 所有步的 max_voi > 0，VOI 停止检查从未返回 True
- forced_stop=True 是因为 max_steps 限制，不是 VOI 停止触发的
- 在极大 max_steps（100步）下 VOI 仍降不到 0，属于距离衰减模型的数学性质

## Next Phase Readiness
- Plan 2.3（测试）可验证本计划的函数完整性和边界条件
- Plan 2.4 可依赖 simulate_voi_trial 和 simulate_voi_batch 进行对比分析

---
*Phase: 02-optimal-agent-strategy*
*Plan: 2.2*
*Completed: 2026-05-07*
