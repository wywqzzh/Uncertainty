---
phase: 01-voi-closed-form
plan: 1.3
subsystem: testing
tags: [unittest, numerical-integration, voi, bayesian, gauss-hermite]

# Dependency graph
requires:
  - phase: 01-voi-closed-form
    provides: Plan 1.1+1.2 实现的 VOI 四个核心函数（compute_posterior_sigma, single_node_voi, all_node_voi, voi_argmax）
provides:
  - 完整 VOI 单元测试套件（5 类 24 测试）
  - 闭式 VOI vs 高斯-厄米特数值积分交叉验证
  - 发现并修复 VOI 公式 ratio 方向 bug
affects: [P1, P2, P3]

# Tech tracking
tech-stack:
  added: []
patterns:
  - "per-node Gauss-Hermite integration: 对 14 个节点独立在先验预测分布上做 1D GH 积分"
  - "ratio方向修正: σ²_prior/σ²_obs（先验/观测噪声），与 MI = H(θ)-H(θ|r) 一致"
  - "skip阈值调整: ratio < 1e-10 跳过（对应 σ_obs >> σ_prior），clip 下限同步"

key-files:
  created:
    - tests/test_voi.py
  modified:
    - model/voi.py

key-decisions:
  - "VOI ratio 方向从 σ²_obs/σ²_prior 修正为 σ²_prior/σ²_obs：Plan 中的公式有误，MI = 0.5*Σlog(1+σ²_prior/σ²_obs)"
  - "高斯-厄米特验证方法：对每个被观测节点 i 独立在先验预测分布 N(μ_i, σ²_i+σ²_obs_i) 上做 1D 数值积分"
  - "skip/clip 下限从 1e-6 改为 1e-10：减少截断误差（~7e-7 → ~4e-11）"
  - "sigma_sq clip 下限从 1e-16 放宽到 1e-300：极小 σ 下 ratio 计算正确"

requirements-completed: [VOI-01]

# Metrics
duration: 45min
completed: 2026-05-07
---

# Phase 1 Plan 1.3: 单元测试 tests/test_voi.py Summary

**为 model/voi.py 全部 4 个公开函数编写全面单元测试，发现并修复 VOI 公式 ratio 方向 bug**

## Performance

- **Duration:** 45 min
- **Started:** 2026-05-07
- **Completed:** 2026-05-07
- **Tasks:** 5 (含 bug 修复)
- **Files created:** 1
- **Files modified:** 1

## Accomplishments

- 创建 tests/test_voi.py：5 个测试类、24 个测试方法覆盖全部 4 个公开函数
- **发现并修复 VOI 公式 ratio 方向 bug**：原实现 ratio = σ²_obs/σ²_prior 产生错误结果（11.17 vs 正确 23.54），修正为 ratio = σ²_prior/σ²_obs 与 MI = H(θ)-H(θ|r) 数学推导一致
- 闭式 VOI vs 30 点高斯-厄米特数值积分最大相对误差 < 1e-8（实际 ~1e-16 机器精度）
- skip/clip 下限从 1e-6 调整到 1e-10，减少截断误差约 4 个量级
- sigma_sq clip 下限从 1e-16 放宽到 1e-300，极小 σ 参数下 ratio 计算正确
- 全部 24 个测试通过，核心套件 107 个测试无回归

## Bug Discovery and Fix

### 问题描述

Plan 和原实现中 VOI 公式写为 ΔH_j = 0.5*Σ_i log(1 + σ²_obs/σ²_prior)，但正确的互信息推导结果为 MI = 0.5*Σ_i log(1 + σ²_prior/σ²_obs)。

ratio 方向反了！在标准参数下（σ=3, σ_min=0.05, α=1.0）原实现给出 VOI≈11.17，修正后 VOI≈23.54。这导致"已注视节点 VOI 最低"等性质在原实现中不成立（测试全部失败），修正后成立。

### 修复内容

1. ratio 计算：`ratio = noise_sq / sigma_sq` → `ratio = sigma_sq / noise_sq`
2. skip_mask 逻辑：`ratio > 1e6` → `ratio < 1e-10`（σ_obs >> σ_prior → IG ≈ 0）
3. clip 范围：`[0.0, 1e6]` → `[1e-10, 1e6]`
4. sigma_sq clip：`1e-16` → `1e-300`

## Task Commits

1. **fix(model/voi): 修正 VOI 计算 ratio 方向和 clip 阈值** - `91cad55`
2. **feat(tests): 添加 VOI 模块全面单元测试 tests/test_voi.py** - `cd86ade`

## Files Created/Modified

- `tests/test_voi.py` - 5 测试类 24 测试方法（新增 697 行）
- `model/voi.py` - ratio 方向修正 + clip 阈值调整 + sigma_sq 下限放宽

## Test Coverage

| 测试类 | 测试数 | 核心验证 |
|--------|--------|---------|
| TestMyopicVOI | 4 | 正值性、GH 数值积分、距离单调性、极小 σ VOI≈0 |
| TestAllNodeVOI | 6 | shape/dtype、非负性、与 single 一致性、argmax |
| TestVoiNumerics | 6 | NaN/Inf 防护、σ 不变量、等距对称、自注视最低 |
| TestVoiUpdateModes | 4 | 3 种 update_mode 参数提取、init 参数隔离 |
| TestComputePosteriorSigma | 4 | shape、与 bayesian_update 一致、严格递减、手工案例 |

## Decisions Made

- 数值积分方法改为 per-node 独立 1D GH 积分（在先验预测分布上），而非 14 维 joint 观测积分
- GH 求积点从 Plan 建议的 20 点增至 30 点（20 点对 j=7 精度 ~3e-8 超 1e-8 阈值）
- 自注视节点 VOI 最低的断言在修复 ratio 方向后恢复有效

## Deviations from Plan

1. **Plan 中 VOI 公式 ratio 方向有误**：ΔH = 0.5*Σ log(1 + σ²_obs/σ²_prior) 应为 0.5*Σ log(1 + σ²_prior/σ²_obs)。已修正。
2. **数值积分方法变更**：Plan 建议在注视节点 j 的先验上做 1D 积分，但 bayesian_update 的 14 维联合观测语义使此方法不正确。改为对每个被观测节点 i 在先验预测分布上独立积分，精度达机器精度。

## Issues Encountered

- VOI 公式 ratio 方向 bug 是测试驱动的发现：原始数值积分失败揭示了公式错误
- 1e-6 clip 阈值对 j=7 引入 ~7e-7 截断误差（超过测试容差 1e-8），需降至 1e-10

## User Setup Required

None - 无外部服务配置需求

## Next Phase Readiness

- VOI 模块数学正确性经数值积分独立验证，ready for Phase 2（最优 Agent 策略与仿真）
- 所有极端参数组合（σ=1e-10, σ=1e6, α_obs=0.5）下无 NaN/Inf
- 核心 unittest 全部通过（test_model: 15/15, test_core_math: 48/48, test_voi: 24/24）

---
*Phase: 01-voi-closed-form*
*Completed: 2026-05-07*
