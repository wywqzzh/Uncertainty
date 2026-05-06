# Phase 1: VOI 闭式计算 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-06
**Phase:** 1-voi-closed-form
**Areas discussed:** VOI 度量定义, Numba JIT 加速, model_spec 传播, 函数返回值设计

---

## VOI 度量定义

| Option | Description | Selected |
|--------|-------------|----------|
| 微分熵减少 ΔH | 0.5 × Σ log(1 + σ²_obs/σ²)，纯代数公式，代码简洁 | ✓ |
| 互信息 MI | E_r[DKL(P(θ|r) ‖ P(θ))]，需采样+KL散度，代码更复杂 | |
| ΔH + 等价注释 | 用 ΔH 实现，docstring 标注与 MI 等价性 | ✓ |

**User's choice:** ΔH + docstring 标注等价性与 mask 扩展点
**Notes:** 用户提供了关键上下文——未来任务可能引入图像 mask 遮蔽，影响观测噪声。当前模型无 mask，ΔH 公式正确。未来 mask 扩展影响的是 σ²_obs 定义，不是 VOI 度量本身。

---

## Numba JIT 加速

| Option | Description | Selected |
|--------|-------------|----------|
| 纯 NumPy | NumPy 向量化 ≤ 50μs/次，代码简洁，有需要时再 Numba | ✓ |
| Numba JIT | ≤ 5μs/次，与 batch.py 风格一致，代码复杂 | |

**User's choice:** 纯 NumPy
**Notes:** myopic VOI 单步 O(14) 计算，NumPy 向量化足够快。批量仿真瓶颈待 Phase 2 验证后再优化。

---

## model_spec 传播

| Option | Description | Selected |
|--------|-------------|----------|
| 直接参数 | VOI 接受 (mu, sigma, dist_matrix, sigma_min, alpha_obs)，调用者负责提取 | ✓ |
| model_spec 版入 | VOI 接受 (mu, sigma, dist_matrix, explore_params, model_spec)，内部调用 _get_update_params | |

**User's choice:** 直接参数
**Notes:** 用户额外明确——最优 agent 全链路不考虑 global_scaling 模式。VOI 在 raw σ 空间计算，agent 只使用 raw/stepwise_zscore。

---

## 函数返回值设计

| Option | Description | Selected |
|--------|-------------|----------|
| 分离设计 | VOI 返回 float + 新增 compute_posterior_sigma() 辅助函数 | ✓ |
| 合并返回 | VOI 返回 (voi_value, sigma_new) 元组 | |
| 复用 bayesian_update | VOI 只返回 float，2-step 自己调用 bayesian_update | |

**User's choice:** 分离设计
**Notes:** `compute_posterior_sigma()` 提供干净的辅助接口，避免 2-step 前瞻重复计算 obs_noise_sq，同时保持 VOI 函数职责单一。

---

## Claude's Discretion

- `compute_posterior_sigma` 是否同时返回更新后 μ，留给规划器决定
- 输入校验具体实现风格与 utils.py 对齐

## Deferred Ideas

None — 讨论保持在 Phase 1 范围内
