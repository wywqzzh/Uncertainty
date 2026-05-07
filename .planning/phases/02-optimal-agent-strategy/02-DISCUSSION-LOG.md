# Phase 2: 最优 Agent 策略与仿真 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-07
**Phase:** 2-optimal-agent-strategy
**Areas discussed:** 停止策略配置, 仿真函数参数接口, 选择概率构造, 输出格式与数据交换

---

## 停止策略配置

| Option | Description | Selected |
|--------|-------------|----------|
| 参数切换 | stop_mode="voi" or "dt"，仿真循环只调用指定的检查函数 | ✓ |
| OR 逻辑组合 | 两种检查同时运行，任一满足即停 | |
| 只做 VOI 停止 | D_t 停止以后再加 | |

**User's choice:** 参数切换
**Notes:** 简单明确，与 ROADMAP 一致。

### cost_per_fixation 默认值

| Option | Description | Selected |
|--------|-------------|----------|
| 无默认值，必传 | 强制用户思考此参数 | |
| 占位符 0.1 | docstring 标注实际值由 Phase 3 成本扫描确定 | ✓ |
| 默认 0.0 + max_steps | 纯信息驱动，max_steps 兜底 | |

**User's choice:** 占位符默认值 0.1
**Notes:** 用户强调 cost=0.0 会导致看所有点，不是合理的最优策略。cost 需要设定但不确定如何确定，Phase 3 的成本扫描是确定方式。

---

## 仿真函数参数接口

| Option | Description | Selected |
|--------|-------------|----------|
| explore_params dict | 接受 dict + model_spec，内部提取参数，与猴子接口一致 | ✓ |
| 拆开参数 | 直接传 sigma_min/alpha_obs/sigma_prior，与 VOI 函数一致 | |

**User's choice:** explore_params dict
**Notes:** 调用方式与猴子模型一致，便于对比。内部提取后传 VOI 函数保持两层接口一致。

---

## 选择概率构造

| Option | Description | Selected |
|--------|-------------|----------|
| β × raw μ_p softmax | S_p = β×μ_p, P=softmax(S_p)，不用 z-score/β_u | ✓ |
| 完全对齐猴子 choice | z-score + β_v + β_u，最精确但引入拟合参数 | |
| 只做 argmax | 不实现 voi_path_probs | |

**User's choice:** β × raw μ_p softmax
**Notes:** beta_choice_v 作为 temperature，1.0=标准 softmax。不用 z-score 归一化，不用 β_u。

---

## 输出格式与数据交换

| Option | Description | Selected |
|--------|-------------|----------|
| 对齐猴子格式 | belief_traj 结构 + 最优 agent 特有字段 | ✓ |
| 最简洁输出 | 只返回 fixation_seq/chosen_path/n_steps | |

**User's choice:** 对齐猴子格式
**Notes:** Phase 4 对比分析可复用同一套读取代码。

---

## Claude's Discretion

- simulate_voi_batch 的 seed 管理策略
- voi_stop_check / dt_stop_check 的放置位置
- 输入校验细节

## Deferred Ideas

None — 讨论保持在 Phase 2 范围内
