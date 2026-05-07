# Phase 5: 猴子模型仿真验证 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-07
**Phase:** 5-monkey-simulation-validation
**Areas discussed:** 脚本输入接口, model_spec 笛卡尔积细节, 破坏性对照设计, 项目状态确认

---

## 脚本输入接口

| Option | Description | Selected |
|--------|-------------|----------|
| --fit-path 统一 | 与 Phase 4 一致，从拟合 joblib 加载 | ✓ |
| 分离参数输入 | --fit-path + --data-path + --model-spec | |

**User's choice:** --fit-path 统一

---

## model_spec 笛卡尔积细节

| Option | Description | Selected |
|--------|-------------|----------|
| 4 个实用子集 | all/none/side/side_switch | ✓ (with CLI) |
| 全部 8 子集 | 完整组合 3×3×8=72 | |

**User's choice:** 4 个子集，但通过 CLI 可选
**Notes:** 用户强调 global_scaling 不合理默认不选，偏置只关心 all/none。接口保留扩展性。

---

## 破坏性对照设计

| Option | Description | Selected |
|--------|-------------|----------|
| 3 组系统打乱 | σ_min×10, β_v 符号反转, 全参数随机 | ✓ |
| 单一打乱 | 只打乱一个参数 | |

**User's choice:** 3 组系统打乱

---

## 项目状态确认

**User question:** "当前是否还处于 v1 设计最优 agent 的阶段？"
**Answer:** v1 已完成 (13/13)。Phase 5 属于 v2（仿真验证管道），独立于 v1。

**User request:** 写一份最优 agent 的方法文档
**Action:** 已创建 `docs/optimal_agent_method.md` (595 行)

---

## Claude's Discretion

- 随机重采样范围
- 破坏性对照脚本内置 vs 独立
- 性能约束实现

## Deferred Ideas

None — 讨论保持在 Phase 5 范围内
