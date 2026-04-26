# Phase 2: validation-hardening - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-04-26
**Phase:** 2-validation-hardening
**Areas discussed:** 架构重构方案 (holistic refactoring)

---

## 重构力度

| Option | Description | Selected |
|--------|-------------|----------|
| 微调模块内部 | 保持 8 模块，仅内部整理 | |
| 重构模块边界 | 合并/拆分模块 | |
| 你先分析 | 首原则分析后提议方案 | ✓ |

**User's choice:** 先由代理做首原则分析，再提议方案
**Notes:** 用户强调该阶段不是"小修小补"，而是"整体架构重构"，追求高内聚低耦合。额外要求：只保留 batch 处理方式，不保留非 batch 多个循环的方式。

---

## 架构方案确认

| Option | Description | Selected |
|--------|-------------|----------|
| 同意此方案 | constants → loss 删除 → forward 清理 → batch 重整 → fit 修复 | ✓ |
| 需调整 | 大致同意但有点调整 | |
| 逐模块确认 | 每完成一个模块后确认 | |

**User's choice:** 同意此方案
**Notes:** 核心改动：新建 constants.py → 删除 loss.py → 修复 fit.py 循环导入 → batch.py 成为唯一 NLL 路径。移除 numpy 回退路径。保持 `__init__.py` 公开 API 不变。

---

## the agent's Discretion

- constants.py 的具体变量命名（遵循现有约定，如 `_NODE_COUNT`、`EXPLORE_FIXED_MU_PRIOR`）
- loss.py 6 个函数的移除方式（直接 delete 或先标记 deprecated）
- batch.py numpy fallback 函数的处理（是否保留一个兼容接口但内部路由到 numba）
- `__init__.py` 中 loss 函数重新路由的具体方式

## Deferred Ideas

None — discussion stayed within phase scope.