# Phase 1: critical-fixes - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-04-26
**Phase:** 1-critical-fixes
**Areas discussed:** mu_prior 修复策略, reference/ 目录处置, 脚本命名约定, 已完成状态确认

---

## mu_prior 修复策略

| Option | Description | Selected |
|--------|-------------|----------|
| 固定为 3.5 | 模拟和拟合都使用 3.5，最小改动 | ✓ |
| 固定为 0.0 | 模拟和拟合都使用 0.0，代表零知识先验 | |
| 参数化 | mu_prior 加入优化向量，可估计 | |

**User's choice:** 固定为 3.5（推荐）
**Notes:** 用户选择了最小改动方案。3.5 接近节点奖励均值，物理意义是"探索前认为所有节点价值约 3.5"。参数化方案会增加参数维度，加剧已有的可识别性问题（sigma_prior/sigma_min_init 混淆）。

---

## reference/ 目录处置

**Not discussed in depth — pre-assessed.**
D-07: 删除 `reference/` 目录，其中包含过时的 model/ 和 scripts/ 副本。活跃实现在根目录。

---

## 脚本命名约定

**Not discussed in depth — pre-assessed.**
D-06: 统一为 `{stage}.{sub}.py` 模式。当前 `3.6plot_simulation_combined_diagnostics.py` 缺少分隔点号。

---

## 已完成状态确认

**Not discussed in depth — pre-assessed.**
D-05: git commit `e9ff945` 已合并三个拟合脚本变体。执行阶段需验证无残留变体。

---

## the agent's Discretion

- mu_prior 的 import 方式（从 batch.py 直接导入 vs 硬编码加注释）
- 脚本重命名的具体模式（只要遵循 {stage}.{sub}.py 即可）
- 删除 reference/ 的 git 命令选择

## Deferred Ideas

None — discussion stayed within phase scope.