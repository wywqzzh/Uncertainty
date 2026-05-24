# Phase 1: critical-fixes - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-04-26
**Phase:** 1-critical-fixes
**Areas discussed:** mu_prior 修复策略, 脚本合并与命名约定, reference/ 目录处置, Git 清理与未追踪文件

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

## 脚本合并与命名约定

| Option | Description | Selected |
|--------|-------------|----------|
| 统一为 {stage}.{sub}.py | 修复 `3.6plot` 缺失点号，统一模式 | ✓ |
| 最小改动 | 仅修复点号 | |

**User's choice:** 统一为 {stage}.{sub}.py 模式
**Notes:** 三个旧拟合脚本变体 (2.0/2.1/2.2) 已在 commit `e9ff945` 中删除，只需修复 `3.6plot_simulation_combined_diagnostics.py` → `3.6.plot_...py`

---

## reference/ 目录处置

| Option | Description | Selected |
|--------|-------------|----------|
| 直接删除 | git rm -r reference/ | |
| 归档到独立目录 | 移出项目目录保留参考 | ✓ |
| 保留不删 | 标记 deprecated | |

**User's choice:** 归档到项目外 `~/archives/uncertainty_ref/`
**Notes:** 所有 9 个 .py 文件与 model/ 活跃版本有差异，确认过时

---

## Git 清理与未追踪文件

| Option | Description | Selected |
|--------|-------------|----------|
| 清理所有旧产物 | 删除 figs_bak/、simulation_figs/、scripts/__pycache__/ | |
| 仅更新 .gitignore | 添加规则但不删除本地文件 | ✓ |
| 暂不处理 | | |

**User's choice:** 仅更新 .gitignore
**Notes:** 所有新脚本和测试已追踪。本地旧产物（figs_bak/*.png 等）保留在磁盘上，仅通过 .gitignore 排除。__pycache__/ 已有规则覆盖。

---

## the agent's Discretion

- mu_prior 的 import 方式（从 batch.py 直接导入 vs 硬编码加注释）
- 脚本 `3.6plot` → 具体重命名目标
- reference/ 归档的 git 命令选择

## Deferred Ideas

None — discussion stayed within phase scope.