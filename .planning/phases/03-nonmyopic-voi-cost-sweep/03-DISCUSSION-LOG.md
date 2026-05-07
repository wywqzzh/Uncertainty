# Phase 3: 非短视 VOI 与成本参数化 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-07
**Phase:** 3-nonmyopic-voi-cost-sweep
**Areas discussed:** 2-step VOI 实现细节, 成本扫描设计, 脚本与数据接口

---

## 2-step VOI 实现细节

| Option | Description | Selected |
|--------|-------------|----------|
| argmax 第二步 | EIG(j) = ΔH_j + max_k ΔH_k\|j，纯解析 | ✓ |
| 期望值第二步 | EIG(j) = ΔH_j + Σ_k P(k\|j) × ΔH_k\|j | |

**User's choice:** argmax 第二步
**Notes:** 共轭模型下 σ_new 不依赖 r，纯解析计算。第二步取最优 k 的信息增益。

---

## 成本扫描设计

### ∞ 表示

| Option | Description | Selected |
|--------|-------------|----------|
| 1e6 替代 ∞ | cost=1e6 基本上一步就停 | ✓ |
| 100.0 替代 ∞ | 足够大但不能保证一步停 | |
| 不包含 ∞ | 只扫描 8 个有限值 | |

**User's choice:** 1e6 替代 ∞

### 扫描范围

| Option | Description | Selected |
|--------|-------------|----------|
| 同脚本，可选拨 | --depth 1/2 参数控制 myopic/2-step | ✓ |
| 分离脚本 | 两个独立脚本 | |

**User's choice:** 同脚本，可选拨

---

## 脚本与数据接口

| Option | Description | Selected |
|--------|-------------|----------|
| joblib 输入 | --joblib-path 从拟合输出加载参数 | ✓ |
| CLI 参数硬编码 | 脚本内硬编码默认值 | |

**User's choice:** joblib 输入

---

## Claude's Discretion

- two_step_voi 内部返回值细节
- 扫描脚本 CLI 参数细节
- 输出 joblib 嵌套结构

## Deferred Ideas

None — 讨论保持在 Phase 3 范围内
