# Phase 6: 行为分布对比 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-07
**Phase:** 06-behavior-comparison-param-recovery
**Areas discussed:** 参数恢复设计, 数据输入接口, 效果量计算, 参数恢复必要性

---

## 参数恢复设计

| Option | Description | Selected |
|--------|-------------|----------|
| 拟合参数附近扰动 | ±10%/20%/30% 扰动，20+ 组 | ✓ (then removed) |
| 全边界随机采样 | EXPLORE_BOUNDS_BASE 内均匀采样 | |

**Initially selected:** 拟合参数附近扰动
**Then:** 用户询问参数恢复的目的，理解后决定移除

### 参数恢复必要性讨论

**User question:** "为什么有参数恢复的选项？"
**Explanation:** 行为分布对比验证"仿真行为看起来对不对"，参数恢复验证"拟合流程本身是否可信"——回答不同问题
**User decision:** 移除参数恢复（PARAM-01/02）

---

## 数据输入接口

| Option | Description | Selected |
|--------|-------------|----------|
| --sim-dir + --data-path | 自动扫描 Phase 5 per-seed joblib + 真实数据 | ✓ |
| 单文件输入 | 合并后的单个 joblib | |

**User's choice:** --sim-dir + --data-path

---

## 效果量计算

| Option | Description | Selected |
|--------|-------------|----------|
| Cohen's d + Cramér's V | 连续用 Cohen's d，离散用 Cramér's V | ✓ |
| 统一 Wasserstein | 简化但不合统计学惯例 | |

**User's choice:** Cohen's d + Cramér's V

---

## Claude's Discretion

- 图表输出格式
- BH-FDR 实现方式
- 汇总报告结构

## Deferred Ideas

- 参数恢复实验（PARAM-01/02）→ 后续版本
