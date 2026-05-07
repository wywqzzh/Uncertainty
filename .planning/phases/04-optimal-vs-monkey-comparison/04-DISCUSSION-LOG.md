# Phase 4: 最优 vs 猴子对比分析 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-07
**Phase:** 4-optimal-vs-monkey-comparison
**Areas discussed:** 隐含探索成本计算, 数据来源与加载, 偏置贡献分解

---

## 隐含探索成本计算

| Option | Description | Selected |
|--------|-------------|----------|
| 二分搜索 | 在 [0, 5.0] 区间搜索，精度 0.5 步 | ✓ |
| 扫描结果插值 | 用 Phase 3 的 9 个 cost 值插值 | |

**User's choice:** 二分搜索
**Notes:** 精确且有保障。步数随 cost 单调递减，二分搜索保证收敛。

---

## 数据来源与加载

| Option | Description | Selected |
|--------|-------------|----------|
| --data-path 输入 | 从 data/*_clean.joblib 加载 | ✓ (via fit script pattern) |
| --fit-path 输入 | 从拟合输出提取 | |

**User's choice:** 参照 scripts/2.fit_subject_stages.py 的数据加载方式
**Notes:** 用户指定参照现有拟合脚本的数据加载模式。

---

## 偏置贡献分解

| Option | Description | Selected |
|--------|-------------|----------|
| 偏置=0 重仿 | 将 β_side/β_switch/β_class 设为 0 重跑猴子仿真 | ✓ |
| 不分解偏置 | 只报告整体差距 | |

**User's choice:** 偏置=0 重仿
**Notes:** 原猴子 vs 无偏置猴子 = 偏置代价；无偏置猴子 vs 最优 agent = 策略差距；总差距 = 偏置 + 策略。

---

## Claude's Discretion

- 脚本合并/分离
- 输出 .joblib 结构
- 数据路径默认值

## Deferred Ideas

None — 讨论保持在 Phase 4 范围内
