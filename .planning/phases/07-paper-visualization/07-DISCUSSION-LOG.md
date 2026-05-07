# Phase 7: 论文级可视化 - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-05-07
**Phase:** 07-paper-visualization
**Areas discussed:** F7 替代方案, 绘图风格规范, 数据来源接口

---

## F7 替代方案

| Option | Description | Selected |
|--------|-------------|----------|
| 隐含成本图 | 二分搜索 cost 匹配 + 步数分布 | ✓ |
| Myopic 偏差图 | 2-step vs 1-step VOI 差值 | |
| 删除 F7 | 只保留 F1-F6 | |

**User's choice:** 隐含成本图

---

## 绘图风格规范

| Option | Description | Selected |
|--------|-------------|----------|
| 学术期刊风格 | Nature/Science: 无衬线, DPI 300, PDF+PNG, 统一 rcParams | ✓ |
| 默认风格 | Matplotlib 默认 | |

**User's choice:** 学术期刊风格

---

## 数据来源接口

| Option | Description | Selected |
|--------|-------------|----------|
| --results-dir 统一 | 自动扫描 P4/5/6 输出 joblib | ✓ |
| 分离脚本接口 | 每个图单独脚本 | |

**User's choice:** --results-dir 统一

---

## Claude's Discretion

- 每张图布局细节
- 单脚本 vs 分离脚本
- PDF 字体嵌入

## Deferred Ideas

- 参数恢复散点图（原 F7）→ 参数恢复完成后添加
