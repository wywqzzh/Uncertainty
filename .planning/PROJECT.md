# Uncertainty — 猴子规划行为模型与最优 Agent

## What This Is

一个用于研究恒河猴在树状结构化决策任务中规划过程（planning）的行为模型系统。当前已有三阶段贝叶斯信念更新模型（探索 → 停止 → 选择），本项目的两个里程碑分别是：(v1) 实现全链路最优 agent（VOI 信息论探索 + 最优停止 + 确定性选择），用于在最少探索次数下选出最优路径，与猴子模型形成"行为上下界"对比；(v2) 实现仿真验证管道，用拟合的猴子参数生成模拟数据，在行为分布指标上与真实数据对比，证明模型行为与猴子行为的相似性。目标为论文发表级别。

## Core Value

**行为上下界对比** — 最优 agent 告诉我们理想策略下 uncertainty 的最优变化轨迹，猴子模型告诉我们实际策略下的 uncertainty 变化轨迹，二者共同框定 planning 过程中不确定性表征的研究空间。

## Requirements

### Validated

- ✓ 三阶段贝叶斯信念更新模型（exploration → stopping → choice）— 现有
- ✓ 距离衰减贝叶斯更新与 softmax 探索策略 — 现有
- ✓ 多启动 L-BFGS-B 优化管道 — 现有
- ✓ Numba 加速批量 NLL 计算 — 现有
- ✓ model_spec 模型族系统（update_mode, normalization, enabled_biases, sigma_prior_mode）— 现有
- ✓ 任务几何与合法路径定义 — 现有
- ✓ 数据预处理与拟合脚本 — 现有
- ✓ mu_prior 一致性（3.5）在仿真和拟合中统一 — Phase 1 已修复
- ✓ 冗余拟合脚本消除；单一 canonical 2.fit_subject_stages.py — Phase 1 已修复
- ✓ reference/ 目录归档；stale 代码清理 — Phase 1 已修复
- ✓ constants.py 单一事实来源；硬编码形状替换 — Phase 2 已修复
- ✓ 节点索引边界转换函数；model_spec 显式传播 — Phase 2 已修复

### Active

- [ ] VOI 探索策略（Value of Information）：每步选择能使期望信息增益最大的注视节点
- [ ] 最优停止规则：基于信息论停止条件，在不确定性足够低时停止探索
- [ ] 确定性路径选择：argmax 选择最优路径，不走 softmax 概率采样
- [ ] 最优 agent 完整仿真：输入 node_rewards → 输出注视序列 + 选择路径 + belief 轨迹
- [ ] 最优 agent vs 猴子模型对比分析：uncertainty 变化轨迹、探索效率、路径选择准确率
- [ ] 仿真验证管道：用拟合参数批量 simulate，生成模拟行为数据
- [ ] 行为分布对比指标：探索长度分布、注视概率分布、路径选择分布
- [ ] 论文级可视化：最优/猴子对比图、行为拟合诊断图

### Out of Scope

- 代码清理/加固/测试（Phase 1-2 已完成）— 不重复做
- 神经元数据分析（v3+ 应用）— 需行为模型验证通过后才有意义
- 新的模型结构变更（新的更新规则、策略）— 保持现有模型不变
- 真实数据分析脚本改进 — 仿真验证优先
- 新包管理（setup.py/pyproject.toml）— 保持 scripts 式研究代码
- 多模型网格比较 — v1 聚焦单模型 + 最优 agent 对比

## Context

- **代码库**: Python 3.10 研究代码，~18K 行，过程式纯函数风格（无类），分布 model/、scripts/、tests/
- **模型**: 三阶段 — exploration（14-way softmax）、stopping（sigmoid boundary）、choice（8-way softmax）
- **任务**: 14 节点树状结构、8 条合法路径、6 种图形对应固定奖励
- **核心数学**: σ_obs² = σ_min² · exp(α·d²)，每次注视后 14 节点同步贝叶斯更新
- **已完成重构**: mu_prior 一致性修复、constants.py 单一事实来源、硬编码形状替换、节点索引转换、model_spec 传播
- **语言**: 中文文档和注释，英文代码标识符
- **研究动机**: 通过最优 agent 建立"理想规划"基线，量化猴子规划与最优规划的偏差，为神经元表征研究提供行为层面的锚点

## Constraints

- **Python**: 3.10，conda 环境 `uncertainty`
- **代码风格**: 过程式纯函数，无类，无隐式状态
- **依赖**: 仅用现有 model/ 代码，不引入新大型依赖
- **不改变现有功能**: 猴子模型代码行为不变，最优 agent 作为并列模块
- **质量**: 论文发表级别，需要可重复性和可审查性
- **数值稳定性**: 严格使用 safe_log、safe_softmax 和裁剪工具

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| 最优 agent 全链路最优 | 最小化探索次数选出最优路径要求探索、停止、选择三阶段均为最优决策 | — Pending |
| VOI 策略用于探索阶段 | 信息论最优：每步选期望信息增益最大的注视点，与贝叶斯更新框架天然契合 | — Pending |
| 猴子模型代码不变 | 现有模型已经过 Phase 1-2 加固，功能稳定，不重复修改 | — Pending |
| v2 仅做行为分布对比 | 参数恢复为标准做法但非当前研究核心，v2 聚焦行为层面的模型-数据拟合度 | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition:**
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone:**
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-05-06 after initialization*
