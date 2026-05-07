# Uncertainty — 项目状态跟踪

> 记录项目当前进度、阶段状态与阻塞项。

---

## 里程碑状态

| 里程碑 | 状态 | 进度 |
|--------|------|------|
| v1: 最优 Agent | 🟢 完成 | 13/13 需求 |
| v2: 仿真验证管道 | 🟢 完成 | 7/10 需求 (PARAM-01/02 推迟) |

---

## 阶段状态

| 阶段 | 名称 | 状态 | 开始日期 | 完成日期 | 备注 |
|------|------|------|---------|---------|------|
| P1 | VOI 闭式计算 | 🟢 完成 | 2026-05-06 | 2026-05-07 | v1 起点 |
| P2 | 最优 Agent 策略与仿真 | 🟢 完成 | 2026-05-07 | 2026-05-07 | 依赖 P1 |
| P3 | 非短视 VOI 与成本参数化 | 🟢 完成 | 2026-05-07 | 2026-05-07 | 依赖 P2 |
| P4 | 最优 vs 猴子对比分析 | 🟢 完成 | 2026-05-07 | 2026-05-07 | 依赖 P3 |
| P5 | 猴子模型仿真验证 | 🟢 完成 | 2026-05-07 | 2026-05-07 | 依赖 P2 |
| P6 | 行为分布对比与参数恢复 | 🟢 完成 | 2026-05-07 | 2026-05-07 | 依赖 P5 |
| P7 | 论文级可视化 | 🟢 完成 | 2026-05-07 | 2026-05-07 | 依赖 P4, P6 |

---

## 需求完成状态

### v1 需求

| 需求 ID | Phase | 状态 | 实现位置 |
|---------|-------|------|---------|
| VOI-01 | P1 | 🟢 完成 | model/voi.py |
| VOI-02 | P3 | 🟢 完成 | model/voi.py |
| VOI-03 | P3 | 🟢 完成 | model/voi.py + scripts/3.cost_sweep.py |
| STOP-01 | P2 | 🟢 完成 | model/optimal.py |
| STOP-02 | P2 | 🟢 完成 | model/optimal.py |
| CHOICE-01 | P2 | 🟢 完成 | model/optimal.py |
| CHOICE-02 | P2 | 🟢 完成 | model/optimal.py |
| SIM-01 | P2 | 🟢 完成 | model/optimal.py |
| SIM-02 | P2 | 🟢 完成 | model/optimal.py |
| SIM-03 | P2 | 🟢 完成 | model/optimal.py + tests/test_optimal.py |
| COMP-01 | P4 | 🟢 完成 | model/comparison.py + scripts/3.compare_agent.py |
| COMP-02 | P4 | 🟢 完成 | model/comparison.py |
| COMP-03 | P4 | 🟢 完成 | model/comparison.py |

### v2 需求

| 需求 ID | Phase | 状态 | 实现位置 |
|---------|-------|------|---------|
| VAL-01 | P5 | 🟢 完成 | model/validation.py + scripts/3.simulate_monkey_batch.py |
| VAL-02 | P5 | 🟢 完成 | model/validation.py |
| VAL-03 | P5 | 🟢 完成 | model/validation.py |
| DIST-01 | P6 | 🟢 完成 | model/distribution.py + scripts/3.behavior_comparison.py |
| DIST-02 | P6 | 🟢 完成 | model/distribution.py |
| DIST-03 | P6 | 🟢 完成 | model/distribution.py |
| PARAM-01 | P6 | 🔵 未开始 | — |
| PARAM-02 | P6 | 🔵 未开始 | — |
| VIS-01 | P7 | 🟢 完成 | model/plot_style.py + model/plotting.py |
| VIS-02 | P7 | 🟢 完成 | model/plotting.py |
| VIS-03 | P7 | 🟢 完成 | model/plotting.py + scripts/3.paper_figures.py |

---

## 阻塞项与决策

| 编号 | 描述 | 状态 | 影响阶段 |
|------|------|------|---------|
| D1 | VOI 定义空间确认（raw vs zscore） | ✅ 已确认：raw σ 空间 | P1 |
| D2 | 停止规则确认（VOI 阈值 + D_t 阈值双选） | ✅ 已确认：stop_mode 参数切换 | P2 |
| D3 | "最优"命名规范（myopic VOI agent） | ✅ 已确认：文件名 optimal.py，函数前缀 voi_ | P2 |
| D4 | global_scaling 最优 agent 处理 | ✅ 已确认：最优 agent 不考虑 global_scaling | P4, P5 |
| D5 | D_t 保护值取值 | ✅ 已确认：默认 1.5 | P2 |
| D6 | cost_per_fixation 默认值 | ✅ 已确认：默认 0.1（占位符） | P3 |
| D7 | 对比分析指标预注册 | ⏳ 待确认 | P6 |
| D8 | n_repeats 最小值 | ⏳ 待确认 | P5 |
| D9 | 多重检验校正方法 | ⏳ 待确认 | P6 |
| D10 | 测试容差分级 | ⏳ 待确认 | P1-P7 |

---

## 产出物清单

| 文件 | 类型 | Phase | 状态 |
|------|------|-------|------|
| `model/voi.py` | 新增代码 | P1 | 🟢 完成 |
| `model/optimal.py` | 新增代码 | P2 | 🟢 完成 |
| `tests/test_voi.py` | 新增测试 | P1 | 🟢 完成 |
| `tests/test_optimal.py` | 新增测试 | P2 | 🟢 完成 |
| `scripts/3.cost_sweep.py` | 新增脚本 | P3 | 🔵 未开始 |
| `scripts/3.compare_uncertainty.py` | 新增脚本 | P4 | 🔵 未开始 |
| `scripts/3.simulate_monkey_batch.py` | 新增脚本 | P5 | 🔵 未开始 |
| `scripts/3.behavior_comparison.py` | 新增脚本 | P6 | 🔵 未开始 |
| 论文图 F1-F7 | 可视化 | P7 | 🔵 未开始 |

---

*状态文件版本: 1.0*
*创建日期: 2026-05-06*
