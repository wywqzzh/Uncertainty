# Phase 4: 最优 vs 猴子对比分析 - Context

**Gathered:** 2026-05-07
**Status:** Ready for planning

<domain>
## Phase Boundary

量化 VOI agent 与猴子模型的行为差距，产出论文核心对比数据。交付 3 个对比分析脚本（uncertainty 轨迹、效率差距、路径正确率）+ 对比数据（.joblib）。依赖 Phase 1-3 的 VOI 计算、仿真、成本扫描功能。不涉及猴子模型仿真验证（Phase 5）或可视化（Phase 7）。

</domain>

<decisions>
## Implementation Decisions

### 隐含探索成本计算
- **D-01:** "隐含探索成本"用二分搜索计算，在 [0, 5.0] 区间搜索 cost_per_fixation 值，直到 VOI agent 平均步数与猴子平均步数差距 < 0.5 步
- **D-02:** 收敛条件：|avg_steps_VOI(cost) - avg_steps_monkey| < 0.5，或迭代次数 > 20 次取最近值
- **D-03:** 二分搜索的步数计算使用 simulate_voi_batch 的 n_repeats=200（平衡精度与性能）

### 数据来源与加载
- **D-04:** 真实数据加载方式参照 `scripts/2.fit_subject_stages.py` 的模式——从 `data/*_clean.joblib` 加载试次数据
- **D-05:** 对比脚本接受 `--data-path`（真实数据 joblib）和 `--fit-path`（拟合结果 joblib，包含 explore_params/stop_params/choice_params/geom 等）参数
- **D-06:** 猴子模型模拟数据用 `simulate_batch` 生成，使用拟合参数；VOI agent 数据用 `simulate_voi_batch` 生成

### 偏置贡献分解
- **D-07:** "无偏置猴子"通过将 explore_params 中的 β_side/β_switch/β_class 设为 0，其他参数不变，重新跑猴子模型仿真
- **D-08:** 分解逻辑：原猴子 vs 无偏置猴子 = 偏置代价；无偏置猴子 vs 最优 agent = 纯策略差距；原猴子 vs 最优 agent = 总差距（偏置 + 策略）
- **D-09:** 偏置参数的键名根据 model_spec 的 enabled_biases 确定，全部设为 0 即可

### Claude's Discretion
- 脚本的输出 .joblib 的具体嵌套结构
- 是否在同一个脚本中输出所有 3 种对比，还是分离为 3 个脚本
- 真实数据的路径默认值（如果用户不指定 --data-path）

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### 脚本参考
- `scripts/2.fit_subject_stages.py` — 数据加载方式（真实数据路径、joblib 读取模式）
- `scripts/3.cost_sweep.py` — Phase 3 成本扫描脚本（simulate_voi_batch 调用方式、CLI 模式参考）
- `scripts/_common.py` — CLI 解析工具

### 代码库参考
- `model/voi.py` — all_node_voi, voi_argmax, two_step_voi, voi_depth_argmax, cost_sweep_configs
- `model/optimal.py` — simulate_voi_trial, simulate_voi_batch, voi_stop_check, voi_choose_path, voi_path_probs
- `model/simulate.py` — simulate_trial, simulate_batch（猴子仿真）
- `model/core.py` — bayesian_update, compute_path_stats, decision_certainty
- `model/forward.py` — init_belief, _get_update_params
- `model/fit.py` — fit_subject, fit_exploration（拟合输出结构）
- `model/utils.py` — normalize_model_spec, bias_flags_from_spec
- `model/geometry.py` — build_geometry

### Phase 2-3 上下文
- `.planning/phases/02-optimal-agent-strategy/02-CONTEXT.md` — 停止策略、仿真接口
- `.planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md` — 成本扫描设计

### 数据目录
- `data/` — `*_clean.joblib` 格式的真实试次数据

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/optimal.py:simulate_voi_batch()` — 直接调用生成 VOI agent 批量数据
- `model/simulate.py:simulate_batch()` — 直接调用生成猴子模型批量数据
- `scripts/3.cost_sweep.py` — 成本扫描脚本，可复用 CLI 解析和 joblib 读取模式
- `model/core.py:decision_certainty()` — D_t 计算，用于路径正确率对比
- `model/core.py:compute_path_stats()` — 从节点 belief 派生路径 belief
- `model/utils.py:bias_flags_from_spec()` — 根据 model_spec 获取偏置项列表（用于偏置分解）

### Established Patterns
- 脚本入口：argparse CLI + sys.path.insert + joblib 读取
- 数据格式：.joblib dict
- 纯函数风格，无类

### Integration Points
- `scripts/3.compare_uncertainty.py` 新增 — COMP-01 对比脚本
- `scripts/3.efficiency_gap.py` 新增（或合并到同一脚本）— COMP-02 效率差距
- `scripts/3.path_accuracy.py` 新增（或合并到同一脚本）— COMP-03 路径正确率
- Phase 7 的 VIS-02 消费 Phase 4 的输出 .joblib

</code_context>

<specifics>
## Specific Ideas

- "隐含探索成本"是论文的核心发现之一——猴子的行为等价于在信息获取上有一定成本
- 偏置分解也是研究贡献点——可以量化"认知偏置"和"策略次优性"各自的贡献
- 3 个对比可以合并为 1-2 个脚本，只需跑一次仿真即可计算所有指标

</specifics>

<deferred>
## Deferred Ideas

None — 讨论保持在 Phase 4 范围内

</deferred>

---

*Phase: 4-optimal-vs-monkey-comparison*
*Context gathered: 2026-05-07*
