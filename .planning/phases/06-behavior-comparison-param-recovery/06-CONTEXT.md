# Phase 6: 行为分布对比 - Context

**Gathered:** 2026-05-07
**Status:** Ready for planning

<domain>
## Phase Boundary

统计层面对比猴子模型仿真与真实数据的行为分布，并做多 seed 稳健性汇总报告。交付 `scripts/3.behavior_comparison.py` 行为对比脚本 + 统计检验 + 多 seed 报告。依赖 Phase 5 的仿真输出。不涉及参数恢复（已移除）或论文可视化（Phase 7）。

</domain>

<decisions>
## Implementation Decisions

### 参数恢复
- **D-04:** 参数恢复实验（PARAM-01/02）已移除。Phase 6 聚焦行为分布对比 + 多 seed 稳健性。参数恢复的核心问题（"拟合流程本身是否可信"）可在后续版本中单独添加

### 参数恢复设计（保留记录，已移除）
- ~~D-01: 参数恢复配置在拟合参数附近扰动（±10%/20%/30%），保证在合理范围内~~ → 已移除

### 数据输入接口
- **D-02:** `scripts/3.behavior_comparison.py` 接受 `--sim-dir`（Phase 5 输出目录，自动扫描 *seed*.joblib 合并）+ `--data-path`（真实数据 joblib）+ `--fit-path`（拟合结果，获取参数和 geom）
- **D-03:** 脚本从 `--sim-dir` 读取 Phase 5 的 per-seed joblib + `_metrics.joblib`，按 seed 合并后计算统计量

### 效果量计算
- **D-05:** 探索步数效果量用 Cohen's d = (mean₁ - mean₂) / pooled_std
- **D-06:** 注视概率和路径选择效果量用 Cramér's V = sqrt(χ² / (n × min(r-1, c-1)))
- **D-07:** 所有统计检验 p 值报告 BH-FDR 校正后的结果（与 REQUIREMENTS 一致）

### 统计检验方法
- **D-08:** 探索长度：KS 检验（连续分布）+ Wasserstein 距离 + ECDF
- **D-09:** 注视概率：χ² 检验（离散分布）+ 14 节点热图
- **D-10:** 路径选择：χ² 检验（离散分布）+ 8 路径柱状图

### 多 seed 稳健性
- **D-11:** 汇总至少 10 个 seed 的行为分布对比结果
- **D-12:** 报告结论一致性：所有 seed 下模型-数据拟合结论应一致（p > 0.05 或 p < 0.05 不翻转）
- **D-13:** 输出汇总报告 `.joblib`，包含每 seed 的检验 p 值 + 效果量

### Claude's Discretion
- ECDF 图和热图的输出格式（.png 分辨率、布局）
- BH-FDR 校正的具体实现（statsmodels 或手写）
- 汇总报告的 joblib 内部结构

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### 脚本参考
- `scripts/3.simulate_monkey_batch.py` — Phase 5 输出格式（per-seed joblib + _metrics.joblib）
- `scripts/3.compare_agent.py` — Phase 4 对比脚本（--fit-path 模式）
- `scripts/_common.py` — CLI 解析工具

### 代码库参考
- `model/validation.py` — compute_simulation_metrics, run_multi_seed_simulation
- `model/simulate.py` — simulate_trial, simulate_batch
- `model/core.py` — compute_path_stats, decision_certainty
- `model/geometry.py` — LEGAL_PATHS, LEFT_NODE_IDS, RIGHT_NODE_IDS

### Phase 上文
- `.planning/phases/05-monkey-simulation-validation/05-CONTEXT.md` — Phase 5 输出格式
- `.planning/phases/04-optimal-vs-monkey-comparison/04-CONTEXT.md` — 对比分析模式

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/validation.py:compute_simulation_metrics()` — 可复用的指标计算
- `model/validation.py:run_multi_seed_simulation()` — 多 seed 仿真框架
- `scripts/3.simulate_monkey_batch.py` — Phase 5 输出格式参考
- `model/comparison.py` — Phase 4 对比函数（KS, Wasserstein, 路径正确率）

### Established Patterns
- 对比脚本接受 --fit-path / --data-path / --sim-dir
- 统计检验用 scipy.stats
- 输出格式 .joblib dict

### Integration Points
- Phase 7 可视化将消费 Phase 6 的统计检验结果和图表

</code_context>

<specifics>
## Specific Ideas

- 参数恢复移除后，Phase 6 聚焦行为分布对比的统计严谨性
- BH-FDR 校正是多重检验校正的标准做法
- 效果量（Cohen's d / Cramér's V）帮助判断统计显著性与实际意义的关系

</specifics>

<deferred>
## Deferred Ideas

- 参数恢复实验（PARAM-01/02）移至后续版本，可在 Phase 6 完成后单独添加

</deferred>

---

*Phase: 06-behavior-comparison-param-recovery*
*Context gathered: 2026-05-07*
