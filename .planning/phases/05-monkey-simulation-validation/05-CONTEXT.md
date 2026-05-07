# Phase 5: 猴子模型仿真验证 - Context

**Gathered:** 2026-05-07
**Status:** Ready for planning

<domain>
## Phase Boundary

基于已拟合的猴子模型参数，批量生成合成行为数据，验证模型可重现自身行为统计特征。交付 `scripts/3.simulate_monkey_batch.py` 仿真脚本 + model_spec 笛卡尔积验证 + 破坏性对照测试。依赖 Phase 2 的 simulate_trial/simulate_batch。不涉及行为分布统计对比（Phase 6）或可视化（Phase 7）。

</domain>

<decisions>
## Implementation Decisions

### 脚本输入接口
- **D-01:** `scripts/3.simulate_monkey_batch.py` 统一使用 `--fit-path` 加载拟合 joblib（包含 explore_params, stop_params, choice_params, geom, model_spec, trials 等），与 Phase 4 一致
- **D-02:** 额外接受 `--n-repeats`（默认 500）和 `--seeds`（默认 10 个种子：0-9）CLI 参数
- **D-03:** 每个 seed 独立仿真，输出每 seed 一份 `.joblib`，键为 `{seed}` 含完整仿真 trial 列表

### model_spec 笛卡尔积细节
- **D-04:** model_spec 笛卡尔积通过 CLI 参数可选：`--update-modes`, `--normalizations`, `--biases`
- **D-05:** 默认最小集合：`--update-modes separate --normalizations stepwise_zscore raw --biases all none` = 2×2×2 = 8 组合（不含 global_scaling）
- **D-06:** 用户可通过 CLI 选择任何组合扩展，如 `--normalizations stepwise_zscore raw global_scaling`
- **D-07:** global_scaling 模式需提供 normalization_stats，缺失时报清晰 ValueError
- **D-08:** 偏置子集选项：`all` = (side, switch, class)，`none` = ()，`side` = (side,)，`side_switch` = (side, switch)

### 破坏性对照设计
- **D-09:** 三组系统打乱：(1) σ_min 放大 10×，(2) β_v 符号反转，(3) 全部参数随机重采样
- **D-10:** 打乱后的仿真用与正确参数相同的 seeds 和 n_repeats，便于直接对比
- **D-11:** 检验方法：打乱参数 vs 真实数据的 KS 检验和 χ² 检验，期望 p < 0.05；正确参数 vs 真实数据，期望不显著偏离

### 输出存储格式
- **D-12:** 每个 seed 独立输出一份 joblib（避免单文件过大），文件名 `{subject}_{model_spec_suffix}_seed{N}.joblib`
- **D-13:** 汇总指标单独存为 `{subject}_{model_spec_suffix}_metrics.joblib`，包含每 seed 的平均步数、路径正确率等

### Claude's Discretion
- 破坏性对照的随机重采样范围（如何定义合理区间）
- 是否在脚本中内置 vs 单独的破坏性对照脚本
- 性能约束的具体实现（n_repeats=500 × 单 subject 的 60 秒限制）

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### 脚本参考
- `scripts/3.compare_agent.py` — Phase 4 对比脚本（--fit-path 模式参考）
- `scripts/3.cost_sweep.py` — Phase 3 成本扫描脚本（CLI 模式参考）
- `scripts/2.fit_subject_stages.py` — 拟合脚本（输出 joblib 结构参考）
- `scripts/_common.py` — CLI 解析工具

### 代码库参考
- `model/simulate.py` — simulate_trial, simulate_batch（猴子仿真核心）
- `model/core.py` — bayesian_update, compute_path_stats, decision_certainty
- `model/forward.py` — init_belief, _get_update_params, run_trial_forward_raw
- `model/fit.py` — fit_subject（拟合输出结构）
- `model/utils.py` — normalize_model_spec, bias_flags_from_spec
- `model/geometry.py` — build_geometry

### Phase 上文
- `.planning/phases/02-optimal-agent-strategy/02-CONTEXT.md` — 仿真接口
- `.planning/phases/04-optimal-vs-monkey-comparison/04-CONTEXT.md` — 对比脚本接口

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/simulate.py:simulate_batch()` — 直接调用生成猴子批量数据
- `model/simulate.py:simulate_trial()` — 单试次猴子仿真
- `scripts/3.compare_agent.py` — --fit-path 加载模式可复用
- `model/utils.py:bias_flags_from_spec()` — 根据 model_spec 获取偏置列表
- `model/utils.py:normalize_model_spec()` — 规范化 model_spec

### Established Patterns
- 脚本入口：argparse CLI + sys.path.insert + joblib 读取
- 数据格式：.joblib dict
- 多 seed 管理与 Phase 3 的 cost sweep 类似

### Integration Points
- Phase 6 的行为分布对比将消费 Phase 5 的仿真输出
- Phase 7 的可视化将消费 Phase 5 + Phase 6 的数据

</code_context>

<specifics>
## Specific Ideas

- model_spec 笛卡尔积应可配置，默认只跑用户关心的组合
- global_scaling 用户认为不合理，默认不包含
- 偏置子集用户只关心 all/none 两种
- 破坏性对照需要显式证明"正确参数→正确行为"不是 tautology

</specifics>

<deferred>
## Deferred Ideas

None — 讨论保持在 Phase 5 范围内

</deferred>

---

*Phase: 5-monkey-simulation-validation*
*Context gathered: 2026-05-07*
