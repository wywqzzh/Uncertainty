# Phase 3: 非短视 VOI 与成本参数化 - Context

**Gathered:** 2026-05-07
**Status:** Ready for planning

<domain>
## Phase Boundary

实现 2-step 前瞻 VOI 作为 myopic 偏差的上界参考，以及 cost_per_fixation 参数扫描框架。交付扩展的 `model/voi.py`（two_step_voi, voi_depth_argmax）+ `scripts/3.cost_sweep.py` 扫描脚本。依赖 Phase 2 的 simulate_voi_trial/simulate_voi_batch。不涉及对比分析脚本（Phase 4 scope）。

</domain>

<decisions>
## Implementation Decisions

### 2-step VOI 实现细节
- **D-01:** 2-step VOI 第二步取 argmax。EIG(j) = ΔH_j + max_k ΔH_k|j。纯解析计算，不采样观测值 r
- **D-02:** 第一步注视 j 后的后验 σ 用 `compute_posterior_sigma(j, mu, sigma, dist_matrix, sigma_min, alpha_obs)` 计算，完全确定
- **D-03:** 第二步 ΔH_k|j 在后验 σ 上调用 `all_node_voi(mu, sigma_new, dist_matrix, sigma_min, alpha_obs)` 计算（注意：mu 可以不变，因为 myopic VOI 只依赖 σ，不依赖 μ）
- **D-04:** `voi_depth_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs, depth=1)` — depth=1 退化为 myopic，depth=2 走 2-step
- **D-05:** 计算量 O(14²) = 196 次内部调用，每步调用 compute_posterior_sigma + all_node_voi，总计约 196 × (14+14) 次底层运算，预计 < 10ms

### 成本扫描设计
- **D-06:** `cost_sweep_configs()` 返回 9 个值：[0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 1e6]。1e6 替代 ∞
- **D-07:** 同一扫描脚本 `scripts/3.cost_sweep.py` 同时支持 myopic 和 2-step，通过 `--depth 1` or `--depth 2` 参数控制
- **D-08:** 输出指标 4 项（ROADMAP 定义）：平均探索步数、路径正确率、最终 D_t 均值、剩余 max VOI
- **D-09:** 输出格式 `.joblib` dict，键为 cost 值字符串，值为指标 dict。同时包含 depth 信息

### 脚本与数据接口
- **D-10:** 扫描脚本接受 `--joblib-path` 参数，从拟合输出的 joblib 加载结果 dict（explore_params, stop_params, choice_params, geom 等）
- **D-11:** 脚本同时接受 `--n-repeats`（每配置重复次数，默认 100）和 `--seed` 参数
- **D-12:** node_rewards 从 joblib 中的 trials 数据提取（如果 joblib 包含 trials），否则通过 `--reward-config` 指定

### Claude's Discretion
- `two_step_voi` 内部是否需要也返回每步的 argmax 第二步索引（用于调试）
- 扫描脚本的 CLI 参数细节（--max-steps 等）
- 输出 joblib 的具体嵌套结构

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### 模型文档
- `docs/model_updated.md` — §六（信念更新）、§七（探索策略）、§八（停止规则）
- `docs/procedural_design_updated.md` — §4.1-4.2（obs_noise_sq, bayesian_update 的数值保护）

### 代码库参考
- `model/voi.py` — Phase 1 交付：single_node_voi, all_node_voi, voi_argmax, compute_posterior_sigma（直接扩展对象）
- `model/optimal.py` — Phase 2 交付：simulate_voi_trial, simulate_voi_batch（扫描脚本的核心调用）
- `model/core.py` — obs_noise_sq, bayesian_update, compute_path_stats, decision_certainty
- `model/forward.py` — init_belief, _get_update_params
- `model/simulate.py` — simulate_trial, simulate_batch（monkey 仿真参照）
- `scripts/_common.py` — 公共 CLI 解析工具
- `scripts/2.fit_subject_stages.py` — 拟合脚本输出格式（joblib 结构参考）

### Phase 1-2 上下文
- `.planning/phases/01-voi-closed-form/01-CONTEXT.md` — VOI 度量定义、函数签名
- `.planning/phases/02-optimal-agent-strategy/02-CONTEXT.md` — 停止策略、仿真接口

### 研究参考
- `.planning/research/SUMMARY.md` — §2 Differentiators（非 myopic VOI）
- `.planning/research/PITFALLS.md` — 陷阱 #5（myopic 偏差）、#15（myopic 非全局最优）

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/voi.py:compute_posterior_sigma()` — 2-step VOI 的核心构建块：返回注视 j 后的后验 σ（不含 μ）
- `model/voi.py:all_node_voi()` — 在给定 belief 上计算 14 节点的 myopic VOI
- `model/voi.py:voi_argmax()` — 返回 VOI 最大节点的 1-based 索引
- `model/optimal.py:simulate_voi_trial()` — 成本扫描脚本的调用目标
- `model/optimal.py:simulate_voi_batch()` — 批量仿真
- `scripts/_common.py` — 现有的 CLI 解析工具（parse_biases, thread limit env 等）

### Established Patterns
- 脚本入口：argparse CLI + sys.path.insert + conda activate
- 数据格式：.joblib dict，与拟合输出对齐
- 纯函数风格，无类，type hints，中文 docstring

### Integration Points
- `voi.py` 扩展：新增 two_step_voi, voi_depth_argmax 函数
- `optimal.py` 更新：simulate_voi_trial 需支持 depth 参数（传给 VOI 选择逻辑）
- `__init__.py` 更新：添加新函数导出
- `scripts/3.cost_sweep.py` 新增：扫描脚本

</code_context>

<specifics>
## Specific Ideas

- 2-step VOI 的 myopic 偏差量化是 Phase 3 的研究产出之一
- 扫描脚本的输出将直接消费于 Phase 4 对比分析
- cost_sweep_configs 的 1e6 值应确保在 VOI 停止条件下一步就停

</specifics>

<deferred>
## Deferred Ideas

None — 讨论保持在 Phase 3 范围内

</deferred>

---

*Phase: 3-nonmyopic-voi-cost-sweep*
*Context gathered: 2026-05-07*
