# Phase 1: VOI 闭式计算 - Context

**Gathered:** 2026-05-06
**Status:** Ready for planning

<domain>
## Phase Boundary

实现 myopic VOI（1-step 期望信息增益）的闭式解析解，作为最优 agent 的探索决策核心。交付 `model/voi.py` 模块，包含 VOI 计算、后验 σ 辅助函数、以及 argmax 选择函数。不涉及仿真循环或策略决策（Phase 2 scope）。

</domain>

<decisions>
## Implementation Decisions

### VOI 度量定义
- **D-01:** VOI 采用微分熵减少（ΔH）定义：`ΔH_j = 0.5 × Σ_i log(1 + σ²_obs,i(j) / σ²_i)`，注视节点 j 对所有 14 个节点的辐射增益之和
- **D-02:** 在高斯-高斯共轭模型下 ΔH = MI（互信息），数学上严格等价。docstring 中标注等价性
- **D-03:** docstring 中标注 mask 扩展点——未来如果引入观测遮蔽，需替换 σ²_obs 定义（更大的噪声方差），VOI 公式本身不变

### 计算实现
- **D-04:** 使用纯 NumPy 向量化实现，不写 Numba JIT。单次调用 ~10-50μs，对 Phase 1 单元测试和 Phase 2 批量仿真足够
- **D-05:** 如果 Phase 2 批量仿真（n_repeats=500 × 10+ seeds）发现性能瓶颈，再考虑 Numba 化——"需要时再优化"

### 函数签名设计
- **D-06:** VOI 函数接受直接参数 `(mu, sigma, dist_matrix, sigma_min, alpha_obs)`，不传 model_spec 或 explore_params dict。调用者负责通过 `_get_update_params(stage="explore")` 提取参数
- **D-07:** 与 `obs_noise_sq()` / `bayesian_update()` 保持同一抽象层——都接受原始 (sigma_min, alpha_obs) 参数
- **D-08:** 最优 agent **不考虑 global_scaling 归一化模式**。VOI 在 raw σ 空间计算，agent 只使用 `raw` 或 `stepwise_zscore` 归一化模式（后者不影响 agent 行为，因为打分/停止在 raw 空间决策）

### 返回值设计
- **D-09:** `single_node_voi(j, ...)` 只返回 float（VOI 值），不返回后验 σ
- **D-10:** 新增 `compute_posterior_sigma(j, mu, sigma, dist_matrix, sigma_min, alpha_obs) -> ndarray(14,)` 辅助函数，返回注视 j 后更新后的 σ（不含 μ）。供 Phase 3 的 2-step 前瞻 VOI 复用，避免重复计算 obs_noise_sq
- **D-11:** `all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> ndarray(14,)` 批量计算全部节点的 VOI
- **D-12:** `voi_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> int` 返回 VOI 最大的节点索引（1-based，与注视序列一致）

### Claude's Discretion
- `compute_posterior_sigma` 是否同时返回更新后 μ，留给 planner 决定（2-step 前瞻也需要 μ 到时再定）
- 输入校验的具体实现（形状检查、范围检查）风格与 utils.py 现有模式对齐即可

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### 模型文档
- `docs/model_updated.md` — 完整数学模型定义，§六（信念更新）、§七（探索策略）、§十一（模型族配置）
- `docs/procedural_design_updated.md` — 代码实现设计文档，§4.1（obs_noise_sq）、§4.2（bayesian_update）
- `docs/task.md` — 任务描述，§2（任务几何）、§6（合法路径与奖励）

### 代码库参考
- `model/core.py` — `obs_noise_sq()`, `bayesian_update()` — VOI 的底层依赖，参数签名和数值保护模式必须与其对齐
- `model/forward.py` — `_get_update_params()`, `init_belief()` — 参数提取和信念初始化
- `model/constants.py` — `EXP_CLIP=700`, `NODE_COUNT=14`, `DIST_MATRIX_DIM=15` 等数值稳定性常量
- `model/utils.py` — `safe_log()`, `node_to_internal()`, `node_to_external()` — 数值保护和索引转换
- `model/__init__.py` — 公共 API 导出模式

### 研究参考
- `.planning/research/SUMMARY.md` — 综合研究结论，§4.1（VOI 闭式推导）、§4.2（数值灾难防护）、§4.3（循环依赖规避）
- `.planning/research/PITFALLS.md` — 陷阱 #1（辐射增益完整性）、#3（log-space 计算）、#4（参数耦合）

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `core.obs_noise_sq(fixation_node, dist_matrix, sigma_min, alpha_obs) -> ndarray(14,)`: 计算 σ²_obs——VOI 内部可直接调用或复用逻辑
- `core.bayesian_update(mu, sigma, fixation_node, node_rewards, dist_matrix, sigma_min, alpha_obs) -> (mu_new, sigma_new)`: 后验计算——`compute_posterior_sigma` 可从中提取 σ 更新逻辑
- `utils.safe_log(x)`: 数值安全 log——VOI 公式中的 log 运算应使用此函数
- `utils.node_to_internal() / node_to_external()`: 索引转换——VOI 函数内部使用 0-based，输出为 1-based

### Established Patterns
- 函数入口校验：使用 `as_float64_vector()` 校验 shape 和 dtype，不合法抛 ValueError
- 数值保护：方差下界 1e-16、exp 输入裁剪 ≤ EXP_CLIP=700、z-score 零方差检测 ≤ ZSCORE_EPS=1e-12
- 参数传递：底层核心函数接受原始 (sigma_min, alpha_obs)，model_spec 处理在上层完成
- 纯函数无状态：所有计算通过函数参数传入，返回值传出，无副作用

### Integration Points
- `voi.py` 依赖 `core.obs_noise_sq` — 直接 import 调用，不重复实现
- `voi.py` 依赖 `utils.safe_log` — VOI 公式中的 log 运算
- `voi.py` 依赖 `constants.EXP_CLIP`, `NODE_COUNT` — 数值保护和维度常量
- `__init__.py` 需更新 — 添加 `single_node_voi, all_node_voi, voi_argmax, compute_posterior_sigma` 导出

</code_context>

<specifics>
## Specific Ideas

- 用户明确指出：任务中图像会被一定程度的 mask 遮挡（未来扩展），当前 Phase 1 实现不考虑 mask，但 docstring 需标注扩展点
- 用户明确指出：最优 agent 全链路不考虑 global_scaling 模式
- VOI 在 raw σ 空间计算，避免 stepwise_zscore 循环依赖（已由研究确认）

</specifics>

<deferred>
## Deferred Ideas

None — 讨论保持在 Phase 1 范围内

</deferred>

---

*Phase: 1-voi-closed-form*
*Context gathered: 2026-05-06*
