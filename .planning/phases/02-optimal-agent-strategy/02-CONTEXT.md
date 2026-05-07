# Phase 2: 最优 Agent 策略与仿真 - Context

**Gathered:** 2026-05-07
**Status:** Ready for planning

<domain>
## Phase Boundary

实现完整的 VOI agent 仿真循环——从初始化到注视选择（VOI argmax）、停止判断、路径选择（argmax）的全链路。交付 `model/optimal.py` 模块，包含停止检查、选择、单试次仿真、批量仿真函数。依赖 Phase 1 的 `model/voi.py`。不涉及非 myopic VOI 或成本扫描（Phase 3 scope）。

</domain>

<decisions>
## Implementation Decisions

### 停止策略配置
- **D-01:** 停止策略通过 `stop_mode="voi"` 或 `stop_mode="dt"` 参数切换，仿真循环中只调用指定的停止检查函数
- **D-02:** `cost_per_fixation` 默认值 0.1（占位符），docstring 标注"实际值应由 Phase 3 成本扫描确定"。cost=0.0 时纯信息驱动但步数过多，0.1 是中等值
- **D-03:** `dt_threshold` 默认值由 planner 决定（研究建议初始值 1.5，与猴子模型 θ_stop 的拟合范围对比）
- **D-04:** `max_steps` 作为所有停止模式的硬性兜底（默认 20），防止单试次无限循环

### 仿真函数参数接口
- **D-05:** `simulate_voi_trial` 接受 `explore_params` dict + `model_spec`，与猴子模型 `simulate_trial` 接口一致
- **D-06:** 内部通过 `_get_update_params(stage="explore", explore_params, model_spec)` 提取 sigma_min/alpha_obs，传给 VOI 函数
- **D-07:** model_spec 的 update_mode 影响参数提取，必须正确传播。最优 agent 不支持 global_scaling（Phase 1 D-08），遇到 normalization="global_scaling" 时发出警告但不报错

### 选择概率构造
- **D-08:** `voi_path_probs(mu, sigma, geom, beta_choice_v=1.0)` 用 `S_p = beta_choice_v × μ_p`，`P = softmax(S_p)`
- **D-09:** beta_choice_v 作为 temperature 参数：1.0 = 标准 softmax，更大 = 更确定（趋近 argmax），更小 = 更随机
- **D-10:** 不使用 z-score 归一化，不引入 β_u（uncertainty 权重是猴子模型特征，不是最优 agent 的）
- **D-11:** docstring 标注"准最优概率，仅用于与猴子模型行为分布对比。确定性选择请用 voi_choose_path()"

### 输出格式与数据交换
- **D-12:** `simulate_voi_trial` 返回 dict，格式与猴子模型 `belief_traj` 结构对齐：
  - `mu_traj`: ndarray (T+1, 14) — 节点层 value 轨迹
  - `sigma_traj`: ndarray (T+1, 14) — 节点层 uncertainty 轨迹
  - `mu_path_traj`: ndarray (T+1, 8) — 路径层 value 轨迹
  - `sigma_path_traj`: ndarray (T+1, 8) — 路径层 uncertainty 轨迹
  - `D_t_seq`: ndarray (T+1,) — 决策确定度序列
  - `voi_seq`: list[ndarray(14,)] — 每步各节点 VOI 值（最优 agent 特有）
  - `fixation_seq`: list[int] — 1-based 注视序列
  - `chosen_path`: tuple[int,int,int] — 选择的路径
  - `forced_stop`: bool — 是否因 max_steps 强制停止
  - `choice_probs`: ndarray(8,) — 8 条路径的选择概率
- **D-13:** Phase 4 对比分析可复用同一套读取代码处理两种模型输出

### Claude's Discretion
- `simulate_voi_batch` 的 seed 管理策略（rng 对象传递方式）
- `voi_stop_check` 和 `dt_stop_check` 是否应该放在 optimal.py 还是 voi.py
- 输入校验的具体实现细节

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### 模型文档
- `docs/model_updated.md` — 完整数学模型定义，§八（停止规则）、§九（选择规则）、§十（拟合流程）
- `docs/procedural_design_updated.md` — 代码实现设计文档，§4.6（停止与选择）、§5.2（单 trial 前向）、§8（仿真流程）
- `docs/task.md` — 任务描述

### 代码库参考
- `model/voi.py` — Phase 1 交付：single_node_voi, all_node_voi, voi_argmax, compute_posterior_sigma（新增模块的直接依赖）
- `model/core.py` — obs_noise_sq(), bayesian_update(), fixation_scores(), fixation_prob(), decision_certainty(), stop_probability(), compute_path_stats(), choice_prob()（共享核心）
- `model/forward.py` — init_belief(), _get_update_params(), run_trial_forward_raw()（共享初始化和参数提取）
- `model/simulate.py` — simulate_trial(), simulate_batch()（猴子仿真的签名和返回格式参考）
- `model/constants.py` — NODE_COUNT, PATH_COUNT, EXP_CLIP, EPS, LOG_EPS（数值保护常量）
- `model/utils.py` — safe_log(), softmax(), node_to_internal/external(), normalize_model_spec()（工具函数）
- `model/__init__.py` — 公共 API 导出模式

### Phase 1 上下文
- `.planning/phases/01-voi-closed-form/01-CONTEXT.md` — Phase 1 决策（VOI 度量定义、函数签名、返回值设计等）
- `.planning/phases/01-voi-closed-form/VERIFICATION.md` — Phase 1 验证结果

### 研究参考
- `.planning/research/SUMMARY.md` — 综合研究结论
- `.planning/research/PITFALLS.md` — 陷阱 #5（对比条件一致性）、#6（公平对比条件）、#8（global_scaling 语义断裂）

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/voi.py` — Phase 1 刚交付的 4 个 VOI 函数：optimal.py 的核心依赖
- `model/core.bayesian_update()` — 信念更新核心，SIM-03 要求最优 agent 必须调用此函数
- `model/core.compute_path_stats()` — 从节点 belief 派生路径 belief
- `model.core.decision_certainty()` — 计算 D_t，dt_stop_check 的输入
- `model.forward.init_belief()` — 共享初始化流程
- `model.forward._get_update_params()` — 从 explore_params + model_spec 提取 sigma_min/alpha_obs
- `model.simulate.simulate_trial()` — 猴子模型仿真的签名和返回格式，optimal.py 应对齐

### Established Patterns
- 纯函数无状态：simulate_voi_trial 内部维护循环状态（mu/sigma/current_fixation），但封装在局部变量中
- 参数传递：explore_params dict + model_spec 透传，与猴子模型一致
- 返回值：dict 格式，包含完整轨迹数据
- seed 管理：通过 seed 参数创建 rng 对象，保证可重复性

### Integration Points
- `optimal.py` 导入 `voi.py` 的 all_node_voi, voi_argmax, compute_posterior_sigma
- `optimal.py` 导入 `core.py` 的 bayesian_update, compute_path_stats, decision_certainty
- `optimal.py` 导入 `forward.py` 的 init_belief, _get_update_params
- `__init__.py` 需更新 — 添加 optimal.py 的公开函数导出
- Phase 4 对比分析脚本将同时消费 optimal.py 和 simulate.py 的输出

</code_context>

<specifics>
## Specific Ideas

- 用户明确指出 cost_per_fixation 需要有值但不一定知道怎么选，Phase 3 扫描是确定方式
- 最优 agent 的仿真输出必须与猴子模型对齐，便于直接对比
- voi_path_probs 只用于对比分析，确定性选择走 voi_choose_path

</specifics>

<deferred>
## Deferred Ideas

None — 讨论保持在 Phase 2 范围内

</deferred>

---

*Phase: 2-optimal-agent-strategy*
*Context gathered: 2026-05-07*
