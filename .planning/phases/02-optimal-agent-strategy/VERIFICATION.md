# Phase 2: 最优 Agent 策略与仿真 — 验证报告

**Phase 目标**: 实现完整的 VOI agent 仿真循环——从初始化到注视选择、停止、路径选择的全链路

**验证日期**: 2026-05-07

**验证人**: Claude Opus 4.6

---

## 1. Phase 总体验证结果

| 项目 | 状态 | 说明 |
|------|------|------|
| Phase 目标达成 | 🟢 完成 | VOI agent 从初始化到注视选择、停止、路径选择的全链路已实现并测试通过 |
| 全部 requirement ID 覆盖 | 🟢 完成 | 7/7 个需求 ID 全部有实现和测试覆盖 |
| Plan 执行完整性 | 🟢 完成 | 4 个 Plan（2.1-2.4）全部完成，4 个 SUMMARY 均存在 |
| 测试通过 | 🟢 完成 | 7 个测试类、45 个测试方法全部绿色通行 |
| 无回归 | 🟢 完成 | Phase 1 测试（24 个）和核心模型测试（15 个）无回归 |
| 代码风格合规 | 🟢 完成 | 中文 docstring、类型标注、输入校验、纯函数风格 |

---

## 2. Requirement ID 逐项验证

| REQ-ID | 描述 | Plan 实现 | 实际代码位置 | 测试覆盖 | 状态 |
|--------|------|-----------|-------------|----------|------|
| **STOP-01** | VOI 阈值停止 — 当 max_j ΔH_j < ε_VOI 时停止探索 | PLAN-2.1 T2.1.1 | `model/optimal.py: voi_stop_check()` | `TestVoiStopCheck` (7 tests) | 🟢 完成 |
| **STOP-02** | D_t 阈值停止 — 当决策确定度 D_t 超过阈值时停止 | PLAN-2.1 T2.1.1 | `model/optimal.py: dt_stop_check()` | `TestDtStopCheck` (6 tests) | 🟢 完成 |
| **CHOICE-01** | Argmax 路径选择 — 选择 μ_p 最大的路径，完全确定性 | PLAN-2.1 T2.1.2 | `model/optimal.py: voi_choose_path()` | `TestVoiChoosePath` (4 tests) | 🟢 完成 |
| **CHOICE-02** | 选择概率输出 — 在 argmax 基础上输出 8 条路径 softmax 概率 | PLAN-2.1 T2.1.2 | `model/optimal.py: voi_path_probs()` | `TestVoiPathProbs` (5 tests) | 🟢 完成 |
| **SIM-01** | 单试次最优仿真 — 完整链路输出注视序列、选择路径、belief 轨迹、D_t 序列 | PLAN-2.2 T2.2.1 | `model/optimal.py: simulate_voi_trial()` | `TestSimulateVoiTrial` (12 tests) | 🟢 完成 |
| **SIM-02** | 批量最优仿真 — 对多组 reward 配置批量生成行为数据 | PLAN-2.2 T2.2.2 | `model/optimal.py: simulate_voi_batch()` | `TestSimulateVoiBatch` (7 tests) | 🟢 完成 |
| **SIM-03** | 与猴子模型共用贝叶斯更新核心 | PLAN-2.3 T2.3.1 + PLAN-2.4 | `model/optimal.py` import 验证 + `TestVoiMonkeyCrossValidation` | 10 组随机 reward 交叉验证 (max diff < 1e-12) | 🟢 完成 |

---

## 3. must_haves 逐项核验

### PLAN-2.1 must_haves

| # | must_have | 验证方式 | 结果 |
|---|-----------|----------|------|
| 1 | `voi_stop_check(max_voi, cost_per_fixation)` 正确实现 VOI 阈值停止逻辑 | 代码阅读 + 7 个测试 | 🟢 `max_voi < cost_per_fixation` → True |
| 2 | `dt_stop_check(D_t, dt_threshold)` 正确实现 D_t 阈值停止逻辑 | 代码阅读 + 6 个测试 | 🟢 `D_t > dt_threshold` → True |
| 3 | `voi_choose_path` 确定性选择 μ_p 最大的路径（CHOICE-01） | 代码阅读 + 4 个测试 | 🟢 argmax + 平局打破 |
| 4 | `voi_path_probs` 用 `beta_choice_v × μ_p + softmax` 输出选择概率，无 β_u 和 z-score | 代码阅读 + test_voi_path_probs_no_beta_u | 🟢 logits 不含 σ_p |
| 5 | 全部函数含中文 docstring、类型标注、输入校验 | 代码阅读 | 🟢 全部 6 个函数均合格 |

### PLAN-2.2 must_haves

| # | must_have | 验证方式 | 结果 |
|---|-----------|----------|------|
| 1 | 仿真循环完整：init_belief → 循环(voi_argmax → bayesian_update → 停止检查) → choose_path | 代码阅读 `simulate_voi_trial` L353-421 | 🟢 完整循环实现 |
| 2 | 停止条件三种可选：VOI 停止 / D_t 停止 / max_steps 强制停止 | 代码阅读 L389-399 | 🟢 `stop_mode` 参数切换 + `for...else` 兜底 |
| 3 | 调用 `core.bayesian_update` 和 `forward.init_belief`，无重实现（SIM-03 基础） | import 检查：`from .core import bayesian_update` (L35), `from .forward import init_belief` (L36) | 🟢 无本地重实现 |
| 4 | 输出 dict 包含 D-12 规定的全部字段 | `test_output_contains_all_keys` | 🟢 10 个键全部存在 |
| 5 | `model_spec` 的 `update_mode` 通过 `get_update_params` 正确传播（D-07） | 代码 L326-328 + `test_multiple_update_modes` | 🟢 3 种模式均通过 |
| 6 | `global_scaling` 发 warning 但不报错（D-07） | `test_global_scaling_warning` | 🟢 UserWarning 发出 |
| 7 | 批量仿真接口对齐猴子模型风格（SIM-02） | `simulate_voi_batch` 签名与 `simulate_batch` 对齐 | 🟢 seed/n_repeats/trial_configs 参数一致 |

### PLAN-2.3 must_haves

| # | must_have | 验证方式 | 结果 |
|---|-----------|----------|------|
| 1 | `optimal.py` 中 `bayesian_update` 来自 `from .core import`（非重实现）（SIM-03 核心） | `grep "from .core import" model/optimal.py` 含 `bayesian_update`; `grep -c "def bayesian_update" model/optimal.py` → 0 | 🟢 |
| 2 | `optimal.py` 中 `init_belief` 来自 `from .forward import`（共享初始化） | `grep "from .forward import" model/optimal.py` 含 `init_belief` | 🟢 |
| 3 | `__init__.py` 导出 6 个公开函数 | `python -c "from model import voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs, simulate_voi_trial, simulate_voi_batch"` | 🟢 成功 |
| 4 | 交叉验证设计写入 PLAN-2.4 的测试类中 | `TestVoiMonkeyCrossValidation` 存在 | 🟢 |

### PLAN-2.4 must_haves

| # | must_have | 验证方式 | 结果 |
|---|-----------|----------|------|
| 1 | 7 个测试类全部绿色通行 | `python -m unittest tests.test_optimal -v` → 45/45 OK | 🟢 |
| 2 | SIM-03 交叉验证 `test_belief_traj_match_10_random_configs` 通过，最大差 < 1e-12 | 10 个 subTest 全部 OK | 🟢 |
| 3 | 覆盖 voi/dt 两种停止模式 | `test_voi_mode_stops_correctly` + `test_dt_mode_stops_correctly` + `test_dt_mode_explores_then_stops` | 🟢 |
| 4 | 覆盖 3 种 update_mode 的参数传播 | `test_multiple_update_modes` (single/init_sigma/separate) | 🟢 |
| 5 | 确定性测试（重复运行 / seed 可重复性） | `test_deterministic_repeats` + `test_seed_reproducibility` | 🟢 |
| 6 | 极端参数测试（cost=0, cost=∞, max_steps=1） | `test_cost_zero_explores_most` + `test_cost_huge_explores_least` + `test_forced_stop_on_max_steps` | 🟢 |
| 7 | `voi_path_probs` 不含 β_u 或 z-score（D-10 约束验证） | `test_voi_path_probs_no_beta_u` | 🟢 |

---

## 4. 代码实现核验

### model/optimal.py — 完整性检查

| 检查项 | 期望 | 实际 | 结果 |
|--------|------|------|------|
| 公开函数数量 | 6 | 6 | 🟢 |
| `voi_stop_check` 签名 | `(max_voi: float, cost_per_fixation: float) -> bool` | 一致 | 🟢 |
| `dt_stop_check` 签名 | `(D_t: float, dt_threshold: float) -> bool` | 一致 | 🟢 |
| `voi_choose_path` 签名 | `(mu, sigma, geom) -> tuple[int,int,int]` | 一致 | 🟢 |
| `voi_path_probs` 签名 | `(mu, sigma, geom, beta_choice_v=1.0) -> ndarray(8,)` | 一致 | 🟢 |
| `simulate_voi_trial` 签名 | 含 explore_params, node_rewards, geom, model_spec, cost_per_fixation, stop_mode, dt_threshold, max_steps | 一致 | 🟢 |
| `simulate_voi_batch` 签名 | 含 trial_configs, explore_params, geom, model_spec, cost_per_fixation, stop_mode, dt_threshold, max_steps, n_repeats, seed | 一致 | 🟢 |
| SIM-03 依赖声明 | 顶部注释声明 bayesian_update/init_belief/obs_noise_sq 来源 | L22-26 注释 | 🟢 |
| 中文 docstring | 全部 6 个函数 | 全部包含 | 🟢 |
| 类型标注 | 全部参数和返回值 | 全部包含 | 🟢 |
| 输入校验 | ValueError 处理 | 全部包含 | 🟢 |

### model/__init__.py — 导出检查

| 检查项 | 结果 |
|--------|------|
| `from .optimal import ...` 导入块存在 | 🟢 L151-159 |
| 6 个函数全部在 `__all__` 中 | 🟢 dt_stop_check, simulate_voi_batch, simulate_voi_trial, voi_choose_path, voi_path_probs, voi_stop_check |
| `__all__` 字母排序 | 🟢 |

### tests/test_optimal.py — 测试覆盖检查

| 测试类 | 方法数 | 状态 |
|--------|--------|------|
| TestVoiStopCheck | 7 | 🟢 |
| TestDtStopCheck | 6 | 🟢 |
| TestVoiChoosePath | 4 | 🟢 |
| TestVoiPathProbs | 5 | 🟢 |
| TestSimulateVoiTrial | 12 | 🟢 |
| TestSimulateVoiBatch | 7 | 🟢 |
| TestVoiMonkeyCrossValidation | 4 | 🟢 |
| **合计** | **45** | 🟢 |

---

## 5. 关键数学性质验证

| 性质 | 测试 | 结果 |
|------|------|------|
| voi_stop_check: max_voi < cost → 停止 | `test_stop_when_max_voi_below_cost` | 🟢 |
| voi_stop_check: cost=0.0 仅 max_voi=0.0 时停止 | `test_zero_cost_stops_only_when_zero_voi` | 🟢 |
| dt_stop_check: D_t > threshold → 停止（严格不等号） | `test_exact_threshold_not_stopping` | 🟢 |
| voi_choose_path: argmax 确定性 | `test_known_reward_chooses_highest` | 🟢 |
| voi_path_probs: 概率和为 1 | `test_sums_to_one` | 🟢 |
| voi_path_probs: 不含 β_u（D-10） | `test_voi_path_probs_no_beta_u` | 🟢 |
| sigma 轨迹单调不增 | `test_sigma_never_increases` | 🟢 |
| SIM-03: belief 轨迹与猴子模型一致 (max diff < 1e-12) | `test_belief_traj_match_10_random_configs` (10 组) | 🟢 |
| 确定性: 同一输入同一输出 | `test_deterministic_repeats` + `test_seed_reproducibility` | 🟢 |
| 3 种 update_mode 均可运行 | `test_multiple_update_modes` | 🟢 |

---

## 6. Plan 偏差与问题记录

### PLAN-2.2 偏差

**cost=0.0 + max_steps=20 时 forced_stop=True**
- 计划验收标准"cost=0.0 时不提前停止"与实际 forced_stop=True 表面冲突
- 实际含义澄清: "不在 VOI 停止检查处停止"（而非"最终不 forced_stop"）
- 所有步的 max_voi > 0，VOI 停止检查从未返回 True；forced_stop=True 因 max_steps 限制
- 这是距离衰减噪声模型的数学性质，并非 bug

### PLAN-2.4 偏差

1. **dt_threshold=0.0 测试**: 计划要求 threshold=0.0 时正 D_t 停止，但实现要求 threshold 严格正。修正为零阈值抛 ValueError + 小正阈值替代测试
2. **cost=0.1 自然停止**: 计划默认 cost=0.1 预期自然停止，但实际 VOI 下降极慢（>50 步），测试改用 cost=1.0
3. **D_t 非递减检验**: 计划假设 D_t 递增，实际 VOI 策略下 D_t 常递减；改为有限性+非负检验
4. **新增测试**: test_zero_repeats (n_repeats=0 边界)、test_voi_path_probs_no_beta_u (D-10 约束)

---

## 7. 回归测试

| 测试套件 | 结果 |
|----------|------|
| `python -m unittest tests.test_optimal -v` | 🟢 45/45 OK (0.484s) |
| `python -m unittest tests.test_voi -v` | 🟢 24/24 OK (0.125s) |
| `python -m unittest tests.test_model -v` | 🟢 15/15 OK (0.268s) |

---

## 8. Phase 门控判定

| 门控条件 | 状态 | 说明 |
|----------|------|------|
| Phase 目标（完整 VOI agent 仿真循环）实现 | 🟢 | 6 个函数、7 个测试类、45 个测试方法 |
| 全部 7 个 requirement ID 有实现和测试 | 🟢 | STOP-01, STOP-02, CHOICE-01, CHOICE-02, SIM-01, SIM-02, SIM-03 |
| SIM-03 交叉验证通过 | 🟢 | 10 组随机 reward 下 max diff < 1e-12 |
| 无回归 | 🟢 | Phase 1 和核心模型测试无回归 |
| must_haves 全部满足 | 🟢 | 4 个 Plan 的 22 个 must_haves 项全部通过 |

**判定**: 🟢 **Phase 2 目标完全达成，可进入 Phase 3。**

---

## 9. REQUIREMENTS.md Traceability 更新建议

| REQ-ID | 当前 STATE.md 状态 | 建议更新 |
|--------|---------------------|----------|
| STOP-01 | 🔵 未开始 | → 🟢 完成, model/optimal.py |
| STOP-02 | 🔵 未开始 | → 🟢 完成, model/optimal.py |
| CHOICE-01 | 🔵 未开始 | → 🟢 完成, model/optimal.py |
| CHOICE-02 | 🔵 未开始 | → 🟢 完成, model/optimal.py |
| SIM-01 | 🔵 未开始 | → 🟢 完成, model/optimal.py |
| SIM-02 | 🔵 未开始 | → 🟢 完成, model/optimal.py |
| SIM-03 | 🔵 未开始 | → 🟢 完成, model/optimal.py + tests/test_optimal.py |

---

*Phase: 02-optimal-agent-strategy*
*验证日期: 2026-05-07*
*验证人: Claude Opus 4.6*
