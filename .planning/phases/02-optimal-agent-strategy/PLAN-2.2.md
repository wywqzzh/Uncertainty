---
wave: 1
depends_on: [PLAN-2.1]
files_modified: [model/optimal.py]
autonomous: true
requirements: [SIM-01, SIM-02]
---

# Plan 2.2: 单试次与批量仿真

实现 VOI agent 的单试次仿真循环和批量仿真函数。`simulate_voi_trial` 是核心函数，从初始化到注视选择、停止、路径选择的全链路。

## Tasks

<task id="T2.2.1" title="实现 simulate_voi_trial 单试次仿真">
<read_first>
- model/optimal.py（PLAN-2.1 已创建，含 stop/choose 函数）
- model/simulate.py（理解 simulate_trial 的签名、循环结构、返回格式）
- model/forward.py（init_belief、get_update_params 的签名和返回值）
- model/core.py（bayesian_update、compute_path_stats、decision_certainty 的签名）
- model/voi.py（all_node_voi、voi_argmax 的签名）
- CONTEXT.md D-05/06/07/12（仿真函数参数接口和输出格式决策）
</read_first>

<actions>
- 在 `model/optimal.py` 中实现 `simulate_voi_trial`：
- 函数签名：
  ```python
  def simulate_voi_trial(
      explore_params: dict,
      node_rewards: np.ndarray,
      geom: dict,
      model_spec: dict | None = None,
      cost_per_fixation: float = 0.1,
      stop_mode: str = "voi",
      dt_threshold: float = 1.5,
      max_steps: int = 20,
  ) -> dict:
  ```
- 内部流程：
  1. 调用 `normalize_model_spec(model_spec)` 得到 spec
  2. 若 `spec["normalization"] == "global_scaling"`，发出 `warnings.warn("VOI agent does not support global_scaling...")` 但不报错
  3. 校验 `stop_mode in ("voi", "dt")`、`cost_per_fixation >= 0`、`dt_threshold > 0`、`max_steps > 0`
  4. 提取几何数据：`dist_matrix = geom["dist_matrix"]`，`path_indices = geom["path_indices"]`，`legal_paths = list(geom["legal_paths"])`
  5. 初始化信念：`mu, sigma = init_belief(node_rewards, dist_matrix, explore_params, spec)`
  6. 提取 explore 阶段参数：`sigma_min_explore, alpha_obs_explore = get_update_params(explore_params, "explore", spec)`
  7. 计算路径层信念：`mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)`
  8. 计算 D_t：`D_t = decision_certainty(mu_path, sigma_path)`
  9. **循环前初始 VOI**：`voi_values = all_node_voi(mu, sigma, dist_matrix, sigma_min_explore, alpha_obs_explore)`，`max_voi = float(np.max(voi_values))`
  10. 记录初始轨迹到列表容器
  11. 检查初始停止条件（cost=∞ 等极端场景下 step 0 即可停止）
  12. 探索循环（for step in range(max_steps)）：
      - 选择注视：`next_fixation = voi_argmax(mu, sigma, dist_matrix, sigma_min_explore, alpha_obs_explore)`（返回 1-based int）
      - 追加 `next_fixation` 到 `fixation_seq`
      - 贝叶斯更新：`mu, sigma = bayesian_update(mu, sigma, next_fixation, node_rewards, dist_matrix, sigma_min_explore, alpha_obs_explore)`
      - 更新路径层信念和 D_t
      - 计算当前步 VOI：`voi_values = all_node_voi(mu, sigma, dist_matrix, sigma_min_explore, alpha_obs_explore)`
      - 记录轨迹
      - 停止检查：
        - `stop_mode == "voi"` → `voi_stop_check(float(np.max(voi_values)), cost_per_fixation)`
        - `stop_mode == "dt"` → `dt_stop_check(D_t, dt_threshold)`
      - 若停止则 break
  13. 若循环正常结束（未 break），`forced_stop = True`
  14. 路径选择：`chosen_path = voi_choose_path(mu, sigma, geom)`
  15. 选择概率：`choice_probs = voi_path_probs(mu, sigma, geom)`
  16. 将列表转换成 ndarray：
      - `mu_traj`: ndarray(T+1, 14)
      - `sigma_traj`: ndarray(T+1, 14)
      - `mu_path_traj`: ndarray(T+1, 8)
      - `sigma_path_traj`: ndarray(T+1, 8)
      - `D_t_seq`: ndarray(T+1,)
      - `voi_seq`: list[ndarray(14,)] — 保持为 list（每步长度不同时更灵活，实际都是 14）
  17. 返回 dict（键名按 CONTEXT.md D-12）：
      - `fixation_seq: list[int]`、`chosen_path: tuple[int,int,int]`、`forced_stop: bool`
      - `mu_traj, sigma_traj, mu_path_traj, sigma_path_traj, D_t_seq`
      - `voi_seq: list[ndarray(14,)]`
      - `choice_probs: ndarray(8,)`
- docstring：详细中文注释，解释循环逻辑和停止条件三选一机制
</actions>

<acceptance_criteria>
- `grep -q "def simulate_voi_trial" model/optimal.py`
- `grep -q "init_belief" model/optimal.py`
- `grep -q "bayesian_update" model/optimal.py`（调用 core.bayesian_update 而非重实现）
- `grep -q "all_node_voi" model/optimal.py`
- `grep -q "voi_argmax" model/optimal.py`
- `grep -q "voi_stop_check" model/optimal.py`
- `grep -q "dt_stop_check" model/optimal.py`
- `grep -q "voi_choose_path" model/optimal.py`
- `grep -q "get_update_params" model/optimal.py`
- 仿真返回 dict 包含键：`fixation_seq, chosen_path, forced_stop, mu_traj, sigma_traj, mu_path_traj, sigma_path_traj, D_t_seq, voi_seq, choice_probs`
- `mu_traj.shape[1] == 14`，`sigma_traj.shape[1] == 14`
- `mu_path_traj.shape[1] == 8`，`sigma_path_traj.shape[1] == 8`
- `len(fixation_seq) + 1 == len(D_t_seq)`
- `len(voi_seq) == len(D_t_seq)`
- `cost_per_fixation=0.0` 时不提前停止（纯信息驱动，直到所有节点 VOI=0）
- `cost_per_fixation=1e6` 时 force_stop=True（仅探索极少步就触及 max_steps）
- `stop_mode="dt"` 和 `stop_mode="voi"` 两种模式均可正常运行
- `global_scaling` 模式下发出 warning 但不报错
</acceptance_criteria>
</task>

<task id="T2.2.2" title="实现 simulate_voi_batch 批量仿真">
<read_first>
- model/optimal.py（刚追加 simulate_voi_trial）
- model/simulate.py（simulate_batch 的签名和 seed 管理方式）
</read_first>

<actions>
- 实现 `simulate_voi_batch`：
  ```python
  def simulate_voi_batch(
      trial_configs: list[dict],
      explore_params: dict,
      geom: dict,
      model_spec: dict | None = None,
      cost_per_fixation: float = 0.1,
      stop_mode: str = "voi",
      dt_threshold: float = 1.5,
      max_steps: int = 20,
      n_repeats: int = 1,
      seed: int = 0,
  ) -> list[dict]:
  ```
  - `trial_configs` 是 list[dict]，每个 dict 含 `node_rewards` 键（ndarray(14,)）
  - seed 管理与猴子模型一致：`rng = np.random.default_rng(seed)` 但 **VOI agent 无随机性**，seed 仅用于未来可能引入的随机成分（如 stochastic VOI tie-breaking），当前纯确定性
  - 对每个 `trial_config` × `n_repeats` 次，调用 `simulate_voi_trial`，收集结果
  - 因 VOI agent 纯确定性，同一 `trial_config` 的 `n_repeats` 次结果完全相同——这是数学性质
  - 返回 `list[dict]`
- docstring：中文，标注"当前实现为纯确定性，n_repeats > 1 时同一配置输出相同结果"
</actions>

<acceptance_criteria>
- `grep -q "def simulate_voi_batch" model/optimal.py`
- 返回 `list[dict]`，长度 = `len(trial_configs) * n_repeats`
- 对同一 `trial_config` + `n_repeats=5`，5 个结果 dict 的 `fixation_seq` 和 `chosen_path` 完全一致
- seed=42 两次调用产出完全一致的结果
- `trial_configs` 为空列表时返回空列表
</acceptance_criteria>
</task>

## Verification

1. `python -c "from model.optimal import simulate_voi_trial, simulate_voi_batch"` 成功
2. 标准几何 + 中等参数下，`simulate_voi_trial` 完整运行返回包含全部 10 个键的 dict
3. `cost_per_fixation=0.0` 时 agent 探索到信息耗尽（VOI 全为 0）；`cost_per_fixation=1e6` 时 forced_stop=True
4. `stop_mode="voi"` / `stop_mode="dt"` 两种模式均可运行
5. 批量仿真 n_repeats=100 在 < 5 秒内完成（单配置）
6. 与猴子模型共用 `init_belief` + `bayesian_update`，无重实现

## must_haves

1. 仿真循环完整：init_belief → 循环(voi_argmax 注视 → bayesian_update 更新 → 停止检查) → choose_path（SIM-01）
2. 停止条件三种可选：VOI 停止 / D_t 停止 / max_steps 强制停止
3. 调用 `core.bayesian_update` 和 `forward.init_belief`，无重实现（SIM-03 基础）
4. 输出 dict 包含 D-12 规定的全部字段
5. `model_spec` 的 `update_mode` 通过 `get_update_params` 正确传播（D-07）
6. `global_scaling` 发 warning 但不报错（D-07）
7. 批量仿真接口对齐猴子模型风格（SIM-02）
