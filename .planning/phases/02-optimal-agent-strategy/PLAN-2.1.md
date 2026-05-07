---
wave: 1
depends_on: []
files_modified: [model/optimal.py]
autonomous: true
requirements: [STOP-01, STOP-02, CHOICE-01, CHOICE-02]
---

# Plan 2.1: 停止与选择策略

实现 VOI agent 的停止检查函数和路径选择函数。这些函数被 `simulate_voi_trial` 在仿真循环中调用。

## Tasks

<task id="T2.1.1" title="实现 voi_stop_check 和 dt_stop_check 停止检查函数">
<read_first>
- model/optimal.py（创建新文件）
- model/voi.py（理解 all_node_voi / voi_argmax 的签名）
- model/core.py（理解 decision_certainty 的签名和 D_t 定义）
- model/constants.py（NODE_COUNT, PATH_COUNT）
</read_first>

<actions>
- 在 `model/optimal.py` 顶部写入 `from __future__ import annotations` 和中文模块 docstring
- 导入：`from .voi import all_node_voi, voi_argmax`，`from .core import bayesian_update, compute_path_stats, decision_certainty`，`from .forward import get_update_params, init_belief`，`from .constants import NODE_COUNT, PATH_COUNT`，`from .utils import normalize_model_spec, softmax`
- 实现 `voi_stop_check(max_voi: float, cost_per_fixation: float) -> bool`：
  - 当 `max_voi < cost_per_fixation` 时返回 `True`（停止），否则返回 `False`
  - 输入校验：`cost_per_fixation < 0` 抛 ValueError；`max_voi` 必须 >= 0
  - 边界情况：`cost_per_fixation == 0.0` 时仅在 `max_voi == 0.0` 时停止
  - docstring：中文，标注"cost_per_fixation 实际值应由 Phase 3 成本扫描确定"
- 实现 `dt_stop_check(D_t: float, dt_threshold: float) -> bool`：
  - 当 `D_t > dt_threshold` 时返回 `True`（停止），否则返回 `False`
  - 输入校验：`dt_threshold` 必须 > 0，`D_t` 必须 >= 0
  - docstring：中文，标注"D_t 由 core.decision_certainty 计算"
</actions>

<acceptance_criteria>
- `grep -q "def voi_stop_check" model/optimal.py`
- `grep -q "def dt_stop_check" model/optimal.py`
- `grep -q "from .core import bayesian_update, compute_path_stats, decision_certainty" model/optimal.py`
- `grep -q "from .forward import get_update_params, init_belief" model/optimal.py`
- `voi_stop_check(max_voi=0.01, cost_per_fixation=0.05)` → True
- `voi_stop_check(max_voi=0.01, cost_per_fixation=0.001)` → False
- `voi_stop_check(max_voi=0.0, cost_per_fixation=0.0)` → True
- `dt_stop_check(D_t=0.95, dt_threshold=0.9)` → True
- `dt_stop_check(D_t=0.85, dt_threshold=0.9)` → False
</acceptance_criteria>
</task>

<task id="T2.1.2" title="实现 voi_choose_path 和 voi_path_probs 路径选择函数">
<read_first>
- model/optimal.py（刚创建的文件，追加内容）
- model/core.py（compute_path_stats 和 choice_prob 的实现方式）
- model/geometry.py（LEGAL_PATHS 格式：list of tuple(int,int,int)）
- CONTEXT.md D-08/09/10/11（选择概率构造规范）
</read_first>

<actions>
- 实现 `voi_choose_path(mu: np.ndarray, sigma: np.ndarray, geom: dict) -> tuple[int, int, int]`：
  - 从 geom 取 `path_indices` (ndarray(8,3) int64) 和 `legal_paths` (list of tuple)
  - 调用 `compute_path_stats(mu, sigma, path_indices)` 得到 `mu_path, sigma_path`
  - 用 `np.argmax(mu_path)` 找到 value 最大的路径索引
  - 返回 `legal_paths[best_idx]`（tuple[int,int,int]，1-based 节点编号）
  - 平局打破：`np.argmax` 返回第一个最大值（编号最小的路径）
  - docstring：中文，标注"确定性选择，不走 softmax 采样"
- 实现 `voi_path_probs(mu: np.ndarray, sigma: np.ndarray, geom: dict, beta_choice_v: float = 1.0) -> np.ndarray`：
  - 调用 `compute_path_stats(mu, sigma, path_indices)` 得到 `mu_path`
  - 计算 logits：`S_p = beta_choice_v * mu_path`（仅 value 权重，无 uncertainty 权重，无 z-score 归一化）
  - 返回 `softmax(S_p)`（ndarray(8,)，和为 1）
  - docstring：中文，标注"准最优概率，仅用于与猴子模型行为分布对比。确定性选择请用 voi_choose_path()"
  - 标注"D-10: 不使用 z-score 归一化，不引入 β_u"
</actions>

<acceptance_criteria>
- `grep -q "def voi_choose_path" model/optimal.py`
- `grep -q "def voi_path_probs" model/optimal.py`
- `voi_choose_path` 对已知 reward 配置返回 1-based tuple[int,int,int]
- `voi_path_probs` 输出 shape=(8,)，`sum ≈ 1.0`（容差 1e-12）
- `voi_path_probs` 的 argmax 索引与 `voi_choose_path` 的路径索引一致
- `voi_path_probs` 中不出现 `beta_choice_u` 或 `zscore` 相关调用
</acceptance_criteria>
</task>

## Verification

1. `python -c "from model.optimal import voi_stop_check, dt_stop_check, voi_choose_path, voi_path_probs"` 无报错
2. 在标准几何 `build_geometry(l=1.0)` 和均匀 belief `mu=3.5, sigma=3.0` 下，四个函数均返回合理值
3. `voi_stop_check(max_voi=0.01, cost=0.05)` → True；`cost=0.001` → False
4. `dt_stop_check(D_t=0.95, threshold=0.9)` → True；`threshold=0.99` → False
5. `voi_path_probs` 输出和为 1.0，argmax 与 `voi_choose_path` 一致

## must_haves

1. `voi_stop_check(max_voi, cost_per_fixation)` 正确实现 VOI 阈值停止逻辑
2. `dt_stop_check(D_t, dt_threshold)` 正确实现 D_t 阈值停止逻辑
3. `voi_choose_path` 确定性选择 μ_p 最大的路径（CHOICE-01）
4. `voi_path_probs` 用 `beta_choice_v × μ_p + softmax` 输出选择概率，无 β_u 和 z-score（CHOICE-02, D-08/09/10）
5. 全部函数含中文 docstring、类型标注、输入校验
