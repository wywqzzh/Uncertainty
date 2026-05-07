---
wave: 1
depends_on: []
files_modified:
  - model/voi.py
  - model/optimal.py
  - model/__init__.py
autonomous: true
requirements:
  - VOI-02
---

# Phase 3 Plan 3.1: 非短视 VOI（2-step 前瞻）

实现 2-step 前瞻 VOI 函数 `two_step_voi` 和统一入口 `voi_depth_argmax`，
作为 myopic VOI 偏差的上界参考，量化"短视假设"的信息损失。

## Task 1: 实现 two_step_voi 函数

<read_first>
  - model/voi.py (现有 all_node_voi, compute_posterior_sigma, voi_argmax 的签名和实现)
  - model/constants.py (NODE_COUNT=14, DIST_MATRIX_DIM=15)
  - model/core.py (obs_noise_sq 返回值语义)
  - .planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md (D-01/D-02/D-03/D-05 决策)
</read_first>

<action>
在 `model/voi.py` 中新增 `two_step_voi` 函数，签名：

```python
def two_step_voi(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
```

实现逻辑（严格遵循 D-01/D-02/D-03）：

1. 输入校验：与 all_node_voi 完全一致（mu shape, sigma shape & >0, dist_matrix shape, sigma_min > 0, alpha_obs > 0）
2. 先计算 first-step VOI：调用 `all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)` 得到 first_voi(14,)
3. 对每个候选第一步注视 j=1..14：
   a. 调用 `compute_posterior_sigma(j, sigma, dist_matrix, sigma_min, alpha_obs)` 得到 sigma_new(14,) — D-02: 完全解析，不采样 r
   b. 调用 `all_node_voi(mu, sigma_new, dist_matrix, sigma_min, alpha_obs)` 得到 second_voi(14,) — D-03: 在后验 σ 上计算 2nd step VOI。注意 mu 不变（myopic VOI 只依赖 σ）
   c. 2nd step 最大信息增益：`max_k_delta_H = float(np.max(second_voi))` — D-01: 取 argmax
   d. 2-step EIG: `eig_two_step[j-1] = first_voi[j-1] + max_k_delta_H`
4. 返回 ndarray(14,) float64 — 每个第一步的 2-step 累积 EIG

Docstring 要求：
- 中文 docstring，Google 风格
- 公式：EIG(j) = ΔH_j + max_k ΔH_k|j
- 说明第二步取 argmax（非期望值，D-01 确认）
- 说明后验 σ 通过 compute_posterior_sigma 计算（D-02），完全解析
- 标注计算量 O(14²)=196 次内部调用，预计 < 10ms（D-05）
</action>

<acceptance_criteria>
  - `grep -n "def two_step_voi" model/voi.py` 返回匹配行
  - `grep -n "compute_posterior_sigma" model/voi.py` 至少出现 2 处（原始 1 处 + two_step_voi 内调用）
  - `grep -n "EIG(j) = " model/voi.py` 或 `grep -n "argmax" model/voi.py` 确认 2nd step argmax 逻辑在 docstring 中
  - 函数返回 shape=(14,) 的 ndarray，所有值 ≥ 对应的 1-step VOI 值
</acceptance_criteria>

## Task 2: 实现 voi_depth_argmax 统一入口

<read_first>
  - model/voi.py (刚实现的 two_step_voi，现有 all_node_voi, voi_argmax)
  - .planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md (D-04: depth=1 → myopic, depth=2 → 2-step)
</read_first>

<action>
在 `model/voi.py` 中新增 `voi_depth_argmax` 函数，签名：

```python
def voi_depth_argmax(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
    depth: int = 1,
) -> int:
```

实现逻辑（D-04）：
1. 输入校验：depth ∈ {1, 2}，不合法抛 ValueError
2. depth=1：直接调用 `voi_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs)` 并返回结果
3. depth=2：
   a. 调用 `two_step_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)` 得到 eig_two_step(14,)
   b. best_internal = int(np.argmax(eig_two_step)) — 0-based
   c. 返回 `node_to_external(best_internal)` — 1-based
4. 平局打破：np.argmax 返回编号最小的节点（与 voi_argmax 一致）

Docstring 要求：
- 中文 docstring，Google 风格
- 说明 depth=1 退化为 myopic（调用 voi_argmax），depth=2 走 2-step 前瞻
- 标注返回值为 1-based 索引
</action>

<acceptance_criteria>
  - `grep -n "def voi_depth_argmax" model/voi.py` 返回匹配行
  - `grep -n "depth" model/voi.py` 匹配到 voi_depth_argmax 函数体内
  - depth=1 时返回值与 voi_argmax 完全一致
  - depth=2 时返回值为 1-based int（范围 [1, 14]）
  - 非法 depth（如 0, 3, -1）抛出 ValueError
</acceptance_criteria>

## Task 3: 修改 simulate_voi_trial 支持 depth 参数

<read_first>
  - model/optimal.py (simulate_voi_trial 当前实现，注视选择逻辑在第 364 行附近)
  - model/voi.py (voi_depth_argmax 签名)
  - .planning/phases/03-nonmyopic-voi-cost-sweep/03-CONTEXT.md (D-07: --depth 1/2 flag)
</read_first>

<action>
修改 `model/optimal.py` 中的 `simulate_voi_trial`：

1. 在函数签名中添加 `depth: int = 1` 参数（在 max_steps 之后）
2. 在参数校验部分添加：`depth not in (1, 2)` 时抛 ValueError
3. 在探索循环中，将注视选择行（当前 `next_fixation = voi_argmax(...)`）替换为：
   ```python
   next_fixation = voi_depth_argmax(mu, sigma, dist_matrix, sigma_min_explore, alpha_obs_explore, depth=depth)
   ```
4. 从 `model.voi` 导入 `voi_depth_argmax`（添加到现有 import 行）

修改 `model/optimal.py` 中的 `simulate_voi_batch`：

1. 在函数签名中添加 `depth: int = 1` 参数
2. 将 depth 透传给 `simulate_voi_trial(depth=depth)`
3. 在参数校验部分添加：`depth not in (1, 2)` 时抛 ValueError

Docstring 更新：
- simulate_voi_trial: 添加 depth 参数说明（depth=1 为 myopic，depth=2 为 2-step 前瞻）
- simulate_voi_batch: 同上
</action>

<acceptance_criteria>
  - `grep -n "depth" model/optimal.py` 匹配到 simulate_voi_trial 和 simulate_voi_batch 函数签名
  - `grep -n "voi_depth_argmax" model/optimal.py` 返回匹配行（导入和使用）
  - `grep -n "voi_argmax" model/optimal.py` 不再出现在使用处（仅保留在 import 中用于向后兼容或移除）
  - depth=1 时 simulate_voi_trial 输出与修改前完全一致
  - depth=2 时 simulate_voi_trial 正常运行无报错
</acceptance_criteria>

## Task 4: 更新 model/__init__.py 导出

<read_first>
  - model/__init__.py (当前导出列表和 __all__)
  - model/voi.py (新增的 two_step_voi, voi_depth_argmax)
</read_first>

<action>
在 `model/__init__.py` 中：
1. 在 `from .voi import (...)` 行添加 `two_step_voi, voi_depth_argmax`
2. 在 `__all__` 列表中添加 `"two_step_voi", "voi_depth_argmax"`
</action>

<acceptance_criteria>
  - `grep -n "two_step_voi" model/__init__.py` 返回匹配行
  - `grep -n "voi_depth_argmax" model/__init__.py` 返回匹配行
  - `python -c "from model import two_step_voi, voi_depth_argmax"` 无报错
</acceptance_criteria>

## Task 5: 编写 2-step VOI 单元测试

<read_first>
  - tests/test_voi.py (现有测试结构和风格)
  - model/voi.py (two_step_voi, voi_depth_argmax 实现)
  - model/core.py (obs_noise_sq)
  - model/geometry.py (build_geometry)
  - model/optimal.py (simulate_voi_trial 的 depth 参数)
  - tests/test_optimal.py (现有测试结构和 _STANDARD_EXPLORE_PARAMS)
</read_first>

<action>
在 `tests/test_voi.py` 中添加以下测试类：

### TestTwoStepVoi

1. `test_two_step_voi_shape`: 返回 shape=(14,) float64
2. `test_two_step_geq_myopic`: 对每个 j, two_step_voi[j-1] ≥ all_node_voi[j-1]（信息量只增不减）
3. `test_two_step_argmax_may_differ`: 构造特定参数使得 2-step 最优节点 ≠ 1-step 最优节点：
   - 使用非均匀 sigma，使中心节点 myopic VOI 高但辐射后远端信息增益低，
     而边缘节点 myopic VOI 稍低但辐射后第二步信息增益更高
   - 如果在默认参数下两者一致，通过：
     a. 先验证 all_node_voi 和 two_step_voi 的 argmax 结果
     b. 若一致则跳过（在 docstring 中标注"默认参数下可能无差异"）
     c. 尝试不同参数配置（sigma 不均匀：部分极大 10.0，部分极小 0.1）
4. `test_two_step_timing`: 14 节点计算耗时 < 100ms（使用 time.perf_counter）
5. `test_two_step_nonnegative`: 所有值 ≥ 0
6. `test_two_step_finite`: 无 NaN/Inf

### TestVoiDepthArgmax

1. `test_depth1_equals_voi_argmax`: depth=1 返回值与 voi_argmax 完全一致
2. `test_depth2_returns_1based_int`: depth=2 返回 int ∈ [1, 14]
3. `test_invalid_depth_raises`: depth=0, depth=3, depth=-1 抛出 ValueError
4. `test_depth2_in_simulation`: 在 simulate_voi_trial(depth=2) 中验证注视选择使用 2-step VOI

### TestDepthInSimulation（添加到 tests/test_optimal.py）

1. `test_depth2_trial_completes`: simulate_voi_trial(depth=2) 正常完成，输出包含全部键
2. `test_depth2_batch_completes`: simulate_voi_batch(depth=2) 正常完成
3. `test_depth2_different_from_depth1`: 在相同参数下 depth=1 和 depth=2 的 fixation_seq 可能不同（若 2-step argmax 节点不同）；若相同则标注"默认参数下一致"
4. `test_depth2_belief_consistency`: depth=2 时 belief 更新仍与猴子模型一致（SIM-03）
5. `test_invalid_depth_raises_in_trial`: depth=0 抛 ValueError
6. `test_invalid_depth_raises_in_batch`: depth=99 抛 ValueError
</action>

<acceptance_criteria>
  - `grep -n "class TestTwoStepVoi" tests/test_voi.py` 返回匹配行
  - `grep -n "class TestVoiDepthArgmax" tests/test_voi.py` 返回匹配行
  - `grep -n "class TestDepthInSimulation" tests/test_optimal.py` 返回匹配行
  - `python -m unittest tests.test_voi -v` 全部绿色通行
  - `python -m unittest tests.test_optimal -v` 全部绿色通行
  - `grep -n "two_step_geq_myopic" tests/test_voi.py` 确认不等式测试存在
  - `grep -n "depth1_equals_voi_argmax" tests/test_voi.py` 确认退化测试存在
</acceptance_criteria>

## Verification

```bash
# 激活环境
conda activate uncertainty

# 导入验证
python -c "from model import two_step_voi, voi_depth_argmax; print('Import OK')"

# 功能验证：2-step VOI ≥ myopic VOI
python -c "
import numpy as np
from model import build_geometry, all_node_voi, two_step_voi, voi_depth_argmax
geom = build_geometry(l=1.0)
mu = np.full(14, 3.5, dtype=np.float64)
sigma = np.full(14, 3.0, dtype=np.float64)
myopic = all_node_voi(mu, sigma, geom['dist_matrix'], 0.05, 1.0)
ts = two_step_voi(mu, sigma, geom['dist_matrix'], 0.05, 1.0)
assert ts.shape == (14,), f'shape wrong: {ts.shape}'
assert np.all(ts >= myopic - 1e-12), f'two_step < myopic: max diff = {np.max(myopic - ts)}'
# depth=1 与 voi_argmax 一致
from model import voi_argmax
best_1 = voi_argmax(mu, sigma, geom['dist_matrix'], 0.05, 1.0)
best_d1 = voi_depth_argmax(mu, sigma, geom['dist_matrix'], 0.05, 1.0, depth=1)
assert best_1 == best_d1, f'depth=1 mismatch: {best_1} vs {best_d1}'
# depth=2 返回 1-based int
best_d2 = voi_depth_argmax(mu, sigma, geom['dist_matrix'], 0.05, 1.0, depth=2)
assert isinstance(best_d2, int) and 1 <= best_d2 <= 14, f'depth=2 bad result: {best_d2}'
print('All two_step_voi checks passed')
"

# simulate_voi_trial depth 测试
python -c "
from model import simulate_voi_trial, build_geometry
import numpy as np
geom = build_geometry(l=1.0)
params = {
    'sigma_prior': 3.0, 'sigma_min_init': 0.05, 'alpha_obs_init': 1.0,
    'sigma_min_explore': 0.05, 'alpha_obs_explore': 1.0, 'mu_prior': 3.5,
    'beta_v': 0.5, 'beta_u': -1.0, 'beta_d': 0.1,
    'beta_side': 0.0, 'beta_switch': 0.0,
    'beta_class1': 0.0, 'beta_class2': 0.0, 'beta_class3': 0.0,
}
rewards = np.array([3,1,5,2,6,4,1,3,2,5,4,1,6,2], dtype=np.float64)
r1 = simulate_voi_trial(params, rewards, geom, cost_per_fixation=0.1, depth=1, max_steps=10)
r2 = simulate_voi_trial(params, rewards, geom, cost_per_fixation=0.1, depth=2, max_steps=10)
assert 'fixation_seq' in r1 and 'fixation_seq' in r2
print('depth simulation OK')
"

# 运行全部测试
python -m unittest tests.test_voi tests.test_optimal -v
```

## must_haves

- two_step_voi 实现：EIG(j) = ΔH_j + max_k ΔH_k|j，后验 σ 由 compute_posterior_sigma 计算（D-02），第二步取 argmax（D-01）
- voi_depth_argmax 实现：depth=1 退化为 voi_argmax（D-04），depth=2 走 2-step
- 2-step VOI 值 ≥ 对应 1-step VOI 值（信息量只增不减的数学不变量）
- simulate_voi_trial/batch 支持 depth 参数（D-07: 同一脚本支持 myopic + 2-step）
- __init__.py 导出 two_step_voi, voi_depth_argmax
- 全部测试绿色通行
