---
wave: 2
depends_on:
  - 1.1
files_modified:
  - model/voi.py
autonomous: true
requirements:
  - VOI-01
---

# Phase 1 Plan 1.2: 数值稳定性与边界条件处理

在 Plan 1.1 实现的核心函数基础上，加固数值稳定性处理：
确保极端参数组合（高 α_obs、极小/极大 σ_prior、零距离对角线）下无 NaN/Inf，
并添加完整的输入校验。

## Task 1: 强化 compute_posterior_sigma 的数值保护

<read_first>
  - model/voi.py (当前 compute_posterior_sigma 实现)
  - model/core.py (bayesian_update 中的方差裁剪模式)
</read_first>

<action>
修改 `compute_posterior_sigma` 函数，增加以下数值保护：

1. **1/σ² 下溢保护**：当 sigma_sq 极小时（< 1e-100），1/sigma_sq 可能溢出为 inf。
   使用 np.where 保护：
   ```python
   prec_prior = np.where(sigma_sq < 1e-100, 0.0, 1.0 / sigma_sq)
   prec_obs = np.where(noise_sq < 1e-100, 0.0, 1.0 / noise_sq)
   prec_total = prec_prior + prec_obs
   sigma_sq_new = np.where(prec_total > 0, 1.0 / prec_total, 1e-16)
   ```
2. **σ_new ≤ σ_old 不变量检查**（debug 用）：在 docstring 中断言更新后 σ 不增——这是贝叶斯更新的数学性质，违反则说明数值问题
3. **σ_new 裁剪到 ≥ EPS (1e-12)**：与 core.py bayesian_update 保持一致，防止下游 log(σ) 产生 -inf
</action>

<acceptance_criteria>
  - `grep -n "prec_prior" model/voi.py` 或 `grep -n "1e-100" model/voi.py` 确认精度计算有保护
  - `grep -n "prec_total" model/voi.py` 确认总和精度有保护
  - 以下极端参数组合无 NaN/Inf：
    ```python
    # sigma_prior=1e-10, sigma_min=1e-8, alpha_obs=0.5
    sigma_tiny = np.full(14, 1e-10)
    post = compute_posterior_sigma(1, sigma_tiny, dist_matrix, 1e-8, 0.5)
    assert np.all(np.isfinite(post))
    # sigma_prior=1e6
    sigma_huge = np.full(14, 1e6)
    post = compute_posterior_sigma(1, sigma_huge, dist_matrix, 0.05, 0.5)
    assert np.all(np.isfinite(post)) and np.all(post > 0)
    ```
</acceptance_criteria>

## Task 2: 强化 single_node_voi 的 log 空间计算

<read_first>
  - model/voi.py (当前 single_node_voi 实现)
  - model/utils.py (safe_log 的实现细节：裁剪到 LOG_EPS=1e-300)
</read_first>

<action>
修改 `single_node_voi` 函数，增加以下数值保护：

1. **log 空间优化**：当前 `0.5 * safe_log(1.0 + ratio)` 在 ratio 很大时 `1.0 + ratio` 可能失去精度。
   改用 `np.log1p` 实现的 safe 版本：
   ```python
   # 对未跳过节点：IG_i = 0.5 * log(1 + ratio_i)
   # 当 ratio 较小时 np.log1p 更精确，当 ratio 较大时直接 log(ratio) 即可
   # 乘以 0.5 可以用 safe_log 或直接 np.log1p
   ig_values = 0.5 * np.log1p(np.clip(ratio, 0.0, 1e6))  # clip 上限防止 log1p 内部溢出
   ```
   注意：np.log1p 对 ratio < 1e6 的值精确度优于 log(1+x)；当 ratio > 1e6 时已跳过
   所以 clip 上限 1e6 是安全的。

2. **σ_i 极小时 ratio 可能极大**：已有 skip_mask (ratio > 1e6) 处理，确认 skip 逻辑覆盖 sigma_sq 裁剪到 1e-16 后的所有极值情况

3. **全跳过时返回 0.0**：若所有 14 个节点的 ratio 都 > 1e6（表示当前注视点信息量已极低），VOI = 0.0
</action>

<acceptance_criteria>
  - `grep -n "log1p" model/voi.py` 确认使用 np.log1p
  - `grep -n "clip" model/voi.py` 确认 ratio 有裁剪保护
  - 高 alpha_obs 测试无 NaN/Inf：
    ```python
    sigma = np.full(14, 3.0)
    # alpha_obs=0.5 会导致远端节点 σ_obs 极大
    v = single_node_voi(1, mu, sigma, dist_matrix, 0.05, 0.5)
    assert np.isfinite(v) and v >= 0
    ```
</acceptance_criteria>

## Task 3: 强化 all_node_voi 的向量化数值保护

<read_first>
  - model/voi.py (当前 all_node_voi 实现)
  - model/voi.py (Task 2 修改后的 single_node_voi)
</read_first>

<action>
修改 `all_node_voi` 函数，同步 single_node_voi 的数值保护：

1. **向量化 log1p**：将 `safe_log(1.0 + ...)` 替换为 `np.log1p(np.clip(ratio, 0.0, 1e6))`
2. **ratio clip 对齐**：clip 上限 1e6，与 skip_mask 阈值一致
3. **结果 clip**：最终 voi_values 用 `np.clip(voi_values, 0.0, None)` 确保非负
4. **全零 mu + 全等 sigma 测试**：添加 docstring 中的示例说明在这种输入下 VOI 仅由距离决定，中心节点 VOI 最大
</action>

<acceptance_criteria>
  - `grep -n "np.clip(voi_values" model/voi.py` 确认结果非负裁剪存在
  - 全等 sigma + 全零 mu 测试通过：
    ```python
    mu_zero = np.zeros(14)
    sigma_equal = np.full(14, 3.0)
    voi = all_node_voi(mu_zero, sigma_equal, dist_matrix, 0.05, 1.0)
    # 中心节点（距离其他节点最近）应有最大 VOI
    # 验证所有 VOI 值非负且有限
    assert np.all(np.isfinite(voi)) and np.all(voi >= 0)
    ```
</acceptance_criteria>

## Task 4: 完善输入校验

<read_first>
  - model/voi.py (所有已有函数)
  - model/utils.py (as_float64_vector, validate_fixation_node 的校验模式)
  - model/core.py (obs_noise_sq 和 bayesian_update 的入口校验风格)
</read_first>

<action>
为所有 4 个公开函数补全输入校验，对齐 core.py 的校验风格：

1. `compute_posterior_sigma` 和 `single_node_voi` 的校验：
   - `j`: 1 ≤ j ≤ NODE_COUNT (对齐 fixation_seq 的 1-based 约定，不是 0-based)
   - `mu`: 调用 `as_float64_vector(mu, NODE_COUNT, "mu")` 校验 shape 和有限性
   - `sigma`: 同上 + `np.all(sigma > 0)` 严格正校验
   - `dist_matrix`: shape=(DIST_MATRIX_DIM, DIST_MATRIX_DIM) 校验
   - `sigma_min > 0`, `alpha_obs > 0`

2. `all_node_voi` 和 `voi_argmax` 的校验：
   - 与 single_node_voi 相同的 mu/sigma/dist_matrix/sigma_min/alpha_obs 校验
   - voi_argmax 不重复校验（内部调用 all_node_voi 已校验）

3. 错误消息格式统一：`f"parameter_name must ..., got {value}."`
</action>

<acceptance_criteria>
  - `grep -n "as_float64_vector" model/voi.py` 确认使用标准校验工具
  - `grep -n "sigma_min must be positive" model/voi.py` 确认 sigma_min 校验
  - `grep -n "alpha_obs must be positive" model/voi.py` 确认 alpha_obs 校验
  - `grep -n "dist_matrix must have shape" model/voi.py` 确认距离矩阵校验
  - 输入不合法时抛出 ValueError：
    ```python
    try:
        single_node_voi(0, mu, sigma, dist_matrix, 0.05, 1.0)  # j=0 不合法(1-based)
        assert False, "Should raise ValueError"
    except ValueError:
        pass
    try:
        single_node_voi(15, mu, sigma, dist_matrix, 0.05, 1.0)  # j=15 超界
        assert False, "Should raise ValueError"
    except ValueError:
        pass
    ```
</acceptance_criteria>

## Verification

```bash
# 极端参数组合无 NaN/Inf
python -c "
import numpy as np
from model import build_geometry, single_node_voi, all_node_voi, voi_argmax, compute_posterior_sigma
geom = build_geometry(l=1.0)
dm = geom['dist_matrix']

# 场景 1: 极小 sigma + 高 alpha_obs
mu = np.full(14, 3.5)
sigma_tiny = np.full(14, 1e-10)
v = single_node_voi(1, mu, sigma_tiny, dm, 1e-8, 0.5)
assert np.isfinite(v) and v >= 0, f'Failed tiny sigma: {v}'

# 场景 2: 极大 sigma
sigma_huge = np.full(14, 1e6)
v = single_node_voi(1, mu, sigma_huge, dm, 0.05, 0.5)
assert np.isfinite(v) and v > 0, f'Failed huge sigma: {v}'

# 场景 3: 全批量极端参数
all_v = all_node_voi(mu, sigma_tiny, dm, 1e-8, 0.5)
assert np.all(np.isfinite(all_v)) and np.all(all_v >= 0), f'Failed batch tiny: {all_v}'

# 场景 4: compute_posterior_sigma 极端参数
post = compute_posterior_sigma(1, sigma_tiny, dm, 1e-8, 0.5)
assert np.all(np.isfinite(post)) and np.all(post > 0), f'Failed post tiny: {post}'

print('All numerics checks passed')
"
```

## must_haves

- 所有极端参数组合下无 NaN/Inf：σ=1e-10, σ=1e6, α_obs=0.5, σ_min=1e-8
- 使用 np.log1p 替代 safe_log(1+x) 提升精度
- 1/σ² 精度计算有 underflow 保护（σ² < 1e-100 时精度设为 0）
- ratio > 1e6 早期跳过返回 IG ≈ 0
- 输入校验覆盖 j/mu/sigma/dist_matrix/sigma_min/alpha_obs，格式与 core.py 一致
- all_node_voi 结果保证 ≥ 0
