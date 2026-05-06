---
wave: 1
depends_on: []
files_modified:
  - model/voi.py
  - model/__init__.py
autonomous: true
requirements:
  - VOI-01
---

# Phase 1 Plan 1.1: 实现 model/voi.py 核心函数

实现 myopic VOI 闭式解的四个核心函数：
- `compute_posterior_sigma()` — 注视后后验 σ 辅助函数
- `single_node_voi()` — 单节点 VOI（期望信息增益）
- `all_node_voi()` — 批量 14 节点 VOI
- `voi_argmax()` — 返回 VOI 最大的 1-based 节点索引

## Task 1: 创建 model/voi.py 模块骨架

<read_first>
  - model/core.py (obs_noise_sq, bayesian_update 的签名和数值保护模式)
  - model/utils.py (safe_log, node_to_external, as_float64_vector, validate_fixation_node)
  - model/constants.py (NODE_COUNT, DIST_MATRIX_DIM, EXP_CLIP, LOG_EPS, EPS)
</read_first>

<action>
创建 `model/voi.py`，包含以下内容：

1. 文件头：`from __future__ import annotations`，导入 numpy、constants（NODE_COUNT, DIST_MATRIX_DIM, EXP_CLIP, EPS）、utils（safe_log, as_float64_vector, node_to_external, validate_fixation_node）、core（obs_noise_sq）

2. `compute_posterior_sigma` 函数，签名：
```python
def compute_posterior_sigma(
    j: int,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
```
实现逻辑：
- 校验 j 在 [1, NODE_COUNT]，sigma shape=(14,)，dist_matrix shape=(15,15)，sigma_min > 0，alpha_obs > 0
- 调用 `obs_noise_sq(fixation_node=j, dist_matrix=dist_matrix, sigma_min=sigma_min, alpha_obs=alpha_obs)` 得到 noise_sq(14,)
- sigma_sq = np.clip(sigma**2, 1e-16, None)
- sigma_sq_new = 1.0 / (1.0/sigma_sq + 1.0/noise_sq)
- sigma_new = np.sqrt(np.clip(sigma_sq_new, 1e-16, None))
- 返回 ndarray(14,) float64

3. Docstring 要求：
- 中文 docstring，Google 风格
- 说明 VOI = ΔH = 0.5 × Σ_i log(1 + σ²_obs,i(j)/σ²_i) 是微分熵减少
- 标注 "在此高斯-高斯共轭模型下，ΔH = MI（互信息）"
- 标注 mask 扩展点："未来若引入观测遮蔽，需替换 σ²_obs 定义，VOI 公式本身不变"
</action>

<acceptance_criteria>
  - `grep -n "def compute_posterior_sigma" model/voi.py` 返回匹配行
  - `grep -n "obs_noise_sq" model/voi.py` 确认调用了 core 模块而非重实现
  - `grep -n "互信息" model/voi.py` 确认 ΔH=MI 等价性已标注
  - `grep -n "mask" model/voi.py` 确认扩展点已标注
</acceptance_criteria>

## Task 2: 实现 single_node_voi

<read_first>
  - model/voi.py (刚创建的骨架)
  - model/core.py (obs_noise_sq 的返回值语义)
  - model/utils.py (safe_log 的参数和行为)
</read_first>

<action>
在 `model/voi.py` 中实现 `single_node_voi`，签名：
```python
def single_node_voi(
    j: int,
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> float:
```

实现逻辑：
1. 输入校验：j 在 [1, NODE_COUNT]，mu shape=(14,) finite，sigma shape=(14,) finite & strictly positive，dist_matrix shape=(15,15)，sigma_min > 0，alpha_obs > 0
2. 调用 `obs_noise_sq(fixation_node=j, ...)` 得到 noise_sq(14,)
3. sigma_sq = np.clip(sigma**2, 1e-16, None)
4. 计算比值 ratio = noise_sq / sigma_sq
5. **早期跳过**：对每个 i，若 ratio[i] > 1e6，则该节点 IG_i ≈ 0（观测噪声远大于先验不确定度，信息增益可忽略），设 IG_i = 0.0
6. 对未跳过的节点：IG_i = 0.5 * safe_log(1.0 + ratio[i])
7. VOI_j = sum(IG_i for all i)
8. 返回 float(VOI_j)

注意：参数签名包含 mu 但当前 ΔH 公式不依赖 mu（仅有 σ），保留 mu 参数是为了：
- 输入校验一致性（与 bayesian_update 对齐）
- 未来 Phase 3 计算 KL 散度中的 μ 贡献项（2-step VOI 需要期望值）
- 在 docstring 中说明当前实现中 mu 仅做校验，不参与计算
</action>

<acceptance_criteria>
  - `grep -n "def single_node_voi" model/voi.py` 返回匹配行
  - `grep -n "safe_log" model/voi.py` 确认使用 safe_log 而非裸 np.log
  - `grep -n "1e6" model/voi.py` 或 `grep -n "早期跳过" model/voi.py` 确认早期跳过逻辑存在
  - `grep -c "np.log(" model/voi.py` 返回 0（不使用裸 np.log）
</acceptance_criteria>

## Task 3: 实现 all_node_voi

<read_first>
  - model/voi.py (已实现的 single_node_voi)
</read_first>

<action>
在 `model/voi.py` 中实现 `all_node_voi`，签名：
```python
def all_node_voi(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> np.ndarray:
```

实现逻辑：
1. 输入校验：与 single_node_voi 相同（mu, sigma, dist_matrix, sigma_min, alpha_obs）
2. 向量化实现——一次调用 obs_noise_sq 获取所有 14 个候选注视点的噪声矩阵：
   - 构建 noise_sq_all = ndarray(14, 14)，其中 noise_sq_all[j-1, :] = obs_noise_sq(j, ...)
   - 即对 j=1..14 循环调用 obs_noise_sq（14 次），每次得到 (14,) 向量
3. sigma_sq = np.clip(sigma**2, 1e-16, None)  # (14,)
4. ratio = noise_sq_all / sigma_sq[np.newaxis, :]  # (14, 14) broadcasting
5. 早期跳过 mask：skip_mask = ratio > 1e6
6. ig_matrix = np.where(skip_mask, 0.0, 0.5 * safe_log(1.0 + np.clip(ratio, None, 1e6)))
7. voi_values = ig_matrix.sum(axis=1)  # (14,) 每行求和
8. 返回 ndarray(14,) float64，索引 0 对应节点 1，索引 13 对应节点 14

注意：ratio 在传入 safe_log 之前也要 clip 到 1e6 防止 log(1+1e300) 这种极端值。
实际上 skip_mask 已经跳过了 ratio > 1e6 的情况，但 clip 作为防御层仍然保留。
</action>

<acceptance_criteria>
  - `grep -n "def all_node_voi" model/voi.py` 返回匹配行
  - `grep -n "obs_noise_sq" model/voi.py` 确认调用 core 模块
  - 函数返回 shape=(14,) 的 ndarray，所有值 ≥ 0
</acceptance_criteria>

## Task 4: 实现 voi_argmax

<read_first>
  - model/voi.py (已实现的 all_node_voi)
  - model/utils.py (node_to_external 的行为：0-based → 1-based)
</read_first>

<action>
在 `model/voi.py` 中实现 `voi_argmax`，签名：
```python
def voi_argmax(
    mu: np.ndarray,
    sigma: np.ndarray,
    dist_matrix: np.ndarray,
    sigma_min: float,
    alpha_obs: float,
) -> int:
```

实现逻辑：
1. 调用 `all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs)` 得到 voi_values(14,)
2. 使用 np.argmax 找到最大值索引（0-based）
3. 通过 `node_to_external` 转换为 1-based 索引
4. 平局打破：当多个节点 VOI 相同时，np.argmax 返回第一个最大值索引（最小索引），即偏向编号较小的节点——docstring 中说明此平局行为
5. 返回 int（1-based）

注：voi_argmax 不做重复的输入校验，因为 all_node_voi 内部已校验。
</action>

<acceptance_criteria>
  - `grep -n "def voi_argmax" model/voi.py` 返回匹配行
  - `grep -n "node_to_external" model/voi.py` 确认使用正确的索引转换
  - `grep -n "argmax" model/voi.py` 确认使用 np.argmax
  - 返回值为 1-based int（范围 [1, 14]）
</acceptance_criteria>

## Task 5: 更新 model/__init__.py 导出

<read_first>
  - model/__init__.py (当前导出列表和 __all__)
  - model/voi.py (刚创建的全部公开函数)
</read_first>

<action>
在 `model/__init__.py` 中：
1. 添加 `from .voi import (compute_posterior_sigma, single_node_voi, all_node_voi, voi_argmax)` 导入行
2. 在导入分组中添加注释 `# ── VOI (Value of Information) ──`
3. 将四个函数名添加到 `__all__` 列表中
</action>

<acceptance_criteria>
  - `grep -n "from .voi import" model/__init__.py` 返回匹配行
  - `grep -n "single_node_voi" model/__init__.py` 返回匹配行
  - `grep -n "all_node_voi" model/__init__.py` 返回匹配行
  - `grep -n "voi_argmax" model/__init__.py` 返回匹配行
  - `grep -n "compute_posterior_sigma" model/__init__.py` 返回匹配行
  - `python -c "from model import single_node_voi, all_node_voi, voi_argmax, compute_posterior_sigma"` 无报错
</acceptance_criteria>

## Verification

```bash
# 验证模块可以被导入
python -c "from model import single_node_voi, all_node_voi, voi_argmax, compute_posterior_sigma; print('OK')"

# 基本功能验证（使用 model 测试中的几何和参数）
python -c "
import numpy as np
from model import build_geometry, single_node_voi, all_node_voi, voi_argmax, compute_posterior_sigma
geom = build_geometry(l=1.0)
mu = np.full(14, 3.5)
sigma = np.full(14, 3.0)
# 单节点 VOI
v = single_node_voi(1, mu, sigma, geom['dist_matrix'], 0.05, 1.0)
assert isinstance(v, float) and v > 0, f'single_node_voi failed: {v}'
# 批量 VOI
all_v = all_node_voi(mu, sigma, geom['dist_matrix'], 0.05, 1.0)
assert all_v.shape == (14,), f'all_node_voi shape wrong: {all_v.shape}'
assert np.all(all_v >= 0), 'all_node_voi has negative values'
# argmax
best = voi_argmax(mu, sigma, geom['dist_matrix'], 0.05, 1.0)
assert 1 <= best <= 14, f'voi_argmax out of range: {best}'
# 后验 sigma
post_sigma = compute_posterior_sigma(1, sigma, geom['dist_matrix'], 0.05, 1.0)
assert post_sigma.shape == (14,), f'posterior sigma shape wrong: {post_sigma.shape}'
assert np.all(post_sigma <= sigma), 'posterior sigma should decrease'
print('All basic checks passed')
"
```

## must_haves

- VOI 公式正确：ΔH_j = 0.5 × Σ_i log(1 + σ²_obs,i(j) / σ²_i)，包含辐射增益（对所有 14 个节点求和）
- 调用 core.obs_noise_sq 而非重实现
- 使用 safe_log 而非裸 np.log
- 早期跳过逻辑：ratio > 1e6 时 IG ≈ 0
- voi_argmax 返回 1-based 索引
- compute_posterior_sigma 返回 ndarray(14,) 后验 σ
- docstring 标注 ΔH=MI 等价性和 mask 扩展点
- __init__.py 已导出四个公开函数
