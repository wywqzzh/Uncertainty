---
wave: 3
depends_on:
  - 1.1
  - 1.2
files_modified:
  - tests/test_voi.py
autonomous: true
requirements:
  - VOI-01
---

# Phase 1 Plan 1.3: 单元测试 tests/test_voi.py

为 model/voi.py 的全部 4 个公开函数编写全面的单元测试：
- 闭式解 vs 高斯-厄米特数值积分验证
- 距离单调性、边界条件、极端参数、update_mode 覆盖

## Task 1: 创建 tests/test_voi.py 骨架和 TestMyopicVOI

<read_first>
  - model/voi.py (全部 4 个公开函数的签名、行为和 docstring)
  - model/core.py (obs_noise_sq 和 bayesian_update 的行为)
  - model/forward.py (init_belief, get_update_params 的签名)
  - tests/test_model.py (现有测试风格和 fixture 模式)
  - model/geometry.py (build_geometry 的返回值结构)
</read_first>

<action>
创建 `tests/test_voi.py`，包含 `TestMyopicVOI` 类：

1. `setUp`：构建几何（`build_geometry(l=1.0)`）、标准测试参数（mu=full(14, 3.5), sigma=full(14, 3.0), sigma_min=0.05, alpha_obs=1.0）

2. 测试方法：

   a. `test_single_node_voi_positive`：验证 single_node_voi(j=1, ...) 返回 > 0 的 float
   
   b. `test_single_node_voi_vs_numerical_integration`：**核心验证**
      - 使用 scipy.stats.hermite 的 20 点高斯-厄米特求积验证闭式解
      - 数值积分逻辑：
        - 对注视节点 j，采样 20 个 r_j 值（高斯-厄米特节点），权重 w_k
        - 对每个 r_k，执行完整 bayesian_update(mu, sigma, j, r_k_vec, ...) 得到 (mu_new, sigma_new)
        - 计算 KL_i = 0.5*(log(sigma_new_i^2/sigma_i^2) + sigma_i^2/sigma_new_i^2 + (mu_new_i-mu_i)^2/sigma_new_i^2 - 1)
        - EIG(k) = Σ_i KL_i(obj_dim=14)
        - 对 k=1..10 求期望：VOI_numerical = Σ_k w_k * EIG(k) / sqrt(pi)
      - 断言 `abs(VOI_analytical - VOI_numerical) / max(VOI_analytical, 1e-15) < 1e-8`
      - 测试至少 3 个不同 j 值（1, 7, 14）
   
   c. `test_voi_decreases_with_distance`：距离单调性
      - 选择注视中心节点 j_center（如节点 1）
      - 对所有 i=1..14，计算 node_i 到 j_center 的距离
      - 验证在"刚更新过 j_center 后"的信念下，all_node_voi 的值中 j_center 的 VOI 最低（已注视 → σ 最小 → VOI ≈ 0）
      - 即：compute_posterior_sigma(j_center, sigma, ...) 得到 sigma_new，再 all_node_voi(mu, sigma_new, ...) 中 j_center 的 VOI 应最小

   d. `test_single_node_voi_zero_when_sigma_tiny`：
      - 当 sigma 全部极小 (1e-10) 且 sigma_min 也很小 (1e-8)
      - ratio = noise_sq / sigma_sq 极大，大部分节点被跳过
      - VOI 应接近 0 或确切为 0
</action>

<acceptance_criteria>
  - `grep -n "class TestMyopicVOI" tests/test_voi.py` 返回匹配行
  - `grep -n "test_single_node_voi_vs_numerical_integration" tests/test_voi.py` 返回匹配行
  - `grep -n "hermite\|gauss_hermite" tests/test_voi.py` 返回匹配（确认使用数值积分）
  - `grep -n "test_voi_decreases_with_distance" tests/test_voi.py` 返回匹配行
  - 闭式解与数值积分误差 < 1e-8（测试中断言存在）
</acceptance_criteria>

## Task 2: 实现 TestAllNodeVOI

<read_first>
  - model/voi.py (all_node_voi, voi_argmax)
  - tests/test_voi.py (已有 TestMyopicVOI)
</read_first>

<action>
在 `tests/test_voi.py` 中添加 `TestAllNodeVOI` 类：

1. `setUp`：与 TestMyopicVOI 共享相同 fixture

2. 测试方法：

   a. `test_all_node_voi_shape`：all_node_voi 返回 shape=(14,)
   
   b. `test_all_node_voi_nonnegative`：所有值 ≥ 0
   
   c. `test_all_node_voi_consistent_with_single`：
      - 对所有 14 个节点，对比 all_node_voi[j-1] 与 single_node_voi(j, ...)
      - 断言最大绝对差 < 1e-12
   
   d. `test_voi_argmax_returns_1based`：
      - voi_argmax 返回值在 [1, 14] 范围内
      - voi_argmax 返回 int 类型
   
   e. `test_voi_argmax_consistent_with_all_node_voi`：
      - best = voi_argmax(...)
      - all_v = all_node_voi(...)
      - 断言 all_v[best-1] == max(all_v)（1-based → 0-based 索引一致性确认）
   
   f. `test_equal_sigma_distance_monotonicity`：
      - 全等 sigma + 全零 mu 输入下，VOI 仅由距离结构决定
      - 中心节点（如靠近树中心、距离其他节点更近的节点）应有相对高的 VOI
      - 验证 all_node_voi 的方差 > 0（不同节点 VOI 不同，不全等）
</action>

<acceptance_criteria>
  - `grep -n "class TestAllNodeVOI" tests/test_voi.py` 返回匹配行
  - `grep -n "test_all_node_voi_consistent_with_single" tests/test_voi.py` 返回匹配行
  - `grep -n "test_voi_argmax_returns_1based" tests/test_voi.py` 返回匹配行
  - `grep -n "test_voi_argmax_consistent_with_all_node_voi" tests/test_voi.py` 返回匹配行
</acceptance_criteria>

## Task 3: 实现 TestVoiNumerics

<read_first>
  - model/voi.py (数值保护逻辑)
  - model/constants.py (EXP_CLIP, EPS, LOG_EPS)
</read_first>

<action>
在 `tests/test_voi.py` 中添加 `TestVoiNumerics` 类：

1. 测试方法：

   a. `test_high_alpha_obs_no_nan`：
      - alpha_obs=0.5（高值，远端 σ_obs 极大）
      - sigma=full(14, 3.0)
      - all_node_voi 无 NaN/Inf，所有值 ≥ 0
   
   b. `test_extreme_sigma_tiny`：
      - sigma=full(14, 1e-10), sigma_min=1e-8, alpha_obs=0.5
      - all_node_voi 无 NaN/Inf
      - compute_posterior_sigma 无 NaN/Inf，所有值 > 0
   
   c. `test_extreme_sigma_huge`：
      - sigma=full(14, 1e6), sigma_min=0.05, alpha_obs=0.5
      - VOI 应为正（高不确定度 → 高信息增益）
      - 单节点 VOI > 0
   
   d. `test_posterior_sigma_never_exceeds_prior`：
      - 对随机 sigma（np.random.uniform(0.1, 10.0, size=14)）
      - compute_posterior_sigma 的结果 ≤ sigma（逐元素）
      - 这是贝叶斯更新的数学不变量
   
   e. `test_voi_symmetry_equal_distance`：
      - 如果几何中存在到注视点距离相同的两个节点（不同的 j 位置），它们的 σ_obs 和 VOI 应相等
      - 用中心 O 作为注视点测试：所有到 O 距离相等的节点 VOI 相同
      - 使用 build_geometry(l=1.0)，取 O 到各节点距离矩阵
  
   f. `test_self_fixation_voi_lowest`：
      - 已注视节点自身 VOI 应最低
      - 模拟：先对 j=1 做一次 compute_posterior_sigma，
        再对更新后 sigma 调用 all_node_voi
        节点 1 的 VOI 应 ≤ 其他节点 VOI
</action>

<acceptance_criteria>
  - `grep -n "class TestVoiNumerics" tests/test_voi.py` 返回匹配行
  - `grep -n "test_high_alpha_obs_no_nan" tests/test_voi.py` 返回匹配行
  - `grep -n "test_extreme_sigma_tiny" tests/test_voi.py` 返回匹配行
  - `grep -n "test_posterior_sigma_never_exceeds_prior" tests/test_voi.py` 返回匹配行
  - `grep -n "test_self_fixation_voi_lowest" tests/test_voi.py` 返回匹配行
</acceptance_criteria>

## Task 4: 实现 TestVoiUpdateModes

<read_first>
  - model/voi.py (函数签名——直接参数，不传 model_spec)
  - model/forward.py (get_update_params 各 mode 的返回值)
  - tests/test_model.py (EXPLORE_PARAMS 定义)
</read_first>

<action>
在 `tests/test_voi.py` 中添加 `TestVoiUpdateModes` 类：

验证 VOI 函数在三种 update_mode 下通过正确的 (sigma_min, alpha_obs) 参数计算。

由于 VOI 函数接受直接参数 (sigma_min, alpha_obs) 而非 model_spec，
此测试验证的是**调用者侧**参数提取正确性：

1. 测试方法：

   a. `test_single_mode_params`：
      - EXPLORE_PARAMS 中 sigma_min=0.05, alpha_obs=1.0 (single 模式)
      - 调用 get_update_params(explore_params, "explore", model_spec={"update_mode":"single"})
      - 返回 (0.05, 1.0)
      - 用此参数调用 single_node_voi，确认无报错且返回正 float
   
   b. `test_init_sigma_mode_params`：
      - model_spec={"update_mode":"init_sigma"}
      - get_update_params(stage="explore") 返回 (sigma_min_explore, alpha_obs)
      - sigma_min_explore ≠ sigma_min_init
      - 用 explore 参数调用 VOI，确认行为正确
   
   c. `test_separate_mode_params`：
      - model_spec={"update_mode":"separate"}
      - get_update_params(stage="explore") 返回 (sigma_min_explore, alpha_obs_explore)
      - get_update_params(stage="init") 返回 (sigma_min_init, alpha_obs_init)
      - 确保 explore 和 init 参数不同
      - 用 explore 参数调用 VOI，确认行为正确
   
   d. `test_voi_ignores_init_params`：
      - 核心不变量：VOI 应只使用 explore 阶段参数
      - 故意修改 init 阶段参数，VOI 结果应不变
      - 证明 VOI 函数不受 init 参数影响（通过 model_spec 层面的参数分离实现）
</action>

<acceptance_criteria>
  - `grep -n "class TestVoiUpdateModes" tests/test_voi.py` 返回匹配行
  - `grep -n "test_single_mode_params" tests/test_voi.py` 返回匹配行
  - `grep -n "test_separate_mode_params" tests/test_voi.py` 返回匹配行
  - `grep -n "get_update_params" tests/test_voi.py` 返回匹配行
  - 3 种 update_mode 各至少 1 个测试
</acceptance_criteria>

## Task 5: 实现 TestComputePosteriorSigma

<read_first>
  - model/voi.py (compute_posterior_sigma 实现)
  - model/core.py (bayesian_update 的 σ 更新逻辑)
</read_first>

<action>
在 `tests/test_voi.py` 中添加 `TestComputePosteriorSigma` 类：

1. 测试方法：

   a. `test_posterior_sigma_shape`：返回 shape=(14,) float64
   
   b. `test_posterior_sigma_matches_bayesian_update_sigma`：
      - 核心验证：compute_posterior_sigma 的结果应与 bayesian_update 返回的 sigma_new 一致
      - 生成随机 node_rewards，对 j=1..14 中任取一个
      - `_, sigma_from_update = bayesian_update(mu, sigma, j, rewards, ..., sigma_min, alpha_obs)`
      - `sigma_from_helper = compute_posterior_sigma(j, sigma, ..., sigma_min, alpha_obs)`
      - 断言 `np.max(np.abs(sigma_from_update - sigma_from_helper)) < 1e-12`
      - 测试至少 3 个不同的 j 值
   
   c. `test_posterior_sigma_strictly_decreasing`：
      - 对所有 14 个注视点，compute_posterior_sigma 结果 < sigma（逐元素严格小于，除非 σ_obs → ∞）
   
   d. `test_posterior_sigma_with_known_values`：
      - 手工构造极端简单案例验证数值：
        - sigma = [1.0]*14, sigma_min=1.0, alpha_obs → 使 σ_obs(j,i=j) = σ_min = 1.0
        - 此时 σ_new² = 1/(1/1 + 1/1) = 0.5, σ_new ≈ 0.707
        - 验证 compute_posterior_sigma 返回值中自注视节点的后验 σ ≈ 0.707
</action>

<acceptance_criteria>
  - `grep -n "class TestComputePosteriorSigma" tests/test_voi.py` 返回匹配行
  - `grep -n "test_posterior_sigma_matches_bayesian_update_sigma" tests/test_voi.py` 返回匹配行
  - `grep -n "bayesian_update" tests/test_voi.py` 确认调用了 core.bayesian_update 做交叉验证
  - `grep -n "1e-12" tests/test_voi.py` 确认精度断言存在
</acceptance_criteria>

## Verification

```bash
# 运行全部 voi 测试
python -m unittest tests.test_voi -v

# 确认测试覆盖全部 4 个公开函数
python -c "
import tests.test_voi as t
classes = [t.TestMyopicVOI, t.TestAllNodeVOI, t.TestVoiNumerics, t.TestVoiUpdateModes, t.TestComputePosteriorSigma]
for cls in classes:
    methods = [m for m in dir(cls) if m.startswith('test_')]
    print(f'{cls.__name__}: {len(methods)} tests')
# 期望至少 20 个测试方法
"

# 确认现有测试仍然通过
python -m unittest discover -s tests -p "test_*.py" -v
```

## must_haves

- 5 个测试类（TestMyopicVOI, TestAllNodeVOI, TestVoiNumerics, TestVoiUpdateModes, TestComputePosteriorSigma）
- 闭式解 vs 20 点高斯-厄米特数值积分最大相对误差 < 1e-8
- compute_posterior_sigma 与 bayesian_update 的 σ 输出差 < 1e-12
- 自注视节点 VOI 最低测试通过
- 极端参数（σ=1e-10, σ=1e6, α_obs=0.5）无 NaN/Inf
- 3 种 update_mode 各至少 1 个测试
- 全部测试绿色通行：`python -m unittest tests.test_voi`
- 现有测试不被破坏：`python -m unittest discover -s tests -p "test_*.py"`
