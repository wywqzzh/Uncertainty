# 技术栈分析 — VOI 最优 Agent 与仿真验证管道

> 针对 Uncertainty 项目 v1（最优 agent）与 v2（仿真验证）里程碑的技术栈决策。
> 聚焦：现有栈是否足够？需要什么新依赖？每个建议附带置信度。

---

## 1. 现有技术栈概览

| 组件 | 版本 | 用途 |
|------|------|------|
| Python | 3.10 | 语言运行时 |
| NumPy | 1.26.4 | 数组运算、线性代数 |
| SciPy | 1.14.1 | 优化器（L-BFGS-B, differential_evolution）、统计检验 |
| Numba | 0.60.0 | JIT 编译加速批量 NLL |
| joblib | 1.4.2 | 并行执行、.joblib 序列化 |
| matplotlib | 3.9.2 | 可视化 |

---

## 2. VOI 最优探索策略 — 现有栈是否足够？

### 结论：**现有 NumPy/SciPy 栈完全足够，无需新依赖**（置信度：95%）

#### 2.1 为什么不需要专门的 VOI/信息论库

1. **问题结构极其有限**：14 个离散注视候选节点，8 条合法路径。每次决策是从 14 个选项中选 1 个，状态空间由 (μ, σ) 两支 14 维向量组成。这不是需要值迭代或 MDP 求解器的大规模连续 POMDP——它是 **有限视野、有限动作、解析后验** 的 myopic VOI 问题。

2. **信息增益可解析计算**：当前模型的贝叶斯更新是高斯-高斯共轭，后验方差更新公式已知（`bayesian_update` 中 σ_new = σ_old · σ_obs / √(σ_old² + σ_obs²)）。期望信息增益（EIG）= 注视前后的期望熵减，在解析高斯后验下可 **封闭形式** 计算，无需蒙特卡洛采样或变分推断。

3. **Myopic VOI 足以满足研究需求**：项目研究的核心问题是最优 agent 与猴子行为的上下界对比，不是求解全局最优规划策略。单步 myopic VOI（每步选 EIG 最大的节点）已经是树状任务中的标准做法（Wilson et al., 2021; Lieder et al., 2014），且计算量 O(14) 每步，完全在 NumPy 能力范围内。

4. **已有基础设施完善**：`bayesian_update()`、`compute_path_stats()`、距离矩阵、合法路径均已实现。VOI 只需在这些函数上构建一个 `argmax` 决策规则，替换现有的 softmax 采样。

#### 2.2 具体实现路径

```
核心函数：expected_information_gain(mu, sigma, dist_matrix, sigma_min, alpha_obs) → 14-dim vector
  - 对每个候选节点 j，模拟注视后的后验方差（解析公式，无需实际采样 reward）
  - 计算 EIG_j = H(σ_before) - E_μ[H(σ_after_j)]
  - 返回 14 个节点的 EIG 向量

决策规则：voi_fixation_choice(eig_vector) → int (argmax)
  - 直接 argmax，打破平局用 distance 权重（更近优先）

停止规则：optimal_stopping(mu_path, sigma_path, theta_stop) → bool
  - 可复用现有 decision_certainty() + 阈值判断
  - 或基于路径价值差的置信区间准则

路径选择：optimal_choice(mu_path) → int (argmax)
  - 直接 argmax，无 softmax
```

#### 2.3 不需要的东西及原因

| 排除项 | 原因 |
|--------|------|
| POMDP 求解器（pomdp_py, SARSOP） | 14 节点 × 有限视野的 myopic VOI 不需要值迭代；全局最优的 DP 求解在此问题中不必要，myopic 已足够作为上界基线 |
| 信息论专用库（dit, pyitlib） | EIG 计算在解析高斯后验下是初等运算（log, sqrt），无需通用离散/连续分布的互信息估计器 |
| 贝叶斯优化库（BoTorch, GPyOpt） | 这些用于黑箱函数优化，而我们的 agent 是在已知模型结构内做决策，不是在未知函数上做采集 |
| PyMC / Stan | 不需要概率编程框架——模型是前向仿真，不是后验推断 |
| 强化学习库（Gymnasium, Stable Baselines） | 最优策略通过解析 VOI 计算，不需要学习 |

---

## 3. 最优停止规则 — 实现选择

### 结论：**基于现有 `decision_certainty` 的确定性阈值 + 解析置信区间准则**（置信度：85%）

#### 3.1 方案对比

| 方案 | 实现复杂度 | 理论最优性 | 推荐度 |
|------|-----------|-----------|--------|
| A. 确定性 D_t 阈值 | 低（复用现有函数） | myopic 意义下合理 | ★★★ |
| B. 贝叶斯最优停止（SPRT/Bayes factor） | 中 | 更正式 | ★★ |
| C. 1-step lookahead VOI 停止 | 中 | 与 VOI 探索一致 | ★★★★ |

**推荐方案 C**：停止条件 = "继续探索的期望信息增益价值 < 停止成本"。这与 VOI 探索策略在理论框架上统一——探索和停止都是同一个 EIG 量的决策，只是阈值不同。具体地：
- 若 `max(EIG_j) < threshold`，停止探索
- threshold 可以是固定常数（简单），或与路径价值差相关的自适应阈值（更优）
- 这样 exploration 和 stopping 共享同一个 EIG 计算模块，代码复用最大化

---

## 4. 仿真验证管道 — 行为分布对比

### 结论：**现有 SciPy 统计模块基本足够；可视化的对比图可用 matplotlib 实现，无新依赖**（置信度：90%）

#### 4.1 需要对比的行为分布

| 行为指标 | 数据类型 | 对比方法 | 可用工具 |
|---------|---------|---------|---------|
| 探索长度分布 | 离散计数 | KS 检验 + 频率直方图 | `scipy.stats.ks_2samp` + matplotlib |
| 注视概率分布 | 离散概率（14 维） | χ² 检验 + 热力图 | `scipy.stats.chisquare` + matplotlib |
| 路径选择分布 | 离散概率（8 维） | χ² 检验 + 条形图 | `scipy.stats.chisquare` + matplotlib |
| 不确定性轨迹 | 连续时序 | 均值±CI 带状图 | NumPy + matplotlib |

#### 4.2 统计检验方法

1. **离散分布（注视概率、路径选择）**：
   - `scipy.stats.chisquare`：卡方拟合优度检验。注意：当某些类别期望频数 < 5 时需要合并或用 Fisher 精确检验
   - `scipy.stats.ks_2samp`：对探索长度（整数值但样本量大时可作为连续处理）
   - **不需要**：排列检验（permutation test）虽然更灵活，但标准 χ²/KS 在此已足够

2. **连续分布（不确定性轨迹）**：
   - 逐时间步计算模拟 vs 真实的均值与置信区间
   - matplotlib `fill_between` 画 CI band
   - **不需要**：时间序列对齐算法（因为试次长度不同需要截断/对齐，但这只是数组切片操作）

3. **效果量度量**：
   - Cohen's w（离散分布效果量）：可手写，公式简单
   - 需注意：仅报告 p 值不够，大样本下即使微小差异也显著；效果量更重要

#### 4.3 实现路径

```python
# 核心函数签名（示意）
def compare_exploration_length(real_lengths, sim_lengths) -> dict:
    """KS 检验 + 效果量 + 直方图"""

def compare_fixation_distribution(real_fix_counts, sim_fix_counts) -> dict:
    """χ² 检验 + 效果量 + 热力图"""

def compare_path_choice(real_path_counts, sim_path_counts) -> dict:
    """χ² 检验 + 效果量 + 条形图"""

def compare_uncertainty_trajectory(real_D_seqs, sim_D_seqs) -> dict:
    """均值 ± CI 对比图"""
```

所有函数均可纯 NumPy + SciPy + matplotlib 实现，无需新依赖。

---

## 5. 信息论计算 — 是否需要专用库？

### 结论：**不需要信息论专用库，手写解析公式即可**（置信度：95%）

#### 5.1 计算需求分析

本项目的信息论计算核心是 **高斯分布的熵** 和 **高斯观测的期望信息增益**：

- 高斯熵：`H(σ) = 0.5 * log(2πe * σ²)` — NumPy 一行
- 条件熵（注视后的期望熵）：利用高斯-高斯共轭的解析方差更新公式 — NumPy 几行
- EIG = H(before) - E[H(after)] — 两个标量之差

这些都是初等运算。`scipy.stats.entropy` 虽提供 Shannon 熵，但仅支持离散分布输入，对高斯连续分布的手写公式更直接且数值更稳定。

#### 5.2 不推荐的库

| 库 | 排除原因 |
|----|---------|
| dit (discrete information theory) | 面向通用离散分布的信息论计算，过重；我们的 EIG 是解析的 |
| pyitlib | 同上，且依赖链复杂 |
| NPEET (non-parametric entropy) | kNN 估计器，用于无模型的互信息估计；我们有模型，用解析公式 |
| scikit-learn 的 mutual_info_* | 基于 kNN 的非参数估计，不适用于已知分布的解析计算 |

---

## 6. 依赖决策总结

### 需要新增的依赖：**零**

所有 v1（VOI agent）和 v2（仿真验证）功能均可在现有 NumPy + SciPy + matplotlib 栈上实现。

### 原因

1. **问题规模小**：14 节点、8 路径、有限视野。毫无"大数据"或"高维"特征。
2. **模型结构已知**：高斯共轭更新 → 解析 VOI，无需采样/变分方法。
3. **统计标准**：χ²、KS 检验是 50 年前的方法，SciPy 原生支持。
4. **项目约束**：CLAUDE.md 明确"不引入新大型依赖"，研究代码风格。

### 唯一可能考虑的未来依赖（当前不推荐引入）

| 未来可能 | 场景 | 当前判断 |
|---------|------|---------|
| scipy.stats.wasserstein_distance | 若需 Wasserstein 距离做分布对比 | SciPy 1.0+ 已包含，随时可用 |
| scipy.stats.energy_distance | 若需能量距离 | SciPy 1.7+ 已包含 |
| numpyro / JAX | 若需大规模贝叶斯推断（v3+ 神经元分析） | 当前不需要 |

---

## 7. 实现模式建议

### 7.1 VOI Agent 模块结构

```
model/
├── voi_agent.py     # 新增：VOI 探索 + 最优停止 + 确定性选择
├── voi_core.py      # 新增：EIG 计算核心函数
└── [现有文件不变]
```

**为什么不放在现有 core.py 中？** 因为 VOI agent 是与猴子模型并列的"另一个 agent"，不是对现有模型的扩展。独立的模块保持职责清晰，避免在 core.py 中耦合两种决策逻辑。

### 7.2 验证管道模块结构

```
scripts/
├── 3.validate_simulation.py   # 新增：仿真 vs 真实 行为分布对比
└── [现有脚本不变]
```

**验证逻辑放 scripts/ 而非 model/？** 是的。验证是 I/O 密集的（读数据、画图、输出报告），不是核心数学。符合项目"核心逻辑放 model/，I/O 和 CLI 放 scripts/"的约定。

### 7.3 代码风格

- 继续过程式纯函数风格（无类）
- 所有新函数带类型标注
- 复用现有 `safe_log`、`safe_softmax` 等数值稳定性工具
- Numba JIT：EIG 计算如果成为性能瓶颈（批量仿真时），可考虑 JIT 加速，但 14 节点的计算不太可能需要

---

## 8. 风险与缓解

| 风险 | 严重度 | 缓解措施 |
|------|--------|---------|
| Myopic VOI 不是全局最优 | 低 | 研究文献显示 myopic 策略在此类任务中接近全局最优；如需可后加 2-step lookahead |
| EIG 计算数值不稳定 | 中 | 复用 `safe_log`；方差极小时需要 clip；现有 `EXP_CLIP` / `LOG_EPS` 机制足够 |
| 行为分布对比统计功效不足 | 中 | 使用效果量而非仅 p 值；透视报告 CI 而非单点 |
| 注视概率分布稀疏（某些节点极少被注视） | 中 | χ² 检验合并低频类别；或用 Fisher 精确检验 |

---

*最后更新：2026-05-06*
*研究依据：项目代码分析 + SciPy/NumPy 文档 + 计算认知神经科学标准实践*
