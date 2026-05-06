# FEATURES.md — 最优 Agent 与仿真验证：功能特征分析

> 本文档梳理计算神经科学领域中"最优 agent"与"仿真验证"系统的典型功能，
> 按 Table Stakes / Differentiators / Anti-features 三级分类，
> 标注复杂度与依赖关系，为后续需求定义提供依据。

---

## 1. VOI 探索策略（Value of Information）

### 1.1 短视 VOI（Myopic VOI）— Table Stakes

**定义**：每步选择使期望熵减最大的注视节点，仅看一步，不考虑后续注视的级联效应。

**数学**：对候选节点 j，计算：
```
VOI(j) = H(μ, σ) - E_r[H(μ_new(r), σ_new(r))]
```
其中 H 是 14 维高斯熵之和（或等价地，总方差之和），E_r 对观测 r 在当前 belief 下求期望。

**为什么是 Table Stakes**：
- 短视 VOI 是信息论最优探索的基线，几乎所有贝叶斯主动探索论文的起点 ([Expected Information Gain](https://www.emergentmind.com/topics/expected-information-gain-eig))
- 对于本项目的有限 horizon（最多 20 步注视）+ 距离衰减更新结构，短视 VOI 已能显著优于 softmax 策略
- 实现相对简单：对 14 个候选节点分别模拟一次贝叶斯更新，计算期望熵减

**复杂度**：中。每步需对 14 个节点各做一次模拟更新（含期望值积分），总复杂度 O(steps × 14 × integration_points)。高斯-高斯模型下有闭式解，无需数值积分。

**特殊考量**：
- 距离衰减噪声模型（σ_obs² = σ_min² · exp(α·d²)）是高斯-高斯更新，VOI 的期望熵减 **有闭式解析解**，这是本项目的重要简化
- 闭式解公式：ΔH_j = 0.5 * Σ_k log(1 + σ_obs(j,k)² / σ_k²)，对 14 个节点 k 求和
- 不需要 Monte Carlo 积分，计算量可控

**依赖**：需要 `bayesian_update` 和 `obs_noise_sq` 的纯函数接口（已有）

### 1.2 非短视 VOI（Nonmyopic VOI）— Differentiator

**定义**：前瞻多步，考虑当前注视选择对后续注视效果的影响。

**为什么是 Differentiator 而非 Table Stakes**：
- 计算复杂度指数增长（14^horizon），需要树剪枝或近似
- 在距离衰减结构下，短视 VOI 与非短视 VOI 的差距可能不大（因为每次注视主要更新近处节点，级联效应弱）
- 但如果论文要讨论"规划深度对效率的影响"，非短视对比是重要的论证手段 ([Nonmyopic BO](https://arxiv.org/abs/2601.06505))

**复杂度**：高。需要序列决策树搜索或 rollout 近似。

**依赖**：依赖短视 VOI 的实现作为 1-step 特例。

### 1.3 互信息 VOI（Mutual Information）— Table Stakes（可替代期望熵减）

**定义**：VOI(j) = I(r_j; θ)，即观测 r_j 与所有节点真实奖励 θ 之间的互信息。

**与期望熵减的关系**：
- 在贝叶斯框架下，互信息 = 期望熵减（等价度量）
- 但互信息视角强调"观测与真实参数的信息关联"，而期望熵减强调"不确定性的减少"
- 论文中两种表述均可，选一种为主

**复杂度**：与短视 VOI 相同（闭式解下等价）。

---

## 2. 最优停止规则（Optimal Stopping）

### 2.1 基于决策确定度 D_t 的阈值停止 — Table Stakes

**定义**：当 D_t = max(μ_path) - second_max(μ_path) 超过阈值时停止探索。

**为什么是 Table Stakes**：
- 本项目猴子模型已经使用 D_t + sigmoid 作为停止机制
- 最优 agent 的对应物是 D_t 的硬阈值（等效于 β_s → ∞ 的 sigmoid）
- 阈值停止是 SPRT（序贯概率比检验）在多假设场景下的自然推广
- 实现极简：对比 D_t 与阈值，二值决策

**复杂度**：低。一行条件判断。

**问题**：阈值怎么确定？→ 见 2.2。

### 2.2 最优阈值计算（Cost-per-step framework）— Table Stakes

**定义**：在"探索代价 vs 选择错误代价"的框架下，找到使期望总代价最小的停止阈值。

**核心思想**：
- 每步探索有一个代价 c（时间/认知成本）
- 停止后选择非最优路径的概率产生的期望损失 = P(错误选择) × 损失量
- 最优停点 = 满足"继续探索的边际收益 ≤ 边际成本"的第一个时刻
- 等价于：max_j VOI(j) ≤ c 时停止

**实现路径**：
1. **解析法**：当 VOI 衰减到某个水平时自动停止（信息论停止条件）
2. **动态规划法**：对 belief state 做 value function backup（Bellman 方程），停止 = 终止奖励 > 继续期望值
3. **本项目推荐**：**VOI 停止条件**，即"最大 VOI < 阈值"时停止。与 VOI 探索策略天然统一，逻辑自洽。

**为什么是 Table Stakes**：
- 最优 agent 没有"停止阈值为多少"的问题是不完整的
- VOI 停止条件是信息论最优探索的自然终止条件 ([Optimal Stopping for Sequential Bayesian Experimental Design](https://arxiv.org/abs/2509.21734))

**复杂度**：中。阈值可设为固定常数（作为探索代价参数）或与剩余奖励方差关联。

**依赖**：依赖 VOI 计算（1.1）。

### 2.3 信息论停止条件（Entropy Threshold）— Differentiator

**定义**：当系统总熵 H(σ₁, ..., σ₁₄) 低于阈值时停止。

**区别于 D_t 阈值**：
- D_t 是**路径层**的确定度（价值差），关注"选哪条路"
- 熵阈值是**节点层**的确定度，关注"知不知道所有节点的值"
- 二者可能产生不同的停止时点 → 论文可做对比分析

**为什么是 Differentiator**：
- 提供了另一种"什么是最优信息获取"的定义
- 可与 D_t 阈值停止做消融实验，看哪种定义更贴近猴子行为
- 但不是必须——用一个统一的停止框架已可发表

**复杂度**：低。总熵 = Σ 0.5 log(2πe σ_k²)，直接计算。

---

## 3. 确定性路径选择（Deterministic Choice）

### 3.1 Argmax 路径选择 — Table Stakes

**定义**：选择 μ_path 最大的路径，sigma=1/β_choice → ∞ 的 softmax 极限。

**为什么是 Table Stakes**：
- 最优 agent 不应该"随机选错"——这是最优的定义
- 实现一行：`chosen_path = argmax(μ_path)`
- 是任何最优 agent 论文的最低要求

**复杂度**：极低。

### 3.2 路径期望值 Argmax（vaR-optimal）— 不同需求级别

**定义**：考虑不确定性时，选择使某个目标函数最大的路径：
- 期望最大：argmax μ_path（标准 argmax）
- 风险规避：argmax (μ_path - λ·σ_path)
- 信心最大：argmax P(path = best | belief)

**为什么是 Differentiator**：
- 标准论文只需期望 argmax
- 风险规避版可对比猴子的风险偏好偏差
- 增加一个 λ 参数，可与猴子的 β_choice 做对应分析

**复杂度**：低。加一行线性变换。

---

## 4. 仿真验证（Simulation Validation）

### 4.1 参数驱动的行为仿真 — Table Stakes

**定义**：用拟合的猴子参数（explore_params, stop_params, choice_params）调用 `simulate_trial()` 批量生成合成行为数据。

**为什么是 Table Stakes**：
- 这是 "posterior predictive check" 的计算认知科学标准实践 ([Ten simple rules for computational modeling of behavioral data](https://elifesciences.org/articles/49547))
- 没有仿真验证 = 模型不可信，无法发表
- 现有 `simulate.py` 已实现 `simulate_trial()` 和 `simulate_batch()`

**关键输出**：每个合成 trial 的注视序列、注视长度、chosen_path、belief 轨迹。

**复杂度**：低。已有代码。

**依赖**：需要拟合后的参数。

### 4.2 行为分布对比指标 — Table Stakes

这是仿真验证的核心。以下指标按重要性排序：

#### 4.2.1 探索长度分布对比 — Table Stakes（最高优先级）

**指标**：
| 指标 | 用途 | 公式/方法 | 优先级 |
|------|------|-----------|--------|
| Kolmogorov-Smirnov 检验 | 等分布检验，直观 | `scipy.stats.ks_2samp` | **必须** |
| Wasserstein-1 距离 | 分布形状差异量化，比 KS 更敏感 | `scipy.stats.wasserstein_distance` | **必须** |
| 均值 ± SD 对比 | 论文报告 | 直接计算 | **必须** |
| 直方图叠加 | 视觉诊断 | matplotlib | **必须** |

**为什么是 Table Stakes**：
- 探索长度是最直接的行为指标，审稿人必看
- KS 检验是连续分布对比的统计学标准
- Wasserstein 距离对尾部差异更敏感（"探索过多/过少"是关键问题）

#### 4.2.2 注视概率分布对比 — Table Stakes

**指标**：
| 指标 | 用途 | 备注 |
|------|------|------|
| 节点注视频率 | 哪些节点被看得多/少 | 14 维向量 |
| χ² 检验 | 离散分布等分布检验 | 对 14 个节点频率做 χ² |
| 注意力热图 | 视觉诊断 | 14 节点空间位置的热图 |

**为什么是 Table Stakes**：
- 注视模式是探索策略的核心体现
- 与 VOI 模式的对比直接回答"猴子是否在追求信息"

#### 4.2.3 路径选择分布对比 — Table Stakes

**指标**：
| 指标 | 用途 | 备注 |
|------|------|------|
| 路径选择频率 | 选了哪 8 条路 | 8 维向量 |
| χ² 检验 | 离散分布等分布检验 | 对 8 条路径频率做 χ² |
| 选择准确率 | 选中最优路径的比例 | 标量 |

**为什么是 Table Stakes**：
- 最终行为输出的拟合度
- 准确率差异 = 模型与数据的系统性偏差

#### 4.2.4 不确定性轨迹对比 — Differentiator

**指标**：
| 指标 | 用途 | 备注 |
|------|------|------|
| 平均 σ 轨迹（按步对齐） | uncertainty 怎么随探索下降 | 曲线图 |
| D_t 轨迹 | 决策确定度随步的变化 | 曲线图 |
| 轨迹带（mean ± SEM） | 个体间变异 | 图例中必须 |

**为什么是 Differentiator**：
- 轨迹级对比提供比分布汇总更细粒度的信息
- 是论文"行为上下界"核心论点的关键可视化
- 但不是审稿人的基本要求——分布级对比已足够过门槛

#### 4.2.5 转换/切换模式分析 — Differentiator

**指标**：
| 指标 | 用途 | 备注 |
|------|------|------|
| 注视切换概率（同侧/跨侧） | 探索的方向性 | 猴子有侧偏 |
| 注视重复率 | 是否反复看同一节点 | 猴子 vs 最优 |
| 首注视偏好 | 第一个看哪个区域 | 初始探索策略 |

**为什么是 Differentiator**：
- 更细粒度的行为特征，揭示策略差异
- 可支持"信息追求 vs 策略偏差"的讨论
- 但分布级指标已经定义了拟合质量的基本面

### 4.3 参数恢复验证 — Differentiator

**定义**：用已知参数生成仿真数据，再拟合回来，检验参数估计的准确性。

**为什么是 Differentiator 而非 Table Stakes**：
- 参数恢复是模型验证的最佳实践 ([Parameter and Model Recovery](https://link.springer.com/article/10.1007/s42113-022-00139-0))
- 但当前研究问题是"猴子 vs 最优的比较"，不是参数估计可靠性
- 可在后续版本加入，不阻塞论文主体

**复杂度**：中。需要生成 + 拟合 + 对比的自动化流水线。

---

## 5. 最优 Agent vs 猴子模型对比分析

### 5.1 探索效率差距 — Table Stakes

**定义**：量化最优 agent 与猴子模型在"每步信息获取量"上的差距。

**核心指标**：
| 指标 | 计算方式 | 含义 |
|------|----------|------|
| 每步平均 VOI | Σ VOI(j_chosen) / n_steps | 平均每步的信息获取量 |
| 累计 VOI 曲线 | 逐步累加 VOI | 信息获取的时间进程 |
| 效率比 | 猴子累计 VOI / 最优累计 VOI | 效率损失的量化 |
| 最少步数 | 最优 agent 达到同等 D_t 所需步数 | 理论下界 |

**为什么是 Table Stares**：
- 这是论文核心论点"行为上下界"的定量基础
- 没有"差距"的量化，"上下界"就是空话

**复杂度**：中。需要最优 agent 的完整仿真 + 轨迹记录。

**依赖**：VOI 计算（1.1）+ 最优 agent 仿真 + 猴子模型参数。

### 5.2 Uncertainty 轨迹上下界对比 — Table Stakes

**定义**：在相同 node_rewards 条件下，对比最优 agent 与猴子模型的 σ 轨迹、D_t 轨迹。

**为什么是 Table Stakes**：
- 这是 PROJECT.md 中"Core Value：行为上下界对比"的直接实现
- 最优 agent 的 σ 轨迹 = ideal observer 的不确定性变化
- 猴子的 σ 轨迹 = 实际策略下的不确定性变化
- 差距 = planning 的效率损失

**复杂度**：中。需要在相同试次上对齐比较。

**输出**：轨迹图（mean ± SEM band），论文核心图。

### 5.3 探索策略差异可视化 — Differentiator

**定义**：对比最优 VOI 注视序列与猴子实际注视序列在空间模式上的差异。

**可视化形式**：
- 节点树上的注视路径动画（optimal vs monkey）
- 注视转移矩阵热图对比
- VOI 热图（每个节点的 VOI 值映射到空间位置）

**为什么是 Differentiator**：
- 论文中非常有效的定性展示
- 但定量指标（效率比、分布对比）才是审稿人认可的硬证据

**复杂度**：高。需要定制可视化代码。

---

## 6. 论文级可视化

### 6.1 基础对比图（论文 Figure 级）— Table Stakes

| 图 | 内容 | 优先级 |
|----|------|--------|
| 探索长度分布直方图 | 模拟 vs 真实 + 最优 | **必须** |
| 路径选择频率柱状图 | 8 条路径，三种来源 | **必须** |
| Uncertainty 轨迹带图 | 最优/猴子/数据 的 σ 均值 ± SEM | **必须** |
| VOI 衰减曲线 | 最优 vs 猴子每步 VOI | **必须** |
| 参数拟合摘要表 | 拟合参数 + 置信区间 | **必须** |

### 6.2 增强可视化 — Differentiator

| 图 | 内容 | 备注 |
|----|------|------|
| 树结构注视轨迹动画 | optimal vs monkey 注视路径 | 辅助材料 |
| D_t 决定度变化图 | 对齐时间轴的三方 D_t | 支撑 stopping 分析 |
| 效率差距热图 | 不同 reward 配置下的效率比 | 需要大量仿真 |
| 单试次对齐示例 | 典型试次的逐点对照 | 定性展示 |

---

## 7. Anti-features（明确不做的事）

| # | 不做 | 理由 |
|---|------|------|
| 1 | **非短视 VOI 的精确求解** | 计算代价指数增长，几乎不可能在合理时间内得到精确解；如果做，只做有限 horizon 近似（2-3 步） |
| 2 | **强化学习 agent** | RL agent 需要训练 + 泛化性问题，与本项目"信息论最优"的研究目标不符 |
| 3 | **在线/实时 VOI 计算** | 本项目是离线分析，不需要实时决策 |
| 4 | **层次贝叶斯 / 全贝叶斯推断** | 当前项目用 MLE + 多启动，引入 HBI 是模型方法论的变更大，超出当前范围 |
| 5 | **神经数据关联** | PROJECT.md 明确排除，v3+ 的任务 |
| 6 | **新模型结构** | 不修改现有三阶段贝叶斯更新框架，最优 agent 是并列模块 |
| 7 | **交互式可视化仪表板** | 研究代码不需要 web 界面，matplotlib 足够 |
| 8 | **跨任务泛化** | 当前任务是固定的 14 节点树，不做任务结构变化 |
| 9 | **参数恢复作为阻塞项** | 参数恢复是好的实践，但不阻塞论文核心论点（行为上下界对比） |
| 10 | **模型选择/比较** | 聚焦猴子模型 vs 最优 agent 的对比，不引入额外模型变体比较 |

---

## 8. 功能依赖关系图

```
Phase 1: 最优 Agent
═══════════════════

  bayesian_update (已有)
       │
       ├──→ VOI 计算 (1.1 Myopic, 闭式解)
       │         │
       │         ├──→ VOI 探索策略 (每步选 max VOI 节点)
       │         │
       │         ├──→ VOI 停止条件 (max VOI < 阈值 → 停止) ←── 2.2
       │         │
       │         └──→ 效率差距分析 (5.1)
       │
       └──→ Argmax 路径选择 (3.1)
              │
              └──→ 完整最优 agent 仿真

Phase 2: 仿真验证
═════════════════

  simulate_trial (已有)
       │
       ├──→ 批量仿真 (4.1)
       │         │
       │         ├──→ 探索长度分布对比 (4.2.1) ←── KS, Wasserstein
       │         ├──→ 注视概率分布对比 (4.2.2) ←── χ²
       │         ├──→ 路径选择分布对比 (4.2.3) ←── χ², 准确率
       │         └──→ 基础对比图 (6.1)
       │
       └──→ 最优 agent 仿真 (Phase 1 输出)
              │
              ├──→ Uncertainty 轨迹上下界 (5.2)
              ├──→ 探索效率差距 (5.1)
              └──→ VOI 衰减曲线 (6.1)

差异化功能（不同阻塞发布）：
═════════════════════════
  非短视 VOI (1.2) ←── 独立，可后加
  熵阈值停止 (2.3) ←── 独立，可后加
  风险规避选择 (3.2) ←── 独立，可后加
  轨迹级对比 (4.2.4) ←── 依赖 Phase 2
  切换模式分析 (4.2.5) ←── 依赖 Phase 2
  参数恢复 (4.3) ←── 依赖 Phase 2
  增强可视化 (6.2) ←── 依赖 Phase 1+2
```

---

## 9. 复杂度汇总

| 功能 | 复杂度 | 代码量估计（行） | 依赖 |
|------|--------|------------------|------|
| Myopic VOI 闭式解 | 中 | ~80 | core.py |
| VOI 探索策略 | 低 | ~30 | VOI 计算 |
| VOI 停止条件 | 低 | ~20 | VOI 计算 |
| Argmax 选择 | 极低 | ~5 | — |
| 最优 agent 仿真 | 中 | ~120 | 全部 Phase 1 |
| 效率差距分析 | 中 | ~80 | 最优 agent + 猴子仿真 |
| 批量仿真（已有） | 低 | ~20 (调用) | simulate.py |
| KS / Wasserstein 对比 | 低 | ~40 | 仿真数据 |
| χ² 对比 | 低 | ~40 | 仿真数据 |
| Uncertainty 轨迹对比 | 中 | ~60 | belief 轨迹对齐 |
| 基础对比图 | 中 | ~150 | 全部数据 |
| **总计 Table Stakes** | | **~625** | |

---

*本文档基于计算认知科学和贝叶斯主动探索领域的标准实践编写。*

**参考来源**：
- [Ten simple rules for the computational modeling of behavioral data](https://elifesciences.org/articles/49547)
- [Parameter and Model Recovery of RL Models](https://link.springer.com/article/10.1007/s42113-022-00139-0)
- [Expected Information Gain (EIG)](https://www.emergentmind.com/topics/expected-information-gain-eig)
- [Optimal Stopping for Sequential Bayesian Experimental Design](https://arxiv.org/abs/2509.21734)
- [Neural Nonmyopic Bayesian Optimization](https://arxiv.org/abs/2601.06505)
- [Approximate Nonmyopic VOI Computation](https://arxiv.org/abs/1303.5720v1)
- [The neurocomputational bases of explore-exploit decision making](https://pmc.ncbi.nlm.nih.gov/articles/PMC9167768/)
- [Validation of Decision-Making Models](https://www.jneurosci.org/content/29/31/9861)
- [Gaussian Process Based Expected Information Gain](https://www.mdpi.com/1099-4300/22/2/258)
