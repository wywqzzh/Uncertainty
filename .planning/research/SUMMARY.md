# 研究综合摘要 — 最优 Agent 与仿真验证

> 综合 STACK.md、FEATURES.md、ARCHITECTURE.md、PITFALLS.md 四份研究文档，
> 为后续需求定义与实现提供决策依据。

---

## 1. 核心结论

### 技术栈：零新增依赖

现有 NumPy 1.26 + SciPy 1.14 + matplotlib 3.9 + Numba 0.60 + joblib 1.4 **完全覆盖** v1（VOI 最优 agent）和 v2（仿真验证）全部需求（置信度 95%）。原因：

1. **问题规模小**：14 节点、8 路径、有限视野（≤20 步），无高维/大数据特征
2. **模型结构已知**：高斯-高斯共轭更新 → VOI 有闭式解析解，无需蒙特卡洛/变分推断
3. **统计方法成熟**：χ²、KS、Wasserstein 距离均为 SciPy 原生支持
4. **排除的依赖**：POMDP 求解器、信息论库（dit/pyitlib）、贝叶斯优化库（BoTorch）、RL 库、PyMC/Stan — 均因问题结构不匹配而明确不需要

### 架构：共享核心 + 分叉策略层

最优 agent 与猴子模型共享贝叶斯更新核心（`core.py` + `forward.py` + `constants.py` + `geometry.py`），仅替换三阶段策略层：

| 阶段 | 猴子模型 | 最优 Agent |
|------|----------|-----------|
| 探索 | softmax(β·特征 + bias) | argmax VOI（期望信息增益） |
| 停止 | sigmoid(D_t; θ, β) | max VOI < cost_per_fixation |
| 选择 | softmax(β·路径特征) | argmax μ_path |

新增两个模块 `model/voi.py`（EIG 计算）和 `model/optimal.py`（仿真循环），**不修改任何现有代码**，仅在 `__init__.py` 中添加导出。

### 功能边界：Table Stakes 明确

必须实现（Table Stakes）的功能约 625 行代码：
- Myopic VOI 闭式解（~80 行）→ VOI 探索策略（~30 行）→ VOI 停止条件（~20 行）
- Argmax 路径选择（~5 行）→ 完整最优 agent 仿真（~120 行）
- 行为分布对比（KS/χ²/Wasserstein，~120 行）→ 基础对比图（~150 行）

明确不做（Anti-features）：非短视 VOI 精确求解、RL agent、在线实时计算、层次贝叶斯、神经数据关联、交互式仪表板、跨任务泛化。

---

## 2. 功能特征梳理

### 必须实现（Table Stakes）

| 功能 | 复杂度 | 依赖 | 关键说明 |
|------|--------|------|---------|
| Myopic VOI（1-step EIG） | 中 | `core.py` | 高斯-高斯共轭 → 闭式解，无需数值积分 |
| VOI 探索策略 | 低 | VOI 计算 | argmax EIG(j)，打破平局用距离偏好 |
| VOI 停止条件 | 低 | VOI 计算 | max_voi < cost_per_fixation → 停止 |
| Argmax 路径选择 | 极低 | — | 确定性选择 μ 最大的路径 |
| 参数驱动行为仿真 | 低 | `simulate.py` | 后验预测检验的标准实践 |
| 探索长度/注视/路径分布对比 | 低 | 仿真数据 | KS + χ² + Wasserstein + 效果量 |
| 探索效率差距量化 | 中 | 最优 agent + 猴子 | 论文"行为上下界"的定量核心 |
| 不确定性轨迹上下界 | 中 | belief 轨迹 | 论文核心图 |
| 基础对比图（5 张论文图） | 中 | 全部数据 | 探索长度/路径选择/σ轨迹/VOI衰减/参数表 |

### 可选增强（Differentiators）

| 功能 | 说明 | 何时值得做 |
|------|------|-----------|
| 非短视 VOI（2-step） | 量化 myopic 偏差幅度 | 若 reviewer 质疑 myopic 假设 |
| 熵阈值停止 | 节点层 vs 路径层停止对比 | 若需讨论"什么是最优信息获取" |
| 风险规避选择 | argmax(μ - λ·σ) | 若需分析猴子的风险偏好 |
| 轨迹级细粒度对比 | 条件分布 P(注视|belief) | 若分布级对比区分力不足 |
| 参数恢复验证 | 已知参数 → 仿真 → 重拟合 | 若 reviewer 要求参数可靠性 |
| 增强可视化 | 注视轨迹动画、效率热图 | 辅助材料 |

### 依赖关系

```
bayesian_update (已有)
     ├──→ VOI 计算 (Myopic, 闭式解)
     │         ├──→ VOI 探索策略
     │         ├──→ VOI 停止条件
     │         └──→ 效率差距分析
     └──→ Argmax 路径选择
              └──→ 完整最优 agent 仿真
                       ├──→ Uncertainty 轨迹上下界
                       └──→ 行为分布对比
```

---

## 3. 架构要点

### 模块划分

```
model/
├── voi.py          # 新增：EIG 计算（single_node_voi, all_node_voi）
├── optimal.py      # 新增：仿真循环（optimal_stop_check, optimal_choose_path,
│                  #        simulate_optimal_trial, simulate_optimal_batch）
└── [现有文件不变]
```

- `voi.py` 仅依赖 `core.py` + `constants.py` + `utils.py`，**无反向依赖**
- `optimal.py` 依赖 `voi.py` + `core.py` + `forward.py` + `utils.py` + `constants.py`
- 猴子模型完全不感知最优 agent 的存在

### 参数传递

最优 agent 使用猴子模型拟合的观测噪声参数（σ_min, α_obs, σ_prior），通过 `get_update_params(stage="explore")` 获取，**不使用**策略参数（β_v/u/d、偏置、θ_stop、β_choice）。唯一新增参数是 `cost_per_fixation`（控制探索-利用平衡）。

`model_spec` 中仅 `update_mode` 和 `sigma_prior_mode` 两个维度对最优 agent 有意义；`normalization` 和 `enabled_biases` 无影响（最优 agent 不做 softmax 归一化、无偏置）。

### VOI 数学

EIG(j) = E_q(r_j)[ Σ_i KL(N(μ_i^new, σ_i^new²) ‖ N(μ_i, σ_i²)) ]

关键性质：
1. σ_i^new 不依赖 r_j（精度形式下方差完全由先验+观测噪声决定），简化了期望计算
2. KL 散度中的 (μ_new - μ_old)² 项对 r_j 是线性的，期望可解析计算
3. 可用高斯-厄米特求积（n_quad=20）近似，达到机器精度
4. 单步复杂度 O(14 × n_quad × 14) ≈ 3920 次向量运算，可接受

### 构建顺序

```
Phase 3A: voi.py（EIG 计算 + 单元测试）
    ↓
Phase 3B: optimal.py（仿真循环 + 单元测试）
    ↓
Phase 3C: __init__.py 导出 + 分析脚本
```

每阶段可独立自测。

---

## 4. 关键陷阱与缓解策略

17 项陷阱中，按严重度和影响范围筛选出 **6 项必须优先处理** 的核心陷阱：

### 4.1 VOI 计算必须包含辐射增益（PITFALLS #9）

**问题**：`bayesian_update()` 每次注视更新全部 14 个节点。若 VOI 只考虑目标节点的信息增益，会**严重低估**中心节点（分叉点 1, 2）的价值——它们距离其他节点近，一次注视辐射更新更多节点。

**缓解**：
- VOI 定义：EIG(j) = Σ_{i=1}^{14} E[log(σ_i_old) - log(σ_i_new|注视j)]
- 优先使用解析公式（高斯-高斯更新有闭式解），避免蒙特卡罗采样精度不足
- 验证 VOI(j) 随 j 到注视中心距离单调递减

### 4.2 数值灾难预防（PITFALLS #2）

**问题**：高 α_obs 时远端节点 σ_obs² 可达 1e300+，中间计算涉及 1/σ_obs² 产生 underflow 或零。多次 exp 相乘可能超出 EXP_CLIP=700 的保护范围。

**缓解**：
- VOI 计算全程在 log 空间完成
- 精度更新公式用 logsumexp 技巧：-log(1/σ_old² + 1/σ_obs²)
- 早期跳过：σ_obs/σ_prior > 1e6 时直接返回 IG ≈ 0
- 逐步裁剪比一次裁剪更保守

### 4.3 stepwise_zscore 与 VOI 的循环依赖（PITFALLS #3）

**问题**：z-score 归一化参数依赖于"注视哪个 j"后的 belief，VOI(j) 的值又被归一化参数影响 → 循环依赖。

**缓解**：
- VOI 在原始 σ 空间计算，信息增益 = E[Σ log(σ_old/σ_new)] 不依赖归一化
- 若论文必须在归一化空间讨论，承认 stepwise_zscore 下的最优策略与 raw 空间是不同问题
- 实现 VOI(raw) 和 VOI(zscore) 两个版本对比排序一致性
- global_scaling 模式下不出现此问题（scaler 预拟合固定）

### 4.4 update_mode 参数耦合（PITFALLS #5）

**问题**：不同 update_mode（single/init_sigma/separate）使用不同阶段的 σ_min/α_obs。VOI 计算中若错用初始化阶段参数，会系统性地高估远端节点信息增益。

**缓解**：
- VOI 函数必须通过 `get_update_params(stage="explore")` 获取参数
- 入口处添加参数来源断言
- 三种 update_mode 各有独立 VOI 测试

### 4.5 最优 agent 与猴子的公平对比（PITFALLS #6）

**问题**：对比条件不一致则上界失去参考价值。常见不公平：最优 agent 跳过初始化、使用"真实"参数、偏置不对称。

**缓解**：
- 最优 agent 从 `init_belief()` 出发，与猴子共享初始化
- 使用猴子拟合的 σ_min/α_obs 作为环境参数
- 分离偏置贡献：先算"无偏置猴子 vs 最优"的策略差异，再加偏置成本
- 论文中显式说明对比前提

### 4.6 "最优性"命名与限定（PITFALLS #15）

**问题**：myopic VOI 是 1-step 局部最优，不是全局最优。不加限定称"optimal"会误导读者。

**缓解**：
- 代码用 `voi_agent`，论文用 "myopic VOI agent" 或 "1-step VOI optimal agent"
- 对缩小规模问题（4 节点、2 路径）做穷举验证
- 可选实现 2-step VOI 上界量化 myopic 偏差
- 讨论部分承认 myopic 假设局限

### 其他需关注的陷阱（简述）

| # | 陷阱 | 核心风险 | 阶段 |
|---|------|---------|------|
| 1 | Myopic 短视偏差 | 低估中心节点价值、非对称偏差 | v1 P1 |
| 4 | SPRT 假设不满足 | 观测不独立、停止边界非固定 → 使用 VOI 停止替代 | v1 P2 |
| 7 | 仿真循环论证 | 同结构模型生成 → 行为相似是 tautology → 加破坏性对照 | v2 P1 |
| 8 | global_scaling 语义断裂 | 最优 agent 的 belief 分布与猴子不同 → 归一化后不可比 | v1+v2 |
| 11 | 随机数种子 batch 效应 | 多 seed 稳定性检验 + 大 n_repeats | v2 P1 |
| 12 | 双路径数值一致性 | core.py vs batch.py 轨迹差异 → 归因模糊 | v1 P1 |
| 13 | 多重检验与选择性报告 | 预注册分析计划 + BH-FDR 校正 | v1+v2 |
| 14 | D_t 分母保护值偏大 | 1e-8 保护值在低 σ 状态下放大 D_t → 过早停止 | v1 P2 |
| 16 | reward 配置代表性偏差 | 分层采样 + 分离 in/out-of-sample | v2 P1 |
| 17 | 核心函数签名变更 | 行为微变静默影响 VOI → 版本锁定参考轨迹 | v1 全程 |

---

## 5. 成本参数扫描策略

`cost_per_fixation` 是最优 agent 唯一的自由参数，控制探索-利用权衡：

| cost 范围 | 行为预期 | 分析价值 |
|-----------|---------|---------|
| 0.0 | 探索到信息量耗尽 | 信息论上界（最多探索步数） |
| 小正数 | 略早停止 | 低机会成本区 |
| 与猴子平均步数匹配的 cost | 行为匹配基线 | 量化"等步数下的信息获取效率差距" |
| 大正数 | 极少探索即停止 | 高机会成本区 |
| →∞ | 不探索，直接选先验最优 | 0 探索下界 |

通过扫描 cost 值，可以：
1. 找到与猴子探索长度分布最匹配的 cost → 反推猴子的"隐含探索成本"
2. 在等步数条件下对比 VOI 策略 vs softmax 策略的信息获取量
3. 生成论文中"效率差距 vs 成本"的参数曲线

---

## 6. 产出物清单

### 代码

| 文件 | 类型 | 约行数 |
|------|------|--------|
| `model/voi.py` | 新增 | ~80 |
| `model/optimal.py` | 新增 | ~175 |
| `model/__init__.py` | 修改（添加导出） | ~5 |
| `tests/test_voi.py` | 新增 | ~80 |
| `tests/test_optimal.py` | 新增 | ~100 |
| `scripts/3.*` 分析脚本 | 新增 | ~300 |
| **合计** | | **~740** |

### 测试

| 测试类 | 覆盖内容 |
|--------|---------|
| VOI 正确性 | 闭式解 vs 数值积分、距离单调性、边界条件 |
| VOI 数值稳定性 | 高 α_obs、极端 σ、underflow/overflow 保护 |
| 最优 agent 仿真 | 完整循环、停止条件、路径选择、轨迹一致性 |
| update_mode 覆盖 | single/init_sigma/separate 三模式各独立测试 |
| 对比猴子的公平性 | 初始化一致性、参数来源正确性 |

### 论文图

| 图 | 内容 | 优先级 |
|----|------|--------|
| F1: 探索长度分布 | 猴子数据 + 模拟 + 最优 agent 直方图 | 必须 |
| F2: 路径选择频率 | 8 条路径三种来源柱状图 | 必须 |
| F3: Uncertainty 轨迹 | 最优/猴子/数据的 σ 均值 ± SEM | 必须 |
| F4: VOI 衰减曲线 | 最优 vs 猴子每步 VOI | 必须 |
| F5: 参数拟合摘要 | 参数 + 置信区间 | 必须 |

---

## 7. 决策清单（实现前必须确认）

| # | 决策项 | 建议 | 需要确认 |
|---|--------|------|---------|
| 1 | VOI 定义空间 | 原始 σ 空间（避免循环依赖） | ☐ |
| 2 | 停止规则 | VOI 停止条件（统一框架） | ☐ |
| 3 | "最优"命名 | "myopic VOI agent"（不少于"optimal"） | ☐ |
| 4 | global_scaling 处理 | 最优 agent 使用 raw 或 stepwise_zscore | ☐ |
| 5 | D_t 保护值 | 统一为 1e-16 或保持 1e-8（需评估影响） | ☐ |
| 6 | cost_per_fixation 默认值 | 0.0（上界）+ 扫描策略 | ☐ |
| 7 | 对比分析指标预注册 | 在看到数据前确定所有指标 | ☐ |
| 8 | n_repeats 最小值 | ≥ 500/trial 配置 | ☐ |
| 9 | 多重检验校正 | BH-FDR | ☐ |
| 10 | 测试容差分级 | 函数级 1e-12、集成级 1e-6、报告精度 1e-4 | ☐ |

---

*综合自 STACK.md、FEATURES.md、ARCHITECTURE.md、PITFALLS.md*
*最后更新：2026-05-06*
