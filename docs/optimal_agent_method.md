# VOI 最优 Agent 方法文档

## 概述

本文档详细描述 VOI（Value of Information）最优 Agent 的数学模型与设计决策。VOI agent 作为一个**信息论上界基准**，与从猕猴行为数据拟合的"猴子模型"形成对比：猴子模型用 softmax 随机采样 + sigmoid 概率停止来近似真实探索行为，而 VOI agent 用确定性 argmax 来回答"如果理性地最大化信息增益，探索应该是什么样"。

本文面向理解基础概率论但不熟悉贝叶斯决策理论的读者，所有概念从第一性原理推导。

---

## 一、任务背景

### 1.1 实验界面

任务界面为左右对称的树状层级结构，包含：

- **14 个任务节点**（编号 1–14）：每个节点显示一种几何图形，对应固定奖励值 1–6
- **1 个中央起始点 O**（索引 0）：仅用于 trial 启动和初始化，不参与奖励计算
- **8 条合法路径**（深度 3 的节点组合）：

```
左侧 4 条:  (1,3,7)  (1,3,8)  (1,4,9)  (1,4,10)
右侧 4 条:  (2,5,11) (2,5,12) (2,6,13) (2,6,14)
```

路径总奖励 = 路径上 3 个节点的奖励值之和。猴子通过层级递进式注视选择一条路径完成 trial。

### 1.2 树状几何

边长 $l = 1.0$，节点按固定空间位置排列。欧氏距离矩阵为 $15 \times 15$（维度 = 14 个任务节点 + 中央 O）。左侧 7 个节点集合 $\{1,3,4,7,8,9,10\}$，右侧 7 个节点集合 $\{2,5,6,11,12,13,14\}$。

### 1.3 认知任务

猕猴被试已在预训练中掌握图形→奖励映射，因此自由探索阶段的眼动序列反映的是**主动信息采样**（belief-guided active sampling），而非价值学习。核心问题：猴子的探索策略离信息论最优有多远？

---

## 二、贝叶斯信念更新

### 2.1 节点级高斯信念

对每个节点 $i \in [1, 14]$，模型维护一个独立的高斯分布：

$$V_i \sim \mathcal{N}(\mu_i, \sigma_i^2)$$

- $\mu_i$：对节点 $i$ 奖励值的内部估计
- $\sigma_i$：编码不确定性（标准差）。$\sigma_i$ 越 large，表示模型对 $\mu_i$ 越不确定

**直觉**：想象你对每个节点有一个"猜测 + 置信度"的内部表征。猜测是 $\mu_i$，置信度由 $\sigma_i$ 描述——$\sigma_i$ 大表示"我不太确定"，$\sigma_i$ 小表示"我相当确信"。

### 2.2 路径级信念派生

路径 $p = (i, j, k)$ 由 3 个节点构成，假设节点价值独立，路径总价值为：

$$Q_p = V_i + V_j + V_k \sim \mathcal{N}(\mu_p, \sigma_p^2)$$

$$\mu_p = \mu_i + \mu_j + \mu_k, \qquad \sigma_p = \sqrt{\sigma_i^2 + \sigma_j^2 + \sigma_k^2}$$

路径层信念由节点层信念派生，用于停止判断和最终路径选择。

### 2.3 观测噪声模型

注视位置 $f$ 对节点 $j$ 产生的观测噪声方差为：

$$\sigma_{\text{obs},j}^2(f) = \sigma_{\min}^2 \cdot \exp(\alpha \cdot d(f, j)^2)$$

其中：
- $\sigma_{\min}$：最小观测噪声标准差（> 0），代表直接注视时的最佳观测精度
- $\alpha$：噪声随距离增长的速率参数（> 0）
- $d(f, j)$：注视位置 $f$ 到节点 $j$ 的欧氏距离

**直觉**：
- 注视节点 $j$ 本身（$d = 0$）→ $\sigma_{\text{obs},j}^2 = \sigma_{\min}^2$ → 观测最精确
- 注视离 $j$ 很远的节点 → $\sigma_{\text{obs},j}^2$ 指数增长 → 对 $j$ 的观测几乎无用
- 一次注视同时影响全部 14 个节点（**辐射效应**）：近处节点更新强，远处更新弱

### 2.4 高斯-高斯共轭更新

给定节点 $j$ 的先验信念 $(\mu_j, \sigma_j^2)$ 和观测噪声 $\sigma_{\text{obs},j}^2$，观测到真实奖励 $r_j$ 后的后验为：

$$\sigma_j^{2,\text{new}} = \left(\frac{1}{\sigma_j^2} + \frac{1}{\sigma_{\text{obs},j}^2}\right)^{-1}$$

$$\mu_j^{\text{new}} = \sigma_j^{2,\text{new}} \left(\frac{\mu_j}{\sigma_j^2} + \frac{r_j}{\sigma_{\text{obs},j}^2}\right)$$

这是标准的 precision-weighted（精度加权）更新：

$$\text{precision}^{\text{new}} = \text{precision}^{\text{prior}} + \text{precision}^{\text{obs}}$$

$$\mu^{\text{new}} = \frac{\mu^{\text{prior}} \cdot \text{precision}^{\text{prior}} + r \cdot \text{precision}^{\text{obs}}}{\text{precision}^{\text{new}}}$$

**直觉**：新信念是先验和观测的"精度加权平均"。谁更精确，权重更大。直接注视一个节点（$\sigma_{\text{obs}}$ 小）→ 观测精度高 → 真实奖励 $r$ 权重大 → $\mu$ 迅速逼近 $r$，$\sigma$ 迅速下降。

### 2.5 信念初始化

探索前，所有节点共享同一先验：

$$V_i \sim \mathcal{N}(\mu_{\text{prior}}, \sigma_{\text{prior}}^2), \qquad \mu_{\text{prior}} = 3.5 \text{ (固定)}$$

$\mu_{\text{prior}} = 3.5$ 是 6 种奖励值 $\{1,2,3,4,5,6\}$ 的算术平均。然后以中央 O 为注视位置做一次贝叶斯更新——中央 O 距离各节点不同，因此更新后各节点的 $\mu$ 和 $\sigma$ 不再相同，形成初始差异。

注：初始化和探索可使用不同的 $(\sigma_{\min}, \alpha)$ 参数（`update_mode = "separate"`）或共享（`update_mode = "single"`），这是 `model_spec` 系统控制的维度之一。

---

## 三、VOI（Value of Information）概念

### 3.1 信息论背景：微分熵

连续随机变量的微分熵衡量"不确定性大小"。对于高斯分布 $\mathcal{N}(\mu, \sigma^2)$：

$$H(V) = \frac{1}{2} \log(2\pi e \sigma^2)$$

微分熵完全由 $\sigma$ 决定：$\sigma$ 越大，不确定性越大，$H$ 越大。

### 3.2 信息增益与互信息

注视一个节点后，信息增益 = 先验熵 - 后验熵：

$$\text{IG} = H(V^{\text{prior}}) - H(V^{\text{posterior}}) = \frac{1}{2} \log\left(\frac{\sigma^2_{\text{prior}}}{\sigma^2_{\text{posterior}}}\right)$$

代入后验方差公式：

$$\sigma^2_{\text{posterior}} = \left(\frac{1}{\sigma^2_{\text{prior}}} + \frac{1}{\sigma^2_{\text{obs}}}\right)^{-1} = \frac{\sigma^2_{\text{prior}} \cdot \sigma^2_{\text{obs}}}{\sigma^2_{\text{prior}} + \sigma^2_{\text{obs}}}$$

计算先验/后验方差之比：

$$\frac{\sigma^2_{\text{prior}}}{\sigma^2_{\text{posterior}}} = \frac{\sigma^2_{\text{prior}}}{\frac{\sigma^2_{\text{prior}} \cdot \sigma^2_{\text{obs}}}{\sigma^2_{\text{prior}} + \sigma^2_{\text{obs}}}} = 1 + \frac{\sigma^2_{\text{prior}}}{\sigma^2_{\text{obs}}}$$

因此信息增益：

$$\text{IG} = \frac{1}{2} \log\left(1 + \frac{\sigma^2_{\text{prior}}}{\sigma^2_{\text{obs}}}\right)$$

### 3.3 VOI 与互信息（MI）的等价性

在高斯-高斯共轭模型下，**VOI = 期望信息增益 = 微分熵减少 = 互信息**，三者完全等价。

为什么等价？

互信息的定义为 $I(\theta; r) = H(\theta) - H(\theta \mid r)$。在高斯-高斯共轭模型中，后验 $\theta \mid r$ 的熵不依赖观测值 $r$（后验方差 $\sigma^2_{\text{posterior}}$ 是确定性的，不含随机项），因此：

$$I(\theta; r) = H(\theta) - H(\theta \mid r) = \frac{1}{2} \log\left(1 + \frac{\sigma^2_{\text{prior}}}{\sigma^2_{\text{obs}}}\right) = \text{IG}$$

这与非共轭模型的根本区别：在一般模型中，$H(\theta \mid r)$ 依赖 $r$，因此需要积分 $\int H(\theta \mid r) P(r) dr$ 来计算 MI。而高斯-高斯共轭使后验方差与 $r$ 无关，MI 有闭式解，避免了 Monte Carlo 积分。

### 3.4 辐射增益：一次注视影响全图

注视节点 $j$ 不仅更新 $j$ 本身，还通过距离衰减模型同时影响全部 14 个节点。每个节点 $i$ 都获得信息增益：

$$\text{IG}_i(j) = \frac{1}{2} \log\left(1 + \frac{\sigma_i^2}{\sigma^2_{\text{obs},i}(j)}\right)$$

其中 $\sigma^2_{\text{obs},i}(j)$ 是注视 $j$ 时对节点 $i$ 的观测噪声方差。越靠近 $j$ 的节点信息增益越大。

总的 VOI 是对所有 14 个节点信息增益的求和（辐射增益）：

$$\text{VOI}(j) = \sum_{i=1}^{14} \frac{1}{2} \log\left(1 + \frac{\sigma_i^2}{\sigma^2_{\text{obs},i}(j)}\right)$$

**直觉**：选择注视哪个节点不仅取决于"它自己有多不确定"，还取决于"注视它能多大程度降低全图其他节点的不确定性"。空间位置中心的节点（如节点 1、2）离多数节点更近，辐射增益更大——注视它们可以同时降低多个节点的 $\sigma$。

### 3.5 ratio 方向的含义

公式中的 ratio 为 $\sigma^2_{\text{prior}} / \sigma^2_{\text{obs}}$（先验不确定度 / 观测噪声），而非反方向：

| ratio 大小 | 含义 | 信息增益 |
|:---:|---|:---|
| ratio $\gg 1$ | 先验极不确定 / 或观测极精确 | 信息增益大 — 这次注视"物超所值" |
| ratio $\ll 1$ | 先验已确信 / 或观测噪声极大 | 信息增益小 — 注视几乎无影响 |
| ratio $= 1$ | 先验不确定度 = 观测噪声 | 中等信息增益 |

---

## 四、Myopic VOI 与 2-step 前瞻 VOI

### 4.1 Myopic VOI（depth = 1）

Myopic VOI 只看当前步：选择 VOI 最大的节点作为下一次注视。

$$j^* = \arg\max_{j \in [1,14]} \text{VOI}(j)$$

**优点**：计算简单，每次仅在 14 个候选中取 argmax。

**局限**：短视。例如，可能连续选择当前 VOI 最大的节点（贪心重复），而非考虑"注视 A 后，下一次我可以在更好的位置注视 B"。

### 4.2 2-step 前瞻 VOI（depth = 2）

2-step 前瞻看两步：当前步 + 下一步的最优信息增益之和。

$$\text{EIG}_{2\text{-step}}(j) = \text{VOI}(j) + \max_k \text{VOI}(k \mid j)$$

其中 $\text{VOI}(k \mid j)$ 是在注视 $j$ 后的后验信念上，下一次注视 $k$ 的 myopic VOI。

**关键设计决策**：

1. **D-01: 取 argmax 而非期望值**：第二步取 $\max_k$，而不是对所有 $k$ 取期望。理由：我们假设 agent 是最优的，会选择第二步中 VOI 最大的节点，而非随机分散注意力。
2. **D-02: 完全解析，不采样观测值**：计算后验 $\sigma$ 时使用解析公式 $\sigma_{\text{new}}^2 = 1/(1/\sigma^2 + 1/\sigma_{\text{obs}}^2)$，不需要对观测值 $r$ 做 Monte Carlo 采样。这在高斯-高斯共轭模型下是精确的。
3. **D-03: $\mu$ 不参与 VOI 计算**：Myopic VOI 只依赖 $\sigma$ 和距离矩阵，不依赖 $\mu$。因此计算 2-step VOI 时，$\mu$ 保持不变，仅更新 $\sigma$。

**不变量**：2-step VOI $\geq$ myopic VOI（对所有 $j$），因为额外加入了第二步的非负信息增益。

**计算量**：$O(14^2) = 196$ 次内部调用（14 次 `compute_posterior_sigma` + 14 次 `all_node_voi`），每次含 14 个底层运算，总计约 $5488$ 次，预计 $< 10$ ms。

### 4.3 统一接口：`voi_depth_argmax`

`voi_depth_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs, depth)` 根据 `depth` 参数决定：

- `depth = 1`：退化为 myopic VOI argmax
- `depth = 2`：2-step 前瞻 VOI argmax

平局打破：`np.argmax` 返回编号最小的节点（确定性平局行为）。

---

## 五、最优 Agent 设计

### 5.1 设计哲学

VOI agent 与猴子模型的核心差异：

| 维度 | 猴子模型 | VOI agent |
|---|---|---|
| 注视选择 | softmax 随机采样 | VOI argmax 确定性选择 |
| 停止规则 | sigmoid 概率停止 | 硬阈值确定性停止 |
| 路径选择 | softmax 随机采样 | argmax 确定性选择 |
| 偏置项 | side/switch/class 偏置 | 无偏置，纯信息驱动 |
| 归一化 | z-score 或 global_scaling | 不需要（VOI 在原始尺度计算） |

VOI agent 回答的问题是"在纯信息驱动的理想策略下，探索行为是什么样"。它是一个**规范性（normative）模型**，不是描述性（descriptive）模型。

### 5.2 探索策略：VOI argmax 选择下一个注视节点

在每个时间步，VOI agent 计算全部 14 个节点的 VOI 值，选择最大者作为下一次注视：

```
next_fixation = voi_depth_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs, depth)
```

与猴子模型的 softmax 策略不同，VOI agent 不引入噪声或偏置——选择是纯确定性的，由当前信念状态完全决定。

### 5.3 停止策略：两种模式

#### 模式 1：VOI 阈值停止

$$\text{停止} \iff \max_j \text{VOI}(j) < \text{cost\_per\_fixation}$$

信息论解释：当下一次注视的期望信息增益不足以抵消注视成本时，继续探索的期望收益为负，理性 agent 应停止探索。

边界情况：
- `cost_per_fixation = 0`：纯信息驱动。仅当所有节点的 VOI = 0（完全确信）时才停止。agent 会探索到信息耗尽。
- `cost_per_fixation` 极大（如 $10^6$）：初始 VOI 即低于成本，agent 在 step 0 就停止（0 探索下界）。

#### 模式 2：$D_t$ 阈值停止

$$\text{停止} \iff D_t > \theta_{\text{stop}}$$

其中 $D_t$ 是决策确定度（与猴子模型定义相同）：

$$D_t = \frac{\mu_{p_{\text{lead}}} - \mu_{p_{\text{runner-up}}}}{\sqrt{\sigma_{p_{\text{lead}}}^2 + \sigma_{p_{\text{runner-up}}}^2 + 10^{-8}}}$$

$D_t$ 刻画"当前最佳路径比次优路径好多少个联合标准差"。阈值 $\theta_{\text{stop}}$ 越小，agent 越早停止（更容易满足条件）。

### 5.4 选择策略：确定性 argmax

$$p^* = \arg\max_{p \in \text{legal paths}} \mu_p$$

直接选择路径总价值最大的合法路径，不做 softmax 采样。这保证在当前信念下选择最优路径。

VOI agent 还提供准最优路径概率 `voi_path_probs`，用于与猴子模型行为分布对比：

$$P(p) = \text{softmax}(\beta_{\text{choice\_v}} \cdot \mu_p)$$

注意：仅使用 value 权重，不使用 uncertainty 权重，不使用 z-score 归一化。最优 agent 的选择只依赖期望价值，不受不确定性影响。

### 5.5 完整仿真循环

```
simulate_voi_trial():
1. 初始化信念: init_belief(node_rewards, dist_matrix, explore_params)
   └─ 先验 μ=3.5, σ=σ_prior → 中央注视 O 一次贝叶斯更新
   
2. 计算初始 VOI, 路径层信念, 决策确定度 D_t

3. 检查初始停止条件（极端 cost 场景下 step 0 即停止）

4. 探索循环（最多 max_steps 步）:
   a. VOI argmax 选择注视节点
   b. 贝叶斯更新（与猴子模型共用 bayesian_update）
   c. 更新路径层信念和决策确定度
   d. 计算当前步 VOI
   e. 停止检查:
      - stop_mode="voi" → max VOI < cost 时停止
      - stop_mode="dt"  → D_t > threshold 时停止
   f. 若未停止则继续循环

5. 若循环正常结束（未 break）→ forced_stop = True

6. 确定性路径选择 (argmax μ_p)
   + 选择概率 (softmax, 用于对比分析)
```

**纯确定性性质**：同一输入必定产出同一输出——assertSame(trial_config, cost, depth) → assertSame(result)。这是数学性质，不是 bug。批量仿真 `simulate_voi_batch` 的 `n_repeats` 参数在当前实现中不会产生不同结果，保留该参数是为了接口一致性和未来扩展。

---

## 六、隐含探索成本

### 6.1 cost_per_fixation 参数

VOI 停止规则中的 `cost_per_fixation` 代表每次注视的隐含信息成本。它回答了"一次注视的代价（时间、能量、机会成本）相当于多少信息增益"。

这个参数不在猴子模型中出现——猴子模型的停止由 sigmoid 概率函数控制（$\theta_{\text{stop}}$ 和 $\beta_s$）。但我们可以通过匹配平均步数来为 VOI agent 推导一个等效的隐含成本。

### 6.2 二分搜索算法

目标：找到 `cost_per_fixation` 使得 VOI agent 的平均探索步数 $\approx$ 猴子的平均探索步数。

```
find_implicit_cost(avg_steps_target):
    cost_low = 0.0, cost_high = 5.0
    while |avg_steps_VOI - avg_steps_target| > tolerance:
        cost_mid = (cost_low + cost_high) / 2
        avg_steps_VOI = simulate_voi_batch(cost=cost_mid) 的平均步数
        if avg_steps_VOI > avg_steps_target:
            cost_low = cost_mid   # 步数太多，提高成本使 agent 更早停止
        else:
            cost_high = cost_mid  # 步数太少，降低成本使 agent 探索更多
```

**单调性前提**：$\text{avg\_steps\_VOI}(c)$ 随成本 $c$ 单调递减。这由 VOI 停止逻辑保证：成本越高，最大可接受 VOI 越低，agent 越容易满足停止条件，步数越少。

**收敛保证**：每次二分将搜索区间缩小一半，20 次迭代后区间宽度 $\approx 5.0 / 2^{20} \approx 4.8 \times 10^{-6}$，远超所需精度。

### 6.3 成本扫描配置

`cost_sweep_configs()` 返回 9 个成本值，覆盖探索效率—准确率权衡曲线的关键区域：

| 成本值 | 含义 |
|:---:|---|
| 0.0 | 信息论上界：纯信息驱动，探索到信息耗尽 |
| 0.001 | 极低成本，几乎纯信息驱动 |
| 0.01 | 低成本区 |
| 0.05 | 成本敏感区起点 |
| 0.1 | 中等成本（默认占位符） |
| 0.5 | 中高成本 |
| 1.0 | 高成本 |
| 5.0 | 极高成本 |
| $10^6$ | 0 探索下界：初始 VOI < cost，agent 在 step 0 即停止 |

设计决策：
- 用 $10^6$ 替代 $\infty$：`math.inf` 会导致 VOI < ∞ 总为 True，但 JSON 不支持 inf 序列化。$10^6$ 远超典型 VOI 范围（$\sim 0.01$–$10$），同时保持 JSON 可序列化。
- 对数刻度非均匀间距：中间值在 $0.001$–$1.0$ 区间密集采样，这是 VOI agent 停止决策对成本最敏感的区域。

---

## 七、偏置贡献分解

### 7.1 三层分解框架

将猴子与最优 agent 的效率差距分解为可归因的成分。定义三个仿真条件：

| 条件 | 注视策略 | 偏置 | 停止策略 | 路径选择 |
|---|---|---|---|---|
| 原猴子模型 | softmax($\beta_v \tilde{\mu} + \beta_u \tilde{\sigma} - \beta_d \tilde{d} + \text{bias}$) | 有偏置 | sigmoid($D_t$) | softmax($S_p$) |
| 无偏置猴子 | softmax($\beta_v \tilde{\mu} + \beta_u \tilde{\sigma} - \beta_d \tilde{d}$) | 偏置=0 | sigmoid($D_t$) | softmax($S_p$) |
| VOI agent | VOI argmax | 无偏置 | VOI 阈值 | argmax($\mu_p$) |

### 7.2 分解指标

$$\text{bias\_cost} = \text{avg\_steps}_{\text{orig}} - \text{avg\_steps}_{\text{no\_bias}}$$

偏置导致的步数代价：原猴子比无偏置猴子多用了多少步？正值表示偏置让探索更冗长。

$$\text{strategy\_gap} = \text{avg\_steps}_{\text{no\_bias}} - \text{avg\_steps}_{\text{VOI}}$$

纯策略差距：去除偏置后，softmax 随机策略 vs VOI 最优策略的差距。正值表示 VOI 策略更高效。

$$\text{total\_gap} = \text{avg\_steps}_{\text{orig}} - \text{avg\_steps}_{\text{VOI}}$$

总差距 = 偏置代价 + 策略差距。

### 7.3 无偏置参数构造

`make_no_bias_explore_params` 将激活的偏置参数设为 0，其余参数保持不变。具体地，根据 `model_spec["enabled_biases"]`：

- `"side"` 激活 → `beta_side = 0`
- `"switch"` 激活 → `beta_switch = 0`
- `"class"` 激活 → `beta_class1 = beta_class2 = beta_class3 = 0`

未激活的偏置项本来就不在参数列表中（β 隐式为 0），无需处理。

### 7.4 解读

- 若 bias_cost 占主导：猴子的探索低效主要由认知偏置（左侧偏好、切换偏好等）驱动
- 若 strategy_gap 占主导：即使去除偏置，softmax 随机策略本身就比 VOI 最优策略低效
- 若两者近似相等：偏置和策略各自的贡献相当

---

## 八、对比分析指标体系

### 8.1 COMP-01：Uncertainty 轨迹对比

对比 VOI agent 与猴子模型在探索过程中 $\sigma$ 的下降轨迹。

对每个试次的每步计算 $\text{avg\_}\sigma(t) = \frac{1}{14}\sum_{i=1}^{14} \sigma_i(t)$，然后对所有试次求均值和 SEM（标准误）。

VOI agent 的 $\sigma$ 轨迹预期下降更快且更单调——每次注视都在信息论最优位置，没有"浪费"的注视。

### 8.2 COMP-02：效率差距指标

| 指标 | 公式 | 含义 |
|---|---|---|
| 步数差距 | $\bar{T}_{\text{monkey}} - \bar{T}_{\text{VOI}}$ | VOI agent 少用了多少步 |
| KS 统计量 | `scipy.stats.ks_2samp` | 步数分布的分布差异程度 |
| Wasserstein 距离 | `scipy.stats.wasserstein_distance` | 步数分布的"搬运成本"距离 |

### 8.3 COMP-03：路径正确率对比

| 指标 | 含义 |
|---|---|
| 正确率 | 选择路径 = 真实最优路径的比例 |
| 路径分布 | 8 条路径被选择的频率 |
| Wilson CI | 95% 置信区间（二项分布比例） |

---

## 九、数值稳定性

VOI 计算涉及对数、指数、除法等数值敏感操作，实现中采用多层保护。

### 9.1 log1p 替代 log(1+x)

VOI 公式中的 $\frac{1}{2} \log(1 + \text{ratio})$ 使用 `np.log1p(ratio)` 而非 `np.log(1 + ratio)`。

**原因**：当 ratio 很小时（如 $10^{-15}$），$1 + 10^{-15}$ 在浮点精度下仍为 $1.0$，`log(1.0) = 0` 丢失了所有信息。而 `log1p` 在 $x$ 接近 0 时利用 Taylor 展开保持精度：$\log(1 + x) \approx x - x^2/2 + \ldots$

### 9.2 σ² 下溢保护

贝叶斯更新中方差可能变得极小（$< 10^{-100}$），导致 $1/\sigma^2$ 溢出为 `inf`。

处理策略：
- 在 `compute_posterior_sigma` 中，当 $\sigma^2 < 10^{-100}$ 时将精度（$1/\sigma^2$）设为 0。理由：$\sigma^2 = 10^{-100}$ 对应 $\sigma = 10^{-5}$，先验已极确信，观测精度贡献可忽略，后验 $\sigma \approx$ 先验 $\sigma$。
- 在 `single_node_voi` 和 `all_node_voi` 中，$\sigma^2$ 裁剪到 $\geq 10^{-300}$ 防止零除。
- 后验 $\sigma$ 裁剪到 $\geq$ EPS ($10^{-12}$)，与 `bayesian_update` 一致，防止下游 $\log(\sigma)$ 产生 $-\infty$。

### 9.3 early-skip 机制

当 ratio $= \sigma^2_{\text{prior}} / \sigma^2_{\text{obs}} < 10^{-10}$ 时，对应节点的信息增益可忽略（$\log(1 + 10^{-10}) \approx 10^{-10}$，乘以 0.5 约 $5 \times 10^{-11}$），跳过避免数值风险。

极端参数下 ratio 可达 $10^{-20}$ 量级，此时 `log1p` 虽然数值安全但计算结果极其接近 0，跳过更高效且不会引入浮点噪声。

### 9.4 ratio clip 范围

ratio clip 到 $[10^{-10}, 10^6]$：

- 下限 $10^{-10}$ 与 skip 阈值一致，防止 `log1p` 对极小值的冗余计算
- 上限 $10^6$ 防止 `log1p` 内部溢出（ratio $> 10^6$ 时 `log1p` $\approx 13.8$，合理）

### 9.5 指数溢出保护

`obs_noise_sq` 中指数项 $\alpha \cdot d^2$ 裁剪到 $\leq$ EXP_CLIP (700)，防止 `np.exp` 溢出。$\exp(700) \approx 10^{304}$，远超 float64 范围上界 $\sim 10^{308}$，但仍可表示为有限值。最终噪声方差裁剪到 $\geq 10^{-16}$ 防止零方差。

### 9.6 数值保护汇总

| 风险点 | 保护措施 | 位置 |
|---|---|---|
| log(1+x) 精度损失 | `np.log1p` 替代 `np.log(1+x)` | `single_node_voi`, `all_node_voi` |
| σ² 极小 → 1/σ² 溢出 | σ² < 10⁻¹⁰⁰ 时精度设为 0 | `compute_posterior_sigma` |
| σ² 裁剪下限 | clip(σ², 1e-300, ∞) | `single_node_voi`, `all_node_voi` |
| 后验 σ 下限 | clip(σ_new, EPS, ∞)，EPS = 10⁻¹² | `compute_posterior_sigma`, `bayesian_update` |
| ratio 极小 → IG ≈ 0 | ratio < 10⁻¹⁰ 时跳过 | `single_node_voi`, `all_node_voi` |
| ratio 极大 → log1p 溢出 | clip(ratio, 1e-10, 1e6) | `single_node_voi`, `all_node_voi` |
| exp(α·d²) 溢出 | clip(α·d², ∞, 700) | `obs_noise_sq` |
| 噪声方差零值 | clip(noise_sq, 1e-16, ∞) | `obs_noise_sq` |
| VOI 负值（浮点舍入） | clip(VOI, 0, ∞) | `all_node_voi` |

---

## 十、与猴子模型共享的组件

VOI agent 和猴子模型共享以下核心组件（无重实现）：

| 共享组件 | 来源模块 | 用途 |
|---|---|---|
| `bayesian_update()` | `core.py` | 注视后的信念更新 |
| `obs_noise_sq()` | `core.py` | 距离衰减观测噪声 |
| `compute_path_stats()` | `core.py` | 节点层 → 路径层信念聚合 |
| `decision_certainty()` | `core.py` | $D_t$ 决策确定度 |
| `init_belief()` | `forward.py` | 先验 + 中央注视初始化 |
| `get_update_params()` | `forward.py` | 根据 model_spec 提取 (σ_min, α) |

这保证了 VOI agent 与猴子模型在相同的贝叶斯更新机制下运行——差异完全来自**决策策略**（argmax vs softmax），而非底层信念动力学。

---

## 十一、设计决策记录

| 编号 | 决策 | 理由 |
|---|---|---|
| D-01 | 2-step VOI 第二步取 argmax 而非期望值 | 最优 agent 会选最佳节点，而非随机分散 |
| D-02 | 后验 σ 解析计算，不采样新观测值 | 高斯-高斯共轭使后验方差不含随机项 |
| D-03 | 2-step VOI 不更新 μ | Myopic VOI 只依赖 σ，不依赖 μ |
| D-05 | 2-step VOI 计算量 < 10 ms | 14² × 14 ≈ 2700 次底层运算 |
| D-06 | 成本扫描 9 个值 | 覆盖信息论上界到 0 探索下界 |
| D-07 | global_scaling 发出警告但不报错 | VOI agent 不使用 z-score 归一化，两种模式语义不一致 |
| D-10 | VOI agent 路径选择不用 z-score 和 β_u | 最优 agent 选择只依赖期望价值，不受 uncertainty 影响 |

---

## 十二、API 参考

### 核心 VOI 函数（`model/voi.py`）

```python
compute_posterior_sigma(j, sigma, dist_matrix, sigma_min, alpha_obs) -> ndarray(14,)
    # 注视节点 j 后全部 14 个节点的后验标准差

single_node_voi(j, mu, sigma, dist_matrix, sigma_min, alpha_obs) -> float
    # 注视单节点 j 的 myopic VOI

all_node_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> ndarray(14,)
    # 批量计算全部 14 个节点的 myopic VOI

voi_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> int
    # 返回 VOI 最大的节点索引（1-based）

two_step_voi(mu, sigma, dist_matrix, sigma_min, alpha_obs) -> ndarray(14,)
    # 每个第一步候选的 2-step 累积 EIG

voi_depth_argmax(mu, sigma, dist_matrix, sigma_min, alpha_obs, depth=1) -> int
    # VOI 深度选择统一入口（depth=1 myopic, depth=2 2-step）

cost_sweep_configs() -> list[float]
    # 成本扫描的 9 个值
```

### 最优 Agent 函数（`model/optimal.py`）

```python
voi_stop_check(max_voi, cost_per_fixation) -> bool
    # VOI 阈值停止检查

dt_stop_check(D_t, dt_threshold) -> bool
    # D_t 阈值停止检查

voi_choose_path(mu, sigma, geom) -> tuple[int, int, int]
    # 确定性路径选择（argmax μ_p）

voi_path_probs(mu, sigma, geom, beta_choice_v=1.0) -> ndarray(8,)
    # 准最优路径选择概率（softmax）

simulate_voi_trial(explore_params, node_rewards, geom, ...) -> dict
    # VOI agent 单试次仿真

simulate_voi_batch(trial_configs, explore_params, geom, ...) -> list[dict]
    # 批量仿真
```

### 对比分析函数（`model/comparison.py`）

```python
find_implicit_cost(trial_configs, explore_params, geom, avg_steps_target, ...) -> dict
    # 二分搜索隐含探索成本

make_no_bias_explore_params(explore_params, model_spec) -> dict
    # 将偏置参数设为 0

run_bias_decomposition(trial_configs, explore_params, ..., implicit_cost) -> dict
    # 三层偏置分解仿真

compute_uncertainty_trajectories(voi_results, monkey_results) -> dict
    # COMP-01: σ 轨迹对比

compute_efficiency_metrics(voi_results, monkey_results, best_paths) -> dict
    # COMP-02: 效率差距指标

compute_path_accuracy(voi_results, monkey_results, best_paths) -> dict
    # COMP-03: 路径正确率指标
```

---

## 附录 A：符号对照表

| 数学符号 | 代码变量 | 含义 |
|---|---|---|
| $\mu_i$ | `mu[i-1]` | 节点 $i$ 的价值估计 |
| $\sigma_i$ | `sigma[i-1]` | 节点 $i$ 的编码不确定性 |
| $\sigma_{\text{obs},i}^2(j)$ | `obs_noise_sq(j)[i-1]` | 注视 $j$ 时对节点 $i$ 的观测噪声方差 |
| $\sigma_{\min}$ | `sigma_min` / `sigma_min_explore` | 最小观测噪声标准差 |
| $\alpha$ | `alpha_obs` / `alpha_obs_explore` | 噪声距离增长速率 |
| $d(f, j)$ | `dist_matrix[f, j]` | 欧氏距离 |
| $\text{VOI}(j)$ | `single_node_voi(j, ...)` / `all_node_voi(...)[j-1]` | 注视 $j$ 的 myopic VOI |
| $D_t$ | `decision_certainty(mu_path, sigma_path)` | 决策确定度 |
| $\mu_p$ | `mu_path[p_idx]` | 路径 $p$ 的总价值估计 |
| $\sigma_p$ | `sigma_path[p_idx]` | 路径 $p$ 的总不确定性 |
| $c$ | `cost_per_fixation` | 隐含探索成本 |
