# 基于 Value 与 Uncertainty 的最优主动注视 Agent POMDP 模型

## 一、模型总述

该模型描述在同一个树状结构化决策任务（14 节点、8 条合法路径）中，一个理想化 agent 如果以最大化最终决策表现为目标，应该如何主动分配注视（fixation），在有限注视成本与有限时间范围内降低内部不确定性，并最终选择一条路径。

形式上，该问题是一个 **有限时域、静态 hidden-state、连续观测、带 stop action 的 POMDP**。真实节点 reward 向量在单个 trial 内固定但不可直接观测；agent 只能通过带噪 fixation observation 更新 belief。实现上不直接在 hidden state 上求解，而是使用高斯 belief 的充分统计量，将 POMDP 转化为 belief-state MDP。

建模立场：

- **POMDP / belief-state MDP**：真实 reward 向量是 hidden state；当前 belief 是用于规划的状态。Bellman 方程写在 belief space 上。
- **optimal planning agent**：该模型不是拟合猴子的实际眼动策略，而是在给定任务几何、观测噪声和 belief 更新规则后，计算理论上最优的主动采样策略。
- **任务观测噪声固定**：σ_min 与 α_obs 属于任务和感知系统的约束，不作为 agent 可学习或可优化参数。agent 不能通过把观测噪声调到 0 来“作弊”。
- **uncertainty = 内部表征不确定性**：trial 开始时所有刺激物同时可见，但 agent 对节点价值的内部编码存在不确定性。注视行为的作用是通过带噪观测降低这种不确定性。
- **眼动 = 主动信息采样**：每次 fixation 是一个信息采样动作，会根据距离衰减的观测模型同步更新 14 个节点的 belief。
- **finite-horizon optimal stopping**：agent 在每一步可以选择继续注视某个节点，也可以停止探索并选择当前 belief 下最优路径。
- **与 descriptive model 分离**：descriptive model 回答“猴子实际上怎么做”，optimal agent 回答“任务约束下理想情况下应该怎么做”。二者共享 task / observation / belief，但不共享猴子的 descriptive fixation policy。

---

## 二、任务几何

optimal agent 使用与 descriptive model 完全相同的任务几何。任务包含 14 个奖励节点和一个中央起始点 O（索引 0）。O 仅用于初始化和距离计算，不是自由探索阶段可选择的奖励节点。

```
8 条合法路径（3 节点深度）:
  (1,3,7)  (1,3,8)  (1,4,9)  (1,4,10)
  (2,5,11) (2,5,12) (2,6,13) (2,6,14)
```

几何约定：

- 节点编号：外部 trial 使用 1..14。
- 路径集合：只在 8 条合法路径上做路径层 belief 和最终选择。
- 距离矩阵：15×15 欧式距离矩阵，索引 0 为 O，索引 1..14 为任务节点。
- 合法路径顺序固定：若出现完全相同的路径价值，按 `LEGAL_PATHS` 中的顺序打破平局。

---

## 三、POMDP 数学预备

### 3.1 POMDP 形式化

当前任务可写成 POMDP：

\[
\mathcal{M} =
(\mathcal{S}, \mathcal{A}, \mathcal{O}, T, Z, R, H)
\]

其中：

| POMDP 元素 | 当前任务中的含义 |
|---|---|
| \(\mathcal{S}\) | hidden state：当前 trial 的真实 reward 向量 \(r=(r_1,\dots,r_{14})\) |
| \(\mathcal{A}\) | action：`fixate(1..14)` 或 `stop` |
| \(\mathcal{O}\) | observation：一次 fixation 后得到的连续带噪观测向量 \(y\in\mathbb{R}^{14}\) |
| \(T\) | hidden-state transition：trial 内 reward 不变，\(r_{t+1}=r_t\) |
| \(Z\) | observation model：距离衰减高斯噪声 \(p(y\mid r,f)\) |
| \(R\) | reward / utility：停止后的路径价值，减去注视成本 |
| \(H\) | finite horizon：最大可用自由注视次数 |

重要的是：同一空间位置在不同 trial 中可以对应不同 reward，这并不破坏 POMDP 假设。不同 trial 只是从同一个任务分布或数据集中给出不同 hidden state \(r\)。单个 trial 内 \(r\) 固定；agent 对 \(r\) 的不确定性由 belief 表示。

### 3.2 Hidden State 与 Belief State

真实 hidden state 是 reward 向量：

\[
r = (r_1,\dots,r_{14})
\]

agent 不能直接访问 r，只能维护后验：

\[
b_t(r) = p(r \mid h_t)
\]

其中 h_t 是截至当前时刻的 action-observation history。由于当前模型采用独立高斯近似，belief 可由 14 个均值和标准差表示：

\[
b_t \equiv \{(\mu_i^{(t)}, \sigma_i^{(t)})\}_{i=1}^{14}
\]

因此，规划时使用的 belief-state MDP 状态是：

\[
\tilde{s}_t = (b_t, i_t, h)
\]

其中 \(i_t\) 是当前位置，h 是剩余可用注视步数。  
这就是为什么 value function 不是 \(V(\text{位置})\)，而是 \(V_h(b_t,i_t)\)。两个 trial 即使当前位置相同，只要 belief 不同，就是不同的 planning state。

### 3.3 节点级 Belief

对每个节点 i ∈ [1,14]，agent 维护独立高斯 belief：

\[
V_i \mid h_t \sim \mathcal{N}(\mu_i^{(t)}, \sigma_i^{2(t)})
\]

其中 h_t 表示截至当前时刻的注视和观测历史。μᵢ 是当前对节点价值的均值估计，σᵢ 是内部不确定性（标准差）。

### 3.4 路径级 Belief

对任一路径 p = (i, j, k)，路径总价值为：

\[
Q_p = V_i + V_j + V_k
\]

在节点独立假设下：

\[
Q_p \mid h_t \sim \mathcal{N}(\mu_p^{(t)}, \sigma_p^{2(t)})
\]

\[
\mu_p^{(t)} = \mu_i^{(t)} + \mu_j^{(t)} + \mu_k^{(t)}, \qquad
\sigma_p^{(t)} = \sqrt{\sigma_i^{2(t)} + \sigma_j^{2(t)} + \sigma_k^{2(t)}}
\]

路径层 belief 不是独立维护的隐状态，而是从节点层 belief 派生而来。

### 3.5 Bellman 最优性

optimal agent 的核心是 belief-state MDP 上的有限时域动态规划。令 b_t = (μ_t, σ_t) 表示当前 belief，i_t 表示当前位置，h 表示剩余可用注视步数，则：

\[
V_h(b_t, i_t) =
\max\left(
V_{\mathrm{stop}}(b_t),
\max_{f \in \{1,\dots,14\}} Q_h(b_t, i_t, f)
\right)
\]

其中：

\[
Q_h(b_t, i_t, f)
= -c(i_t,f) + \mathbb{E}_{y \sim p(y \mid b_t, f)}
\left[
V_{h-1}\!\left(\mathcal{B}(b_t, f, y), f\right)
\right]
\]

边界条件：

\[
V_0(b_t, i_t) = V_{\mathrm{stop}}(b_t)
\]

这里：

- f 是下一眼要注视的节点。
- c(i_t,f) 是注视成本。
- y 是执行 fixation f 后可能得到的带噪观测。
- \(\mathcal{B}\) 是贝叶斯 belief update。
- \(V_{\mathrm{stop}}\) 是停止探索后的即时决策价值。

---

## 四、Belief-State MDP 的状态、动作与转移

POMDP 的 hidden state 是 \(r\)，但 planner 实际求解的是 belief-state MDP。下面的“状态”若无特别说明，指用于规划的 belief-state，而不是环境真实状态。

### 4.1 Hidden-State Transition

当前 trial 内真实 reward 向量不随 fixation 改变：

\[
r_{t+1} = r_t
\]

这意味着环境的 hidden-state transition 是静态的。agent 的动作不会改变真实 reward，只会改变自己对 reward 的 belief。

trial 间 reward 配置可以不同；这相当于每个新 trial 重新给定或重新采样一个 hidden state \(r\)。只要任务几何、观测模型、成本函数、目标函数和 prior 设定不变，仍然是同一个 POMDP。

### 4.2 Belief-State

planner 使用的状态为：

\[
\tilde{s}_t = (b_t, i_t, h)
\]

其中：

```python
b_t = {
    "mu": ndarray(14,),
    "sigma": ndarray(14,),
}
i_t: int       # 当前 fixation 位置，0=O, 1..14=任务节点
h: int         # 剩余可用注视步数
```

t 表示已经执行的自由注视次数，h = T_max - t。初始化后 i_0 = O。

### 4.3 动作

每一步有两类动作：

\[
a_t \in \{\mathrm{stop}\} \cup \{\mathrm{fixate}(1), \dots, \mathrm{fixate}(14)\}
\]

- `stop`：立即停止探索，并选择当前 belief 下最优路径。
- `fixate(f)`：下一眼注视节点 f，获得带噪观测，更新 belief。

默认允许重复注视同一个节点。是否禁止重复注视是任务规则问题，不是数学上必须的约束。

### 4.4 Belief Transition

如果 action 是 `fixate(f)`，agent 得到观测 y，并通过贝叶斯更新得到新 belief：

\[
b_{t+1} = \mathcal{B}(b_t, f, y)
\]

在独立高斯近似下，\(\mathcal{B}\) 等价于对 14 个节点分别做高斯共轭更新。  
如果 action 是 `stop`，trial 终止，不再发生 belief transition。

### 4.5 注视成本

第一版建议使用常数注视成本：

\[
c(i_t,f) = c_{\mathrm{fix}}
\]

含义：每多看一眼都要付出相同时间成本或机会成本。若后续需要显式建模眼动距离成本，可以扩展为：

\[
c(i_t,f) = c_{\mathrm{fix}} + c_{\mathrm{sacc}}\ d(i_t,f)
\]

其中 d(i_t,f) 是当前位置到候选 fixation 的欧式距离。默认实现先使用常数成本，以保持目标函数清晰。

---

## 五、固定观测模型

### 5.1 距离衰减观测噪声

当 agent 注视节点 f 时，对任一节点 j 产生带噪观测：

\[
y_j = r_j + \epsilon_j
\]

\[
\epsilon_j \sim \mathcal{N}(0, \tau_j^2(f))
\]

观测噪声方差为：

\[
\tau_j^2(f)
= \sigma_{\min,\mathrm{task}}^2
\exp\!\left(\alpha_{\mathrm{task}}\,d(f,j)^2\right)
\]

其中：

- r_j 是环境中的真实节点奖励。
- d(f,j) 是 fixation f 到节点 j 的欧式距离。
- \(\sigma_{\min,\mathrm{task}}\) 是任务固定的最小观测噪声标准差。
- \(\alpha_{\mathrm{task}}\) 是任务固定的距离衰减系数。

这两个参数是 **task-level observation parameters**，不是 optimal agent 的待拟合参数。

从 POMDP 角度看，完整 observation model 是：

\[
p(y \mid r, f)
=
\prod_{j=1}^{14}
\mathcal{N}\!\left(y_j;\ r_j,\ \tau_j^2(f)\right)
\]

这里 \(r\) 是 hidden state，f 是当前 action。由于观测噪声独立，观测向量 y 的条件分布可以分解为 14 个节点上的一维高斯。

### 5.2 初始化与探索的观测参数

为了与当前 descriptive pipeline 保持结构一致，可以保留两套固定任务参数：

| 阶段 | 固定参数 | 用途 |
|---|---|---|
| 初始化 | σ_min,init,task + α_init,task | 中央 O 的强制初始化观测 |
| 探索 | σ_min,explore,task + α_explore,task | 自由 fixation 的观测 |

如果任务定义认为中央注视和自由注视的信息质量相同，也可以使用同一套固定参数。

关键点是：这些参数由任务设定或外部标定给出，不由 optimal agent 学习。

### 5.3 Predictive Observation Distribution

planning 时，agent 不能提前知道未来 hidden state r 或未来观测 y。它必须先用当前 belief 对 hidden state 积分，再对可能观测做期望：

\[
p(y \mid b_t, f)
=
\int p(y \mid r,f)\ b_t(r)\ dr
\]

由当前 belief：

\[
V_j \sim \mathcal{N}(\mu_j^{(t)}, \sigma_j^{2(t)})
\]

以及观测模型：

\[
y_j = V_j + \epsilon_j,\qquad \epsilon_j \sim \mathcal{N}(0,\tau_j^2(f))
\]

可得 predictive distribution：

\[
y_j \mid b_t, f \sim
\mathcal{N}\left(
\mu_j^{(t)},
\sigma_j^{2(t)} + \tau_j^2(f)
\right)
\]

因此在计算 \(Q_h(b_t,i_t,f)\) 时，未来观测样本 y 应从该 predictive distribution 中采样，而不是直接使用 trial 的真实 reward 偷看未来。

---

## 六、Belief 更新

执行 fixation f 并得到观测向量 y 后，对所有 14 个节点同步进行贝叶斯更新。

### 6.1 更新公式

对节点 j：

\[
\sigma_j^{2(t+1)}
=
\left(
\frac{1}{\sigma_j^{2(t)}} + \frac{1}{\tau_j^2(f)}
\right)^{-1}
\]

\[
\mu_j^{(t+1)}
=
\sigma_j^{2(t+1)}
\left(
\frac{\mu_j^{(t)}}{\sigma_j^{2(t)}} + \frac{y_j}{\tau_j^2(f)}
\right)
\]

该更新与 descriptive model 的贝叶斯形式相同，区别在于：

- descriptive replay 当前用真实节点 reward r_j 作为更新输入；
- optimal planning 在预测未来时使用 \(y \sim p(y \mid b_t,f)\) 的样本；
- 实际仿真执行时，可以由环境生成 \(y_j = r_j + \epsilon_j\) 后更新。

### 6.2 方差更新的确定性

在高斯共轭更新中，posterior variance 只依赖当前 σ 和观测噪声 τ，不依赖实际观测值 y：

\[
\sigma_j^{2(t+1)}
=
\left(
\frac{1}{\sigma_j^{2(t)}} + \frac{1}{\tau_j^2(f)}
\right)^{-1}
\]

因此一个 fixation 会怎样降低 uncertainty，是 agent 在选择动作前就可以预期的。  
posterior mean 则依赖观测 y，因此未来决策价值仍需要对 y 做期望。

---

## 七、停止价值与最终选择

### 7.1 POMDP Reward Function

optimal agent 的即时 reward 由 action 决定：

- `fixate(f)`：产生注视成本 \(-c(i_t,f)\)；
- `stop`：终止 trial，并获得最终选择路径的期望价值。

如果真实 hidden state r 已知，停止并选择路径 p 的真实 reward 是：

\[
R_{\mathrm{stop}}(r,p) = \sum_{j \in p} r_j
\]

但 agent 不知道 r，因此在 belief 下使用期望 reward。默认规则是选择当前路径均值最高的路径。

### 7.2 最终选择规则

若 agent 在 belief b_t 下停止探索，则选择当前路径均值最高的合法路径：

\[
p^*(b_t) = \arg\max_{p \in \mathcal{P}} \mu_p^{(t)}
\]

其中 \(\mathcal{P}\) 是 8 条合法路径集合。若平局，按 `LEGAL_PATHS` 顺序打破。

### 7.3 默认停止价值：期望路径 reward

第一版 optimal agent 推荐使用 risk-neutral expected reward 作为停止价值：

\[
V_{\mathrm{stop}}(b_t)
=
\max_{p \in \mathcal{P}} \mu_p^{(t)}
\]

含义：停止后选择当前 belief 下期望 reward 最高的路径。

这个目标虽然没有显式写入 σ_p 惩罚项，但 uncertainty 仍会通过未来注视的 **value of information** 影响策略。某个 fixation 如果能让未来 posterior mean 更可能区分真实最佳路径，就会提高：

\[
\mathbb{E}\left[V_{\mathrm{stop}}(b_{t+1})\right]
\]

从而被 agent 选择。

### 7.4 可选停止价值：决策置信度

如果研究问题更强调“减少不确定性后做决定”，可以定义路径最优概率：

\[
C(b_t)
=
\Pr\left(
Q_{p^*} \ge \max_{q \neq p^*} Q_q
\mid b_t
\right)
\]

其中 \(p^* = \arg\max_p \mu_p^{(t)}\)。

注意：8 条路径不是彼此独立的，因为不同路径会共享上层节点，例如 `(1,3,7)` 与 `(1,3,8)` 共享节点 1 和 3。因此估计 \(C(b_t)\) 时不应把 8 条路径当作独立高斯直接采样。更稳妥的做法是从 14 个节点层 belief 采样 reward 向量，再对每个样本计算 8 条路径总 reward 和最优路径：

\[
r^{(k)} \sim b_t(r), \qquad
p_{\mathrm{best}}^{(k)} = \arg\max_p \sum_{j \in p} r_j^{(k)}
\]

这样可以自动保留路径之间由共享节点带来的相关性。

一个可选的 risk-sensitive 停止价值为：

\[
V_{\mathrm{stop}}^{\lambda}(b_t)
=
\max_p \mu_p^{(t)}
- \lambda \left(1 - C(b_t)\right)
\]

第一版实现不建议默认使用该形式，因为它多引入 λ，并会让 agent 的目标从 expected reward maximization 变成 reward-confidence tradeoff。它适合作为后续分析模型。

---

## 八、最优注视策略

### 8.1 Fixation 动作价值

当剩余步数 h > 0 时，注视节点 f 的动作价值为：

\[
Q_h(b_t, i_t, f)
=
-c(i_t,f)
+
\mathbb{E}_{y \sim p(y \mid b_t,f)}
\left[
V_{h-1}\!\left(b_{t+1}, f\right)
\right]
\]

其中：

\[
b_{t+1} = \mathcal{B}(b_t, f, y)
\]

直觉：

- 当前多看一眼要付出成本 c；
- 但这一眼会改变 posterior belief；
- 如果改变后的 belief 能让未来停止价值提高，agent 就愿意继续看。

### 8.2 Stop 与 Fixate 的比较

最优价值函数：

\[
V_h(b_t,i_t)
=
\max\left(
V_{\mathrm{stop}}(b_t),
\max_f Q_h(b_t,i_t,f)
\right)
\]

最优策略：

\[
\pi^*(b_t,i_t,h)
=
\begin{cases}
\mathrm{stop},
& V_{\mathrm{stop}}(b_t) \ge \max_f Q_h(b_t,i_t,f) \\
\mathrm{fixate}(f^*),
& \text{otherwise}
\end{cases}
\]

\[
f^* = \arg\max_f Q_h(b_t,i_t,f)
\]

当剩余步数 h = 0 时，只允许 stop。

### 8.3 为什么不会“一眼看完”

posterior variance 的下降由固定的 τ_j²(f) 决定：

\[
\sigma_j^{2(t+1)}
=
\left(
\frac{1}{\sigma_j^{2(t)}} + \frac{1}{\tau_j^2(f)}
\right)^{-1}
\]

因为 \(\tau_j^2(f)\) 固定且随距离增大，单次 fixation 只能有限降低不确定性。  
agent 不能通过学习一个接近 0 的 σ_min 让所有节点一次性变得确定。  
是否继续看，取决于下一眼的 expected value of information 是否大于 fixation cost。

---

## 九、期望的计算方式

### 9.1 Monte Carlo 近似

严格计算：

\[
\mathbb{E}_{y \sim p(y \mid b_t,f)}
\left[
V_{h-1}(\mathcal{B}(b_t,f,y), f)
\right]
\]

需要对 14 维连续观测积分。第一版建议使用 Monte Carlo：

\[
Q_h(b_t,i_t,f)
\approx
-c(i_t,f)
+
\frac{1}{K}
\sum_{k=1}^{K}
V_{h-1}\!\left(
\mathcal{B}(b_t,f,y^{(k)}),
f
\right)
\]

\[
y_j^{(k)}
=
\mu_j^{(t)}
+
\sqrt{\sigma_j^{2(t)} + \tau_j^2(f)}
\;\epsilon_j^{(k)}, \qquad
\epsilon_j^{(k)} \sim \mathcal{N}(0,1)
\]

其中 K 是每个动作的 Monte Carlo 样本数。

### 9.2 Common Random Numbers

为了让策略计算可复现，并降低不同动作之间的采样噪声，建议使用 common random numbers：

- 对同一 planning depth 和同一 sample index，复用同一组标准正态 ε；
- 不同候选 fixation f 只通过各自的 predictive mean/std 映射成 y；
- 随机数由外部 seed 固定。

这会让 action value 的比较更稳定，也方便回归测试。

### 9.3 确定性近似

如果第一版实现需要更快、更稳定，也可以先加入一个低成本近似：

\[
y = \mu_t
\]

即只用 predictive mean 做一次“平均观测”更新。  
该近似可以准确反映 uncertainty 的降低，但无法捕捉未来观测改变路径排序带来的完整 value of information。因此它只能作为 debug 或 baseline，不应作为最终 optimal agent 的主结果。

---

## 十、Agent 参数与任务参数

optimal agent 中应区分三类量。

### 10.1 任务固定参数

| 参数 | 含义 | 是否学习 |
|---|---|---|
| l | 任务几何边长 | 否 |
| σ_min,init,task | 中央初始化观测的最小噪声 | 否 |
| α_init,task | 中央初始化观测的距离衰减系数 | 否 |
| σ_min,explore,task | 自由 fixation 观测的最小噪声 | 否 |
| α_explore,task | 自由 fixation 观测的距离衰减系数 | 否 |

### 10.2 初始 belief 参数

| 参数 | 含义 | 建议 |
|---|---|---|
| μ_prior | 节点 value 先验均值 | 固定为 3.5 |
| σ_prior | trial 开始时的内部不确定性 | 可由任务设定，或用 descriptive fit 的固定值作为对照 |

σ_prior 描述 agent 在看到 trial 前的内部不确定性水平。它可以作为实验条件或敏感性分析变量，但第一版不应在 optimal policy 内部学习。

### 10.3 Planning 控制参数

| 参数 | 含义 | 建议第一版 |
|---|---|---|
| T_max | 最大自由注视次数 | 与实验上限或分析窗口一致 |
| c_fix | 每次 fixation 成本 | 通过 sensitivity sweep 设定 |
| K | 每个动作的 Monte Carlo 样本数 | 从小 K 开始验证，再增大 |
| objective | 停止价值定义 | 默认 `max mu_path` |
| seed | Monte Carlo 随机种子 | 必须显式传入 |

这些是 planner 的设定，不是 descriptive fit 的 subject-level 参数。

### 10.4 Value Function 的适用范围

Bellman value function 总是相对于一个固定 POMDP 配置定义的。也就是说，下列量共同决定一个 planning problem：

```text
task geometry
observation parameters
fixation cost
horizon
prior / initial belief
stop objective
action constraints
```

如果这些量发生变化，旧的 \(V_h(b,i)\) 一般不再准确，需要重新求解或重新规划。

这不等于要求每个 trial 的真实 reward 向量都相同。当前任务允许：

```text
trial 1: r = r^(1)
trial 2: r = r^(2)
...
```

只要这些 trial 共享同一个任务结构、观测模型和 prior 解释，它们就是同一个 POMDP 下的不同 hidden state 实例。value function 的输入是 belief \(b_t\)，不是单纯的位置，因此不同 trial 会因为 belief 不同而得到不同 action value。

---

## 十一、与当前 descriptive model 的关系

### 11.1 共享部分

optimal agent 应复用当前已经拆分出的模块边界：

| 当前模块 | optimal agent 用途 |
|---|---|
| `task.py` | 节点数、合法路径、几何、编号校验 |
| `observation.py` | 距离衰减观测噪声 |
| `belief.py` | 高斯贝叶斯更新、路径 belief 聚合 |

其中 `belief.bayesian_update()` 的参数名当前是 `node_rewards`，但数学上该位置可以理解为“观测向量”。实现 optimal agent 时，建议新增语义更清楚的薄包装：

```python
bayesian_update_from_observation(mu, sigma, fixation_node, observation, ...)
```

内部仍可调用同一个更新公式，避免复制数值逻辑。

### 11.2 不共享部分

optimal agent 不应使用 descriptive exploration policy：

```text
fixation_scores()
fixation_prob()
beta_v / beta_u / beta_d
beta_side / beta_switch / beta_class
```

这些参数描述猴子的实际偏好，不是最优 agent 的目标函数。

optimal agent 的 fixation action 由 Bellman 方程产生，而不是由 softmax over descriptive logits 产生。

### 11.3 对照分析

实现后可以做三类对照：

1. **行为序列对照**：猴子的真实 fixation 序列 vs optimal agent fixation 序列。
2. **信息效率对照**：相同 fixation 次数下，路径层 uncertainty 降低多少。
3. **决策表现对照**：相同 trial 下，最终选择路径 reward 或正确率差异。

这些对照应在同一 task / observation / belief 定义下进行，否则不能解释为策略差异。

---

## 十二、推荐第一版实现规格

第一版 optimal agent 建议保持最小但完整：

```text
POMDP hidden state:
  r: ndarray(14,)       # 当前 trial 的真实 reward，agent 不直接访问

belief-state:
  mu: ndarray(14,)
  sigma: ndarray(14,)
  current_fixation: int
  remaining_steps: int

动作:
  stop
  fixate node 1..14

观测:
  y_j ~ Normal(mu_j, sigma_j^2 + tau_j^2(f))   # planning
  y_j = r_j + epsilon_j                        # simulation execution

更新:
  Gaussian Bayesian update over all 14 nodes

停止价值:
  V_stop = terminal_utility(mu, sigma, geom, planning_config)

成本:
  constant c_fix

规划:
  finite-horizon belief-state Bellman recursion
  Monte Carlo expectation with fixed seed

参数:
  agent_params 显式保存 prior / observation 参数，不自动读取猴子拟合结果
  planning_config 只保存 utility、MC、cost、execution mode 等规划控制项
```

推荐模块：

```text
model/planning.py
```

推荐核心函数：

```python
def normalize_agent_params(agent_params=None) -> dict:
    ...

def stop_value(mu, sigma, geom, config=None, rng=None) -> float:
    ...

def predictive_observation_samples(mu, sigma, fixation_node, dist_matrix,
                                   sigma_min, alpha_obs, n_samples, rng) -> np.ndarray:
    ...

def planning_update(mu, sigma, fixation_node, observation,
                    dist_matrix, sigma_min, alpha_obs) -> tuple[np.ndarray, np.ndarray]:
    ...

def action_values(mu, sigma, current_fixation, geom, agent_params, config, depth, rng) -> dict:
    ...

def optimal_action(mu, sigma, current_fixation, geom, agent_params, config, depth, rng) -> dict:
    ...

def run_optimal_trial(node_rewards, geom, agent_params, config, rng) -> dict:
    ...
```

返回结果建议包含：

```python
{
    "fixation_seq": list[int],
    "chosen_path": tuple[int, int, int],
    "mu_traj": ndarray(T+1, 14),
    "sigma_traj": ndarray(T+1, 14),
    "agent_params": dict,
    "config": dict,
    "mu_path_traj": ndarray(T+1, 8),
    "sigma_path_traj": ndarray(T+1, 8),
    "action_value_traj": list[dict],
    "stop_value_traj": list[float],
    "forced_stop": bool,
}
```

---

## 十三、实现与验证原则

1. **不要修改 descriptive pipeline**：optimal agent 新增在 planning 层，不改变 `descriptive.py` 的猴子行为模型。
2. **观测噪声固定**：σ_min 与 α_obs 来自任务配置，不进入 optimizer。
3. **随机性显式**：所有 Monte Carlo 和仿真观测都必须显式传入 seed 或 rng。
4. **先做小规模可解释测试**：
   - 单节点附近 fixation 应比远距离 fixation 更强降低该节点 uncertainty；
   - c_fix 很大时 agent 应更早 stop；
   - c_fix 很小时 agent 应更愿意继续采样；
   - T_max=0 时策略必须立刻 stop；
   - 完全对称 reward/belief 下，平局由 `LEGAL_PATHS` 顺序稳定打破。
5. **再做猴子对照分析**：只有当 planning 模块自身通过可解释测试后，才比较真实眼动与 optimal policy。

---

## 十四、核心区别总结

| 方面 | descriptive model | optimal agent |
|---|---|---|
| 问题类型 | 行为拟合模型 | POMDP / belief-state MDP |
| 目标 | 拟合猴子真实行为 | 计算任务约束下的最优策略 |
| 状态 | 真实 trial 回放中的 belief 轨迹 | hidden reward + belief sufficient statistics |
| fixation 选择 | softmax over fitted logits | Bellman optimal action |
| observation 参数 | 当前作为拟合模型参数比较 | 固定为任务约束 |
| uncertainty 作用 | 通过 β_u 描述猴子偏好 | 通过 value of information 影响策略 |
| stopping | sigmoid(D_t) 描述性停止 | stop vs fixate 的价值比较 |
| choice | softmax over fitted path logits | 选择 max μ_path |
| 参数解释 | subject-level behavioral parameters | task/planning configuration |

因此，optimal agent 不是“把猴子的 β 参数调到最优”，而是在相同 task / observation / belief 框架下，重新定义一个基于 Bellman 方程的主动采样和最优停止模型。
