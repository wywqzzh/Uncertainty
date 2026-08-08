# 基于 Value 与 Uncertainty 的猴子探索—选择模型

## 一、模型总述

该模型描述恒河猴在树状结构化决策任务（14 节点、8 条合法路径）中，如何在自由探索阶段基于内部价值表征与不确定性表征主动分配注视（fixation），每次注视通过距离衰减的贝叶斯更新同步调整所有节点的 belief，从而逐步降低不确定性并最终支撑路径选择。

建模立场：

- **planning 模型**（非价值学习）：形状→奖励映射已预学习。6 种几何图形（五角星/三角/圆/半圆/菱形/五边形）对应固定奖励值 1–6，在预训练阶段掌握。
- **uncertainty = 内部表征不确定性**：trial 开始时所有刺激物同时可见，不涉及隐藏信息揭示。uncertainty 是当前 trial 内对节点价值编码的不确定性。
- **眼动 = 主动信息采样**：自由探索阶段的眼动序列是模型中的主动操作，非被动记录。本质上是 belief-guided active sampling。
- **μ_prior 固定为 3.5**：所有图形奖励的均值 (1+2+3+4+5+6)/6 = 3.5，不作为拟合参数。
- **所有 uncertainty 以标准差 σ 表示**：方差 σ² 仅用于中间推导（贝叶斯更新、路径层累加）。
- **所有路径层计算仅在 8 条合法路径上进行**。
- **三阶段独立拟合**（exploration / stopping / choice），无联合 loss。

---

## 二、任务几何

任务采用左–右对称的树状结构，14 个节点用 1..14 编号，外加一个中央起始点 O（索引 0）。O 仅在 trial 初始化和阶段转换时使用，不参与奖励计算和自由探索的注视更新。

```
8 条合法路径（3 节点深度）:
  (1,3,7)  (1,3,8)  (1,4,9)  (1,4,10)
  (2,5,11) (2,5,12) (2,6,13) (2,6,14)
```

**左右侧划分**：

- 左侧节点 ID 集合：{1, 3, 4, 7, 8, 9, 10}
- 右侧节点 ID 集合：{2, 5, 6, 11, 12, 13, 14}

**四类空间位置（class）**：

| Class | 节点 | 位置含义 |
|---|---|---|
| class 1 | 1, 2 | 第一层分叉节点 |
| class 2 | 3, 4, 5, 6 | 第二层分叉节点 |
| class 3 | 7, 10, 11, 14 | 外侧叶节点 |
| class 4 | 8, 9, 12, 13 | 内侧叶节点（隐式基线，无独立 β 参数）|

几何常量固定：边长 l = 1.0，欧式距离矩阵为 15×15（索引 0 = 中央 O，索引 1..14 = 任务节点）。

---

## 三、数学预备

### 3.1 Z-Score 归一化

对向量 x = (x₁,…,x_N)，z-score 定义为：

\[
z(x_i) = \frac{x_i - \bar{x}}{\sigma_x}, \qquad
\bar{x} = \frac{1}{N}\sum_{j=1}^{N} x_j, \qquad
\sigma_x = \sqrt{\frac{1}{N}\sum_{j=1}^{N} (x_j - \bar{x})^2}
\]

稳定性保护：若 σ_x ≤ 10⁻¹²（即所有值近乎相等），则 z(x_i) = 0 对全部 i。

### 3.2 Softmax

对 logits 向量 S = (S₁,…,S_N)，概率分布为：

\[
P_i = \frac{\exp(S_i)}{\sum_{j=1}^{N} \exp(S_j)}, \qquad
\text{数值实现: } P_i = \frac{\exp(S_i - \max_k S_k)}{\sum_{j=1}^{N} \exp(S_j - \max_k S_k)}
\]

### 3.3 Sigmoid

\[
\operatorname{sigmoid}(x) = \frac{1}{1 + \exp(-x)}
\]

数值实现：x ≥ 0 时用 `1/(1+exp(-x))`，x < 0 时用 `exp(x)/(1+exp(x))`，避免溢出。

---

## 四、内部表征：节点级与路径级 Belief

### 4.1 节点级 Belief

对每个节点 i ∈ [1,14]，模型维护一个独立的高斯价值分布：

\[
V_i \sim \mathcal{N}(\mu_i, \sigma_i^2)
\]

其中 μᵢ 为当前对节点奖励值的内部估计，σᵢ 为编码不确定性（标准差）。

### 4.2 路径级 Belief

对任一路径 p = (i, j, k)（三个节点），假设节点价值独立，路径总价值分布为：

\[
Q_p = V_i + V_j + V_k \sim \mathcal{N}(\mu_p, \sigma_p^2)
\]

\[
\mu_p = \mu_i + \mu_j + \mu_k, \qquad
\sigma_p = \sqrt{\sigma_i^2 + \sigma_j^2 + \sigma_k^2}
\]

路径层 belief 由节点层 belief 派生而来，用于路径比较（stopping）和最终选择（choice）。8 条路径同时跟踪。

---

## 五、信念初始化

自由探索开始前，模型先建立统一先验。`initialization_mode=center_observation`
时再使用中央白点 O 的观测执行一次初始化贝叶斯更新；
`initialization_mode=prior_only` 时不使用中心观测，直接以统一先验开始自由探索。

### 5.1 先验

所有 14 个节点共享同一先验：

\[
V_i \sim \mathcal{N}(\mu_{\text{prior}}, \sigma_{\text{prior}}^2), \qquad
\mu_{\text{prior}} = 3.5 \text{ (固定)}
\]

σ_prior 为拟合参数（或指定固定值，见 §十一）。

### 5.2 中央视点的距离衰减观测

中央白点 f₀ = O 产生对每个节点 i 的观测。当前使用 additive-power 参数化：

\[
e_i=\frac{d(f_0,i)}{d_{\max}},\qquad
\sigma_{\mathrm{obs},i}(f_0)
=\sigma_{\min,\mathrm{init}}
+(\sigma_{\max,\mathrm{init}}-\sigma_{\min,\mathrm{init}})e_i^\gamma
\]

内部优化参数为 `log_sigma_min_obs_init`、`sigma_max_frac_obs_init` 和共享的
`gamma_obs`。其中：

\[
\log\sigma_{\max}
=\log\sigma_{\min}
+q(\log 30-\log\sigma_{\min}),\qquad q\in[0,1]
\]

因此 \(0.005\le\sigma_{\min}\le10\)、\(\sigma_{\min}\le\sigma_{\max}\le30\)，
且 \(1\le\gamma\le2\)。

其中：
- d(f₀, i)：中央 O 到节点 i 的欧式距离
- dmax：任务几何中任意两点间的最大距离

### 5.3 初始后验

\[
\sigma_i^{2(0)} = \left(\frac{1}{\sigma_{\text{prior}}^2} + \frac{1}{\sigma_{\mathrm{obs},i}^2(f_0)}\right)^{-1}
\]

\[
\mu_i^{(0)} = \sigma_i^{2(0)}\left(\frac{\mu_{\text{prior}}}{\sigma_{\text{prior}}^2} + \frac{r_i}{\sigma_{\mathrm{obs},i}^2(f_0)}\right)
\]

其中 r_i 是节点 i 的真实奖励。更新直接使用真实值，不显式采样单次观测。

### 5.4 初始化参数模式（update_mode）

初始化与后续探索使用**相同的贝叶斯更新形式**，但参数可配置为不同程度共享：

| update_mode | 初始化用 | 探索用 | 说明 |
|---|---|---|---|
| `separate`（默认）| log σ_min,init + q_init | log σ_min,explore + q_explore | 两套端点参数，γ 共享 |
| `init_sigma` | log σ_min,init + q | log σ_min,explore + q | σ_min 分开，q 与 γ 共享 |
| `single` | log σ_min + q | log σ_min + q | 端点参数和 γ 全部共用 |

`prior_only` 不执行初始化观测，因此只允许与 `single` 组合；否则初始化阶段的
独立噪声参数不会参与任何计算，无法由数据识别。

---

## 六、信念更新（探索过程）

自由探索阶段，每次有效注视后对所有 14 个节点同步进行贝叶斯更新。

### 6.1 距离衰减观测噪声

注视位置 f_t（当前注视节点的坐标）对任一节点 j 产生的观测噪声为：

\[
e_{t,j}=\frac{d(f_t,j)}{d_{\max}},\qquad
\sigma_{\mathrm{obs},j}(f_t)
=\sigma_{\min,\mathrm{explore}}
+(\sigma_{\max,\mathrm{explore}}-\sigma_{\min,\mathrm{explore}})e_{t,j}^{\gamma}
\]

探索阶段端点由 `log_sigma_min_obs_explore` 和 `sigma_max_frac_obs_explore`
确定；`gamma_obs` 与初始化阶段共享。噪声方差裁剪到 ≥ 10⁻¹⁶。

**直觉**：被直接注视的节点更新最强（d=0 → σ_obs = σ_min），越远节点更新越弱；最大距离处 σ_obs = σ_max。γ 控制中间距离处曲线的弯曲程度。全程一次注视同时更新全图 14 个节点。

### 6.2 贝叶斯更新

给定节点 j 在 t 时刻更新前的 belief (μ_j^{(t)}, σ_j^{2(t)})，注视 f_t 后：

\[
\sigma_j^{2(t+1)} = \left(\frac{1}{\sigma_j^{2(t)}} + \frac{1}{\sigma_{\mathrm{obs},j}^2(f_t)}\right)^{-1}
\]

\[
\mu_j^{(t+1)} = \sigma_j^{2(t+1)}\left(\frac{\mu_j^{(t)}}{\sigma_j^{2(t)}} + \frac{r_j}{\sigma_{\mathrm{obs},j}^2(f_t)}\right)
\]

这是标准高斯贝叶斯更新的 precision-weighted 形式：新 σ² 是旧的 precision（1/σ²）与观测 precision（1/σ²_obs）之和的倒数；新 μ 是旧 μ 与真实奖励 r_j 按各自 precision 加权的平均。

数值保护：σ² 裁剪到 ≥ 10⁻¹⁶ 以避免除零。

---

## 七、探索策略：下一次注视选择

在时刻 t，有当前 belief (μ, σ) 和当前位置 i_t（上次注视的节点），目标是决定下一个注视哪个节点 i_{t+1}。

### 7.1 连续特征

对每个候选节点 i，提取 3 个连续特征（shape=(14, 3)）：

\[
\text{raw}_i^{(t)} = [\; \mu_i^{(t)},\; \sigma_i^{(t)},\; d(i_t, i)\; ]
\]

### 7.2 特征归一化

连续特征在进入打分前支持两种尺度处理模式：

**(a) stepwise_zscore（默认）**：每步在 14 个候选节点内，对每个特征列独立做 z-score：

\[
\tilde{\mu}_i^{(t)} = z_t(\mu_i^{(t)}), \qquad
\tilde{\sigma}_i^{(t)} = z_t(\sigma_i^{(t)}), \qquad
\tilde{d}_i^{(t)} = z_t(d(i_t, i))
\]

其中 z_t(·) 是在 14 个候选节点上的 z-score（若该列标准差 ≤ 10⁻¹² 则全为 0）。这种方式保证了参数解释为"相对权重"——例如 β_v 衡量的是"比其他候选节点高多少个标准差"的 value 吸引力。

**(b) raw**：不做任何归一化，直接用原始值（`\tilde{x}_i = x_i`）。此时参数解释为"原始物理尺度上的权重"。
距离在打分前仍会减去 14 个候选距离的均值；这只是 softmax 的共同常数
变换，不改变距离的单位或任意两个候选之间的 logit 差。

### 7.3 离散偏置项

根据 `enabled_biases` 配置，以下偏置可按需激活（未激活项的 β 不出现在优化器中，贡献为 0）：

所有 bias 特征都在当前 14 个候选节点内中心化。若原始特征为 (x_i)，
实际进入 logit 的特征为：

\[
x_{c,i}=x_i-\frac{1}{14}\sum_{j=1}^{14}x_j
\]

中心化只给 14 个 logits 同时减去一个共同常数，因此不改变 softmax 概率、
NLL 或系数表示的候选节点间 logit 差；它不是额外的正则化约束。

**(a) 左右侧偏好（side）**：

\[
S_c(i) = \begin{cases} +0.5 & \text{节点 i 在左侧} \\ -0.5 & \text{节点 i 在右侧} \end{cases}
\]

贡献：β_side · S_c(i)。β_side 仍直接表示左侧相对右侧的 logit 差；
β_side > 0 表示偏好左侧节点。

**(b) 左右侧切换偏好（switch）**：

\[
W_c(i_t,i) = \begin{cases}
0 & i_t=O \\
+0.5 & i_t \neq O \text{ 且节点 } i \text{ 与 } i_t \text{ 不同侧} \\
-0.5 & \text{同侧}
\end{cases}
\]

当前位置是中央 O 时该项对所有候选均为 0。贡献：β_switch · W_c；
β_switch 仍表示换侧相对同侧的 logit 差。

**(c) 空间位置偏好（class）**：

节点分属四类位置（见 §二），以 class 4 为隐式基线。三个显式 dummy
分别减去其在 14 个节点中的比例 (2/14,4/14,4/14)：

\[
\sum_{k=1}^{3}\beta_{classk}
\left(\mathbf{1}[c_i=k]-\frac{n_k}{14}\right),
\qquad (n_1,n_2,n_3)=(2,4,4)
\]

**(d) 有向树结构偏好（tree）**：

在包含中心点 O 的树图上计算边数距离 (d_{\mathrm{tree}})。对当前位置
(i_t) 和候选节点 (f)，原始 signed tree distance 为：

\[
T(i_t,f)=
\begin{cases}
+d_{\mathrm{tree}}(i_t,f), & f\text{ 是 }i_t\text{ 的后代}\\
0, & f=i_t\\
-d_{\mathrm{tree}}(i_t,f), & \text{其他关系}
\end{cases}
\]

ancestor、sibling、cousin 和跨树转移都为负；跨树路径经过 O。第一眼
(i_t=O) 时该特征对全部候选为 0。进入 logit 前按 14 个候选中心化为
(T_c)，贡献为 β_tree · T_c。β_tree > 0 表示相对偏好沿当前分支向后代移动。

### 7.4 节点打分与注视概率

`exploration_policy=direct` 使用当前 belief 的节点 value 和 uncertainty 直接打分：

综合连续特征（归一化后）和离散偏置，节点 i 的打分为：

\[
S_i^{(t)} =
\beta_v^{\mathrm{explore}}\,\tilde{\mu}_i^{(t)}+ \beta_u^{\mathrm{explore}}\,\tilde{\sigma}_i^{(t)}- \beta_d\,\tilde{d}_{c,i}^{(t)}+ \sum_{\text{bias}} \text{bias}_i
\]

其中 (\tilde d_c) 是当前 choice set 内中心化后的距离；在
`stepwise_zscore` 下 z-score 本身已为零均值。中心化前后的距离项只相差
共同 logit 常数。`use_distance=False` 时 β_d 不进入优化向量，整个距离项为 0。

β 参数含义：

| 参数 | 含义 | 约束 |
|---|---|---|
| β_v | 相对 value 越高，节点越有吸引力 | ≥ 0 |
| β_u | 相对 uncertainty 越高，节点越值得确认 | 允许负值 |
| β_d | 相对距离越远，跳转成本越高 | ≥ 0 |
| β_side | 左侧位置偏好 | signed |
| β_switch | 左右侧切换偏好 | signed |
| β_class1/2/3 | 空间位置类别偏好 | signed |
| β_tree | 沿当前树分支朝后代移动的偏好 | signed |

### 7.5 Focal one-step lookahead

`exploration_policy=lookahead_focal` 不使用 β_v 或 β_u。对每个候选注视点 f，
模型只在临时 belief 中假设观测 f，同时预见其他 13 个节点按当前 retention
遗忘。临时 belief 只用于本次打分，随后立即丢弃；真实 belief 仍只由数据中
实际发生的 fixation 更新。

候选点的直接观测方差记为 ν_f²。完整预测观测为：

\[
O_f \mid b_t,f \sim \mathcal N(\mu_f,\sigma_f^2+\nu_f^2)
\]

临时 posterior 方差及其随机均值的标准差为：

\[
\sigma_{f,\mathrm{temp}}^2=
\left(\frac{1}{\sigma_f^2}+\frac{1}{\nu_f^2}\right)^{-1},
\qquad
s_f=\sqrt{\sigma_f^2-\sigma_{f,\mathrm{temp}}^2}
\]

令 Y_f~N(m_f,s_f²) 表示包含 f 的最佳临时路径，C_f 表示不包含 f 的
最佳临时路径，则一步前瞻价值具有闭式解：

\[
Q(f)=C_f+(m_f-C_f)\Phi(z_f)+s_f\phi(z_f),
\qquad z_f=\frac{m_f-C_f}{s_f}
\]

当 s_f≤10⁻¹² 时，Q(f)=max(C_f,m_f)。定义当前最佳路径价值为
V(b_t)=max_p μ_p，前瞻增益为 A(f)=Q(f)-V(b_t)。候选点打分为：

\[
S_f^{(t)}=\beta_q\,\tilde A(f)-\beta_d\,\tilde d(i_t,f)
+\sum_{\mathrm{bias}}\mathrm{bias}_f
\]

`raw` 直接使用 A 和距离；`stepwise_zscore` 分别在 14 个候选点内标准化
A 和距离。该闭式计算不需要 Monte Carlo 样本数或 planning seed。

可选的 `lookahead_objective=path_confidence` 把终端目标改为正确识别真实
最佳路径的概率。令

\[
\pi_p(b)=P(R_p\geq R_q,\ \forall q\neq p\mid b),
\qquad
U_{\mathrm{conf}}(b)=\max_p\pi_p(b),
\]

则

\[
Q_{\mathrm{conf}}(f)
=
\mathbb E_{O_f\mid b_t,f}
\left[U_{\mathrm{conf}}(b_{t,f}^{\mathrm{temp}}(O_f))\right],
\qquad
A_{\mathrm{conf}}(f)=Q_{\mathrm{conf}}(f)-U_{\mathrm{conf}}(b_t).
\]

实现从节点层采样 reward 后再聚合路径，以保留共享节点造成的路径相关性；
固定标准正态样本和 Gauss–Hermite 求积使 Python 与 Numba loss 可重复。
该 objective 的 \(\beta_q\) bounds 为 \([0,50]\)，与 expected-reward
objective 的 \([0,200]\) 不可直接比较。

**注视概率分布**（softmax over 14 nodes）：

\[
P(i_{t+1}=i \mid i_1,\dots,i_t) = \frac{\exp(S_i^{(t)})}{\sum_{j=1}^{14} \exp(S_j^{(t)})}
\]

无单独的 softmax temperature 参数（beta_t1 已删除，即隐式 temperature = 1）。允许重复访问同节点。

---

## 八、探索停止规则

在每个时间步 t（信念更新后），模型判断是否停止探索。停止是概率性的，由当前路径信念的决策确定性 D_t 决定。

### 8.1 决策确定度 D_t

先从 8 条路径中找出"领先路径"和"次优路径"：

\[
p_{\text{lead}}^{(t)} = \arg\max_p \mu_p^{(t)}, \qquad
p_{\text{runner-up}}^{(t)} = \arg\max_{p \neq p_{\text{lead}}^{(t)}} \mu_p^{(t)}
\]

定义决策确定度：

\[
D_t = \frac{\mu_{p_{\text{lead}}}^{(t)} - \mu_{p_{\text{runner-up}}}^{(t)}}
{\sqrt{ \sigma_{p_{\text{lead}}}^{2(t)} + \sigma_{p_{\text{runner-up}}}^{2(t)} + 10^{-8} }}
\]

分子：当前最佳路径与次优路径之间的估计价值差。
分母：两条竞争路径的联合不确定性尺度（+10⁻⁸ 防止除零）。

D_t 越大，表示在当前内部状态下，模型对"哪条路径最值得选"已有更大把握。

### 8.2 停止概率

在完成时刻 t 的信念更新后，停止概率为：

\[
P(y_t=1) = \operatorname{sigmoid}\!\bigl(\beta_s\,(D_t - \theta_{\text{stop}})\bigr)
\]

其中：
- y_t = 1：探索在时刻 t 终止
- y_t = 0：探索继续到下一注视
- θ_stop：停止阈值（D_t 超过此值后停止概率 > 0.5）
- β_s：sigmoid 陡峭度（β_s > 0，越大越接近硬阈值）

每个 trial 在每个时间步都逐次评估停止；实际探索长度由 D_t 的增长速度动态决定。不同 trial 的探索次数因此不同。

---

## 九、最终路径选择

探索结束后（时刻 T），模型根据末时刻的路径层 belief 对 8 条路径生成选择概率。

### 9.1 路径层特征（归一化后）

先构造路径层连续特征（shape=(8, 2)）：

\[
\text{raw}_p = [\; \mu_p^{(T)},\; \sigma_p^{(T)}\; ]
\]

然后应用与探索一致的两种尺度处理模式之一：
- `stepwise_zscore`：在 8 条路径内对 μ_p 和 σ_p 分别 z-score
- `raw`：不归一化

### 9.2 路径打分

\[
S_p = \beta_v^{\mathrm{choice}}\,\tilde{\mu}_p + \beta_u^{\mathrm{choice}}\,\tilde{\sigma}_p
\]

其中 `\tilde{\mu}_p, \tilde{\sigma}_p` 为归一化后的值。β_v^choice ≥ 0，表示相对 value 越高的路径越容易被选。β_u^choice 可为负——此时相对 uncertainty 越高的路径越不易被选（uncertainty avoidance）。

### 9.3 选择概率

\[
P(\text{choose } p) = \frac{\exp(S_p)}{\sum_{q=1}^{8} \exp(S_q)}
\]

---

## 十、损失函数与拟合

### 10.1 探索损失（Teacher Forcing）

对每个 trial，按真实注视序列逐步预测下一眼位置。默认
`first_fixation_mode=predict` 的损失为：

\[
\log\mathcal{L}_{\text{explore}}(\theta_{\text{explore}}) =
\sum_{t=1}^{T} \log P(f_t \mid f_1,\dots,f_{t-1}\,;\,\theta_{\text{explore}})
\]

- t=0 时刻仅做初始化，不预测。
- 从初始化后的 t=1 开始预测第一个真实注视 f₁。
- 损失 = −Σ log P(真实注视 | 历史)。
- 所有 trial 损失求和。

当 `first_fixation_mode=condition` 时，第一眼不产生损失，但仍使用真实第一眼
及当前 observation 规则更新 belief；模型从更新后的状态预测第二眼：

\[
\log\mathcal{L}_{\text{explore,condition}} =
\sum_{t=2}^{T}\log P(f_t\mid f_1,\ldots,f_{t-1};\theta_{\text{explore}})
\]

因此长度为 0 或 1 的注视序列对条件 exploration NLL 的贡献为 0。

### 10.2 停止损失（Binary Cross-Entropy）

对长度为 T 的探索序列，生成 T+1 个标签：

\[
y_0, y_1, \dots, y_T, \quad
y_t = \begin{cases} 0 & t < T \text{（继续探索）} \\ 1 & t = T \text{（停止）} \end{cases}
\]

\[
\log\mathcal{L}_{\text{stop}} =
\sum_{t=0}^{T} \Bigl[ y_t \log \pi_t + (1-y_t)\log(1-\pi_t) \Bigr], \quad
\pi_t = P(y_t=1)
\]

- D_t 序列由 exploration 输出的信念轨迹计算（不重新生成 belief）。
- 这是 sequential survival model：模型在每个时间步都预测"现在是否停止"。

### 10.3 选择损失

对每个 trial，取末时刻 T 的路径层 belief：

\[
\log\mathcal{L}_{\text{choice}} =
\log P(c \mid \mu_p^{(T)}, \sigma_p^{(T)}\,;\,\theta_{\text{choice}})
\]

其中 c 是真实选择的路径。对于无有效探索注视的 trial（仅盯中心点），直接使用初始化后的节点表征构造路径层表征。

### 10.4 拟合策略

**三阶段独立拟合**：先拟合 exploration，然后以 exploration 输出的信念轨迹为输入分别拟合 stopping 和 choice。

```
fit_exploration() → explore_params
  ↓
compute_belief_trajectories(explore_params) → 信念轨迹
  ↓
fit_stopping(信念轨迹) → stop_params
fit_choice(trials, 信念轨迹) → choice_params
```

exploration 是上游模块；stopping 和 choice 是下游模块，二者互不依赖。

**优化器**：支持 4 种策略（对每个阶段独立使用）：

| 优化器 | 策略 | 多重启 |
|---|---|---|
| `lbfgsb` | scipy L-BFGS-B；仅采用成功、有限、shape 正确且边界合法的结果，并重新计算 NLL；失败 restart 回退到有效起点 | 是（每次 jitter 初始点 5% bound）|
| `de` | scipy differential_evolution；执行 `n_global_restarts` 次独立全局搜索并选择最低 NLL | 是（全局多重启）|
| `de_lbfgsb` | 每次先 DE 全局搜索，再 L-BFGS-B polish；仅在局部结果成功、有限且严格更优时采用，最后跨全局重启选择最低 NLL | 是（全局多重启）|
| `cmaes` | CMA-ES（需 `pip install cma`）| 否 |

**加速**：Numba JIT 编译的内核直接在批量 padded 数组上计算 NLL；joblib 支持按 trial 分块的跨核心并行（n_jobs 参数）。

当前真实数据主拟合使用 `sampled_mean` 且 `observation_samples=1`：一次记录到的有效 fixation 对应一次整体观测事件。`M` 不再用于数值积分；不可观测内部噪声的 Monte Carlo 边缘化应使用独立的数值积分维度，不能通过增大 `observation_samples` 替代。

---

## 十一、模型族配置

模型通过 `model_spec` dict 控制多个维度的切换，实现受控的模型族比较。所有维度保持默认时等价于主模型的完整语义。

### 11.1 配置维度总览

| 维度 | 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `sigma_prior_mode` | `learn` / `fixed` | `learn` | σ_prior 是否拟合 |
| `update_mode` | `single` / `init_sigma` / `separate` | `separate` | 初始化与探索参数分离程度 |
| `initialization_mode` | `center_observation` / `prior_only` | `center_observation` | 是否使用中心观测更新统一先验 |
| `first_fixation_mode` | `predict` / `condition` | `predict` | 第一眼进入损失还是仅作为条件 |
| `exploration_policy` | `direct` / `lookahead_focal` | `direct` | 当前 belief 直接打分或 focal 一步前瞻 |
| `normalization` | `raw` / `stepwise_zscore` | `stepwise_zscore` | 连续特征归一化方式 |
| `enabled_biases` | `side`/`switch`/`class`/`tree` 的任意子集 | `(side,switch,class)` | 离散偏置开关 |
| `use_distance` | `True` / `False` | `True` | 是否拟合几何距离成本 β_d；默认值不写入 metadata |
| `fixed_gamma_obs` | `None` / `[0.01,5]` 内的数值 | `None` | 固定观测噪声曲率；固定时 γ 不进入优化向量 |

### 11.2 sigma_prior_mode：σ_prior 是否自由

- **learn**（默认）：σ_prior 作为待拟合参数进入优化器，bounds (0.2, 60.0)。
- **fixed**：σ_prior 固定为用户指定的 `sigma_prior_value`（如 10.0），不再出现在优化参数中。此时探索参数减少 1 个。

在目录命名中，`fixed` 模式产生前缀 `spf-{value}-`（例如 `spf-10.0-` 表示 σ_prior 固定为 10.0）。这是实际结果中使用的设置。

### 11.3 update_mode：初始化与探索参数分离

控制初始化和探索使用的观测噪声参数是共享还是独立：

| 模式 | 初始化参数 | 探索参数 | 参数数变化 |
|---|---|---|---|
| `single` | log σ_min, q | log σ_min, q | 两阶段共用一套端点参数 |
| `init_sigma` | log σ_min,init, q | log σ_min,explore, q | 最小噪声分开，q 共用 |
| `separate`（默认）| log σ_min,init, q_init | log σ_min,explore, q_explore | 两套独立端点参数 |

数学上所有模式使用完全相同的贝叶斯更新公式，区别仅在于观测噪声函数的
σ_min 与 σ_max 端点来自哪些参数。q 是 σ_max 在 log 尺度上从 σ_min 到硬上界
30 的相对位置；γ 在三种模式中均共享。

- `single` 假设初始化（中央注视）与探索（自由注视）的信息获取质量相同。
- `init_sigma` 假设最大端点的相对位置 q 相同，但最小噪声水平不同（中央注视 vs 自由注视）。
- `separate` 假设初始化与探索在两个参数上都可能不同——这是最灵活的模式。

### 11.4 normalization：连续特征归一化方式

控制探索的连续特征 (μ, σ, d) 和选择的路径特征 (μ_p, σ_p) 在进入线性打分前如何归一化：

| 模式 | 含义 | 参数解释 |
|---|---|---|
| `stepwise_zscore`（默认）| 每决策步在候选集合内独立 z-score | 相对权重（"比其他候选高几个标准差"）|
| `raw` | 不做归一化 | 原始物理尺度上的权重 |

`stepwise_zscore` 将参数从"绝对尺度上的权重"转化为当前决策集合内的相对权重。

### 11.5 enabled_biases：离散偏置开关

控制探索打分中的哪些离散偏置项激活。未激活的偏置项其 β 参数不出现在优化器参数列表中（相当于 β=0 且不占用自由度）。有效组合：

| 偏置集 | 额外参数 | 语义 |
|---|---|---|
| (side,) | 1 | 仅左右偏好 |
| (switch,) | 1 | 仅切换偏好 |
| (class,) | 3 | 仅空间位置偏好 |
| (tree,) | 1 | 仅有向树结构偏好 |
| (side,switch,class)（默认）| 5 | 全偏置 |
| (side,switch,class,tree) | 6 | 四个 bias 家族全部启用 |

### 11.6 参数总数的计算

默认配置（separate + stepwise_zscore + all biases + sigma_prior_mode=learn）下：

- 探索：σ_prior(1) + 两阶段噪声端点(4) + 共享 γ(1) + β_v/β_u/β_d(3) + β_side/β_switch(2) + β_class1/2/3(3) = **14**
- 停止：θ_stop + β_s = **2**
- 选择：β_v^choice + β_u^choice = **2**
- 总计：**18** 个 subject-level 参数 + 1 个固定常量 (μ_prior=3.5)

具体参数数量随 model_spec 而变化。在结果页使用的 `spf-10.0`（sigma_prior_mode=fixed）配置下，探索参数减为 13 个。
在 `separate + fixed sigma_prior + forgetting + lookahead_focal` 下，β_q 替换
β_v 和 β_u，因此 exploration 同样为 13 个自由参数；临时 planning belief
不写入 `mu_traj/sigma_traj`。

对本次固定 β_u=70、启用 forgetting 的 direct bias 结构选择实验，自由参数数为：

\[
k=7+I_d+I_{side}+I_{switch}+3I_{class}+I_{tree}
\]

因此无 bias 且无距离时 (k=7)，原候选结构 `side+switch+class+distance`
为 (k=13)，五个特征家族全部启用时 (k=14)。

当前主候选结构固定为 `switch+class+tree+distance`（不含 side），因此同样有
13 个自由参数。其固定设置为 `separate + center_observation + predict first +
raw + expected + sigma_prior=5 + beta_u=70 + forgetting + direct policy`。
当设置 `fixed_gamma_obs=1` 时，γ 仍保存于完整参数字典并用于前向计算，但从
`optimizer_param_keys` 和 BIC 参数数中删除，因此该模型有 12 个自由参数。

---

## 十二、参数总表

| 参数 | 键名 | 阶段 | 约束 | Bounds | 默认值 |
|---|---|---|---|---|---|
| μ_prior | `mu_prior` | 初始化 | fixed | — | 3.5 |
| σ_prior | `sigma_prior` | 初始化/探索 | > 0 | (0.2, 60.0) | 10.0 |
| log σ_min,init | `log_sigma_min_obs_init` | 初始化 | finite | (log 0.005, log 10.0) | log 0.2 |
| q_init | `sigma_max_frac_obs_init` | 初始化 | [0, 1] | (0.0, 1.0) | 由 σ_min=0.2, σ_max=2.5 转换 |
| log σ_min,explore | `log_sigma_min_obs_explore` | 探索 | finite | (log 0.005, log 10.0) | log 0.2 |
| q_explore | `sigma_max_frac_obs_explore` | 探索 | [0, 1] | (0.0, 1.0) | 由 σ_min=0.2, σ_max=2.5 转换 |
| γ | `gamma_obs` | 初始化/探索 | [0.01, 5] | (1.0, 2.0) | 1.5 |
| β_v | `beta_v` | 探索 | ≥ 0 | (0.0, 20.0) | 0.33 |
| β_u | `beta_u` | 探索 | signed | (-200.0, 200.0) | 0.5 |
| β_q | `beta_q` | lookahead 探索 | ≥ 0 | reward: (0.0, 200.0); confidence: (0.0, 50.0) | 10.0 |
| β_d | `beta_d` | 探索 | ≥ 0 | (0.0, 3.0) | 0.0 |
| β_side | `beta_side` | 探索 | signed | (-3.0, 3.0) | 0.0 |
| β_switch | `beta_switch` | 探索 | signed | (-3.0, 3.0) | 0.0 |
| β_class1 | `beta_class1` | 探索 | signed | (-6.0, 6.0) | 0.0 |
| β_class2 | `beta_class2` | 探索 | signed | (-6.0, 6.0) | 0.0 |
| β_class3 | `beta_class3` | 探索 | signed | (-6.0, 6.0) | 0.0 |
| β_tree | `beta_tree` | 探索 | signed | (-3.0, 3.0) | 0.3 |
| θ_stop | `theta_stop` | 停止 | — | (-8.0, 15.0) | 1.5 |
| β_s | `beta_s` | 停止 | > 0 | (0.01, 30.0) | 3.0 |
| β_v^choice | `beta_choice_v` | 选择 | ≥ 0 | (0.0, 20.0) | 1.0 |
| β_u^choice | `beta_choice_u` | 选择 | signed | (-200.0, 200.0) | -0.5 |

**single 模式替代键**：`log_sigma_min_obs`、`sigma_max_frac_obs`，替代四个 init/explore 端点参数；`gamma_obs` 保持不变。

上表给出通用默认优化边界。当前主候选的 100-seed 边界敏感性实验使用
`expanded_main` preset，仅把以下三类边界改为：

- `sigma_min_obs_init/explore`: `[0.0005, 10]`，内部仍优化其对数；
- `gamma_obs`: `[0.01, 5]`；
- `beta_switch`: `[-10, 10]`。

其他边界（包括 `retention=[0,1]`）保持不变。每个拟合结果同时保存
`optimizer_bound_preset` 和完整 `optimizer_bounds`，诊断图以结果中的实际边界为准。

`single + gamma_obs=1` 的宽噪声敏感性实验使用
`wide_noise_single_bias4` preset：`sigma_min_obs` 下界为 `0.0001`，
`beta_switch` 与三个 class 系数范围为 `[-10,10]`；实验同时通过
`sigma_max_cap=200` 把 `sigma_max_obs` 上界设为 200。该 preset 仅在显式选择时
生效，不改变默认优化边界。

**参数语义注意事项**：

- 在 `stepwise_zscore` 下，β_v、β_u、β_d 作用于当前候选集合内的相对量；在 `raw` 下则作用于原始尺度。
- β_switch 在当前位置为 O（初始化后的第一步）时自动为 0。
- 探索参数的实际键列表由 `model_spec` 动态决定（见 §十一）。

---

## 十三、模块时序接口

1. **初始化** → 中央白点 + 先验参数 + 真实奖励 → `init_belief()` → 初始 μ_i^{(0)}, σ_i^{(0)}（shape=(14,)）
2. **信念更新** → 当前 belief + 注视位置 → `bayesian_update()` → 新 μ_i^{(t+1)}, σ_i^{(t+1)}
3. **路径派生** → 节点 belief → `compute_path_stats()` → μ_p^{(t)}, σ_p^{(t)}（shape=(8,)，8 条路径）
4. **探索采样** → 当前 belief + policy + 归一化模式 + 偏置配置 → `exploration_fixation_prob()` → 14 节点注视概率
5. **停止判断** → 路径 belief → `decision_certainty()` → D_t → `stop_probability()` → P(stop)
6. **路径选择** → 末时刻路径 belief + 归一化模式 → `choice_prob()` → 8 路径选择概率

依赖关系：

```
exploration（先拟合）
  ├──→ 输出信念轨迹
  │      ├──→ stopping（在信念轨迹上独立拟合）
  │      └──→ choice（在末时刻信念上独立拟合）
```

stopping 与 choice 之间无直接耦合。
