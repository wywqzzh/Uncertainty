# 基于 Value 与 Uncertainty 的猴子探索过程模型：问题定义文档

## 一、文档目的

本文档用于明确当前 **基于 value 和 uncertainty 的探索—选择模型** 的整体框架与关键问题。目标不是立即给出最终模型，而是先确定：

1. 模型要描述什么；
2. 模型由哪些部分构成；
3. 在正式建模前，哪些问题需要先定义清楚。

这样可以为后续推导、仿真和拟合提供清晰边界，避免无约束扩展。

---

## 二、模型总述

该模型用于解释猴子在树状结构化决策任务中的 **自由探索过程** 与 **最终路径选择过程**。核心思想是：猴子在自由探索阶段并非随机扫视，而是基于当前内部的价值表征与不确定性表征，主动分配注视；每次注视又会更新节点和路径的内部表征，逐步降低不确定性，并最终支持路径选择。

因此，模型需要同时描述两个过程：

### 1. 探索过程
在自由探索阶段，猴子需要决定：

- 当前优先看哪个节点；
- 是否继续沿当前分支向下；
- 是否跳转到其他分支；
- 是否回访已看过的节点。

这一过程可视为 **基于 value 和 uncertainty 的主动信息采样过程**。

### 2. 选择过程
探索结束后，猴子基于当前内部表征比较各条合法路径，并在选择阶段完成最终路径确认。因此，模型既要解释“看了什么”，也要解释“为什么最终选了这条路径”。

---

## 三、基本建模立场

### 1. 该模型是 planning 模型，而非价值学习模型
猴子在正式实验前已掌握图形—奖励映射，因此模型重点不是学习奖励值，而是描述：

- 如何在单个 trial 中采样和整合节点信息；
- 如何在有限时间内比较路径价值；
- 如何在不确定性下降后完成选择。

### 2. uncertainty 表示内部表征不确定性
由于所有节点和图形在 trial 开始时同时可见，环境中不存在“隐藏后再揭示”的信息。因此，uncertainty 表示的是：

- 对单个节点价值表征的不确定性；
- 对路径总价值表征的不确定性；
- 对当前最优路径判断的不确定性。

### 3. 眼动是主动采样行为
自由探索阶段的眼动序列不是被动记录，而是模型中的主动操作。模型需要解释：

- 下一眼看哪里；
- 每次注视后内部 belief 如何更新。

因此，该模型本质上是一个 **belief-guided active sampling model**。

### 4. 当前模型族约定

当前版本采用以下统一约定：

- `mu_prior` 在 exploration 中固定为 `3.5`，不再作为待拟合参数；
- 中央白点仅在 trial 开始时用于初始化更新一次，此后不作为探索阶段的更新点；
- 每一步都对全部 14 个任务节点计算下一次注视概率，允许重复访问；
- exploration 的下一眼打分包含 value、uncertainty、距离成本，以及可选的左右偏好、左右侧切换偏好和空间位置偏好项；
- 所有路径层计算与最终选择概率仅在 8 条合法路径上进行；
- 模型参数拟合以 **subject** 为单位进行；
- 文中所有 uncertainty 参数均以标准差 \(\sigma\) 表示；方差仅用于中间推导与路径层累加；
- 当前版本不定义 exploration、stopping 和 choice 的联合总 loss，而采用分阶段独立拟合。

在以上统一约定下，模型额外引入 3 个可配置维度：

1. **update 机制**
   - `single`：初始化与自由探索共用一套更新参数 `sigma_obs`、`alpha_obs`；
   - `init_sigma`：初始化和自由探索共享 `alpha_obs`，但使用不同的 `sigma_obs_init` 与 `sigma_obs_explore`；
   - `separate`：初始化与自由探索使用两套完整参数 `sigma_obs_init`、`alpha_obs_init` 和 `sigma_obs_explore`、`alpha_obs_explore`。
2. **bias 选择**
   - 左右偏好 `side`、左右侧切换偏好 `switch`、空间类别偏好 `class` 均可通过模型配置独立开关；
   - 其中 `class` 表示 `beta_class1/2/3` 作为一个整体同时启用或同时关闭。
3. **归一化方式**
   - `raw`：连续 regressor 不做归一化；
   - `global_scaling`：先计算全部有效候选动作的原始连续 regressor，再在整批样本列上做统一 z-score；
   - `stepwise_zscore`：在每个决策集合内部，对连续 regressor 分别做 z-score。

其中，**归一化只作用于连续 regressor**：

- exploration 中的节点 value、节点 uncertainty、距离；
- choice 中的路径 value、路径 uncertainty。

离散 bias 项（`side`、`switch`、`class1/2/3`）始终保持原始 dummy 编码，不参与归一化。

---

## 四、模型结构

模型可分为以下几个部分：

### 1. 内部表征层
维护节点和路径的内部状态，包括：

- value；
- uncertainty；
- 当前竞争路径之间的可分性。

### 2. 采样决策层
根据当前内部状态决定下一次注视位置。该过程由 value、uncertainty、距离成本和位置偏好共同驱动。

### 3. 观测更新层
每次注视后，节点的内部表征发生更新，更新强度与节点到注视位置的距离有关。

### 4. 路径整合层
由节点层表征计算路径层表征，包括路径 value 和路径 uncertainty。

### 5. 最终决策层
探索结束后，根据路径层表征生成最终路径选择。

---

## 五、需要明确的关键问题

1. 模型中的 uncertainty 应如何定义；  
2. 当注视一个位置时，如何更新各节点的 value 和 sigma；  
3. 每个节点的 value 和 sigma 应如何初始化；  
4. 如何根据当前的 value 和 sigma 决定下一个注视位置；  
5. 最终如何根据路径层表征做出选择；  
6. 时间单位和探索预算如何表示；  
7. 是否需要显式加入树结构偏好或层级偏好。

---

## 六、推荐的讨论顺序

1. 定义 uncertainty；  
2. 定义 fixation 后的更新机制；  
3. 定义初始化方式；  
4. 定义 exploration policy 及其拟合；  
5. 定义路径整合与最终选择及其拟合；  
6. 定义时间表示、停止规则及其拟合；  
7. 最后再考虑是否需要结构偏好扩展。

---

## 七、当前阶段的结论

当前阶段的目标不是给出最终模型，而是固定模型边界。在这一前提下，可将当前模型概括为：

> 一个用于描述猴子在树状多步决策任务中，如何基于内部 value 与 uncertainty 主动分配注视、累积证据、降低不确定性并最终完成路径选择的生成性框架。

---

# 八、问题结论

## 问题 1：模型中的 uncertainty 应如何定义

在当前任务中，**uncertainty 的基础定义为节点级 uncertainty**。对每个节点 \(i\)，模型维护内部价值表征分布：

\[
V_i \sim \mathcal{N}(\mu_i, \sigma_i^2)
\]

其中：

- \(\mu_i\)：当前对节点奖励值的内部估计；
- \(\sigma_i^2\)：当前对该节点价值表征的不确定性。

这里的 uncertainty 不是外部奖励未知，而是当前 trial 中对该节点价值编码的不确定性。

在此基础上，**路径级 uncertainty** 定义为路径上三个节点 uncertainty 的独立相加。对于路径 \(p=(i,j,k)\)：

\[
Q_p = V_i + V_j + V_k
\]

\[
\sigma_p^2 = \sigma_i^2 + \sigma_j^2 + \sigma_k^2
\]

因此：

- 节点级 uncertainty 是基础状态变量；
- 路径级 uncertainty 是由节点级 uncertainty 派生得到的高层变量，用于路径比较与最终选择。

---

## 问题 2：当注视一个位置时，如何更新各节点的 value 和 sigma

一次注视不只更新被直接注视的节点，而是 **以当前注视位置为中心，对整张图上的所有节点产生一次距离衰减式观测，并据此同时更新所有节点的内部表征**。

### 1. 当前注视产生的全局观测

设时刻 \(t\) 的注视位置为 \(f_t\)。在当前实现中，\(f_t\) 抽象为当前注视节点的中心位置。对于任一节点 \(j\)，观测噪声方差定义为：

\[
\sigma_{\mathrm{obs},j}^{2}(f_t) = \sigma_{\min,\mathrm{explore}}^{2}\exp\!\left(\alpha_{\mathrm{explore}}\, d(f_t,j)^{2}\right)
\]

其中：

- \(d(f_t,j)\)：当前注视位置 \(f_t\) 与节点 \(j\) 中心之间的欧式距离；
- \(\sigma_{\min,\mathrm{explore}}\)：探索阶段的最小观测噪声标准差，待拟合；
- \(\alpha_{\mathrm{explore}}\)：探索阶段噪声随距离增长的速率参数，待拟合。

因此：

- 距离越近，观测噪声越小；
- 距离越远，观测噪声越大；
- 被直接注视节点更新最强，邻近节点较弱，远处节点最弱。

### 2. 贝叶斯更新

设节点 \(j\) 在时刻 \(t\) 更新前的内部表征为：

\[
V_j^{(t)} \sim \mathcal{N}(\mu_j^{(t)},\sigma_j^{2(t)})
\]

则更新后：

\[
V_j^{(t+1)} \sim \mathcal{N}(\mu_j^{(t+1)},\sigma_j^{2(t+1)})
\]

其中：

\[
\sigma_j^{2(t+1)}=
\left(
\frac{1}{\sigma_j^{2(t)}}+\frac{1}{\sigma_{\text{obs},j}^2(f_t)}
\right)^{-1}
\]

\[
\mu_j^{(t+1)}=
\sigma_j^{2(t+1)}
\left(
\frac{\mu_j^{(t)}}{\sigma_j^{2(t)}}+\frac{r_j}{\sigma_{\text{obs},j}^2(f_t)}
\right)
\]

其中 \(r_j\) 为节点 \(j\) 的真实奖励值。当前版本中，更新公式直接使用真实值 \(r_j\)，不显式采样单次观测值。

因此，每次注视后：

- 每个节点的 value 都可能更新；
- 每个节点的 uncertainty 都可能下降；
- 更新幅度由其与当前注视位置的距离决定。

### 3. 含义

这一机制表示：

- 注视是以 fixation 为中心的场景级采样；
- 信息更新不是逐点串行，而是同时作用于全图节点；
- 上层或中心附近的注视可能同时为多个节点提供信息。

---

## 问题 3：每个节点的 value 和 sigma 应如何初始化

每个节点在自由探索开始时的初始 value 和 sigma，采用与注视更新相同的贝叶斯框架定义。自由探索开始前，猴子注视中央白点；该位置视为一次特殊的注视位置，并由此对所有节点进行一次距离衰减式观测。

### 1. 初始先验

对于每个节点 \(i\)，设其先验为：

\[
V_i \sim \mathcal{N}(\mu_{\text{prior}}, \sigma_{\text{prior}}^2)
\]

其中：

- \(\mu_{\text{prior}}\) 固定为 `3.5`；
- \(\sigma_{\text{prior}}\)：先验标准差，待拟合。

### 2. 中央视点下的初始观测

设中央白点位置为 \(f_0\)。中央白点仅在 trial 开始时用于初始化，不计入后续探索阶段的更新点。初始化阶段使用的参数由 `update_mode` 决定：`single` 时与探索共用一套参数，`init_sigma` 时共享 `alpha_obs` 但使用 `sigma_obs_init`，`separate` 时使用独立的 `sigma_obs_init` 与 `alpha_obs_init`。

对于每个节点 \(i\)，其初始观测噪声由独立的初始化参数给出：

\[
\sigma_{\mathrm{obs},i}^{2}(f_0) = \sigma_{\min,\mathrm{init}}^{2}\exp\!\left(\alpha_{\mathrm{init}}\, d(f_0,i)^{2}\right)
\]

其中：

- \(\sigma_{\min,\mathrm{init}}\)：初始化阶段的最小观测噪声标准差；
- \(\alpha_{\mathrm{init}}\)：初始化阶段噪声随距离增长的速率。

### 3. 初始化后的后验

\[
V_i^{(0)} \sim \mathcal{N}(\mu_i^{(0)}, \sigma_i^{2(0)})
\]

其中：

\[
\sigma_i^{2(0)}=
\left(
\frac{1}{\sigma_{\text{prior}}^2}
+
\frac{1}{\sigma_{\text{obs},i}^2(f_0)}
\right)^{-1}
\]

\[
\mu_i^{(0)}=
\sigma_i^{2(0)}
\left(
\frac{\mu_{\text{prior}}}{\sigma_{\text{prior}}^2}
+
\frac{r_i}{\sigma_{\text{obs},i}^2(f_0)}
\right)
\]

因此，初始化由：

- 一个全局共享先验；
- 一次以中央白点为中心的距离衰减式观测；

共同决定。

### 4. 含义

这一设定表示：

- 自由探索开始前，猴子已通过中央注视阶段形成粗略全局表征；
- 各节点初始状态因真实值和空间位置不同而不同；
- 初始化与后续探索阶段使用相同形式的更新规则，但参数分离。

---

## 问题 4：如何根据当前的 value 和 sigma 决定下一个注视位置

自由探索阶段的每一次注视选择被视为一个基于当前内部状态的采样决策过程。在时刻 \(t\)，模型根据各节点当前的 value、uncertainty、距离成本以及位置偏好，决定下一次更可能注视哪个节点。

### 1. 节点打分函数

对于候选节点 \(i\)，定义其打分为：

\[S_i^{(t)} = \beta_v^{explore} z_t(\mu_i^{(t)}) +
\beta_u^{explore} z_t(\sigma_i^{(t)})-
\beta_d z_t(d(i_t, i))+
\beta_{left} \,\mathrm{Left}_i
+
\beta_{switch}\,\mathrm{SwitchSide}_{t,i}
+
\beta_{class1} \mathbf{1}[c_i = 1]
+
\beta_{class2} \mathbf{1}[c_i = 2]
+
\beta_{class3} \mathbf{1}[c_i = 3]
\]

其中：

- \(\mu_i^{(t)}\)：节点 \(i\) 当前的 value；
- \(\sigma_i^{(t)}\)：节点 \(i\) 当前的 uncertainty；
- \(d(i_t, i)\)：从当前注视位置 \(i_t\) 到节点 \(i\) 中心的欧式距离；
- \(z_t(\cdot)\)：在当前 14 个候选节点构成的决策集合内做 z-score；若该向量标准差接近 0，则该项记为全 0；
- \(\beta_v^{explore}\)、\(\beta_u^{explore}\)、\(\beta_d\)：value、uncertainty 和距离成本对应的权重；
- \(\mathrm{Left}_i\)：左右偏好指示变量，左侧节点取 1，右侧节点取 0；
- \(\mathrm{SwitchSide}_{t,i}\)：当前位置不是中央白点且候选节点与当前位置左右侧不同时取 1，否则取 0；
- \(c_i\)：节点 \(i\) 所属的四类空间位置类别；
- 第 4 类位置偏好作为隐式基线，因此只显式拟合 `class1/2/3` 三个偏好参数。

该式表示：

- 相对 value 越高，节点越有吸引力；
- 相对 uncertainty 越高，节点越值得确认；
- 相对距离越远，跳转成本越高；
- 模型允许存在稳定的左右偏好、左右侧切换偏好和空间位置偏好。

### 2. 从打分到注视概率

当前版本中，对全部 14 个任务节点计算下一次注视概率，并允许重复访问节点。将上式直接代入 softmax 后，有：

\[
P(i_{t+1}=i) =\frac{\exp\!\Big(\beta_v^{explore} z_t(\mu_i^{(t)})+
\beta_u^{explore} z_t(\sigma_i^{(t)})-\beta_d z_t(d(i_t, i))+\beta_{left}\,\mathrm{Left}_i+\beta_{switch}\,\mathrm{SwitchSide}_{t,i}+\beta_{class1} \mathbf{1}[c_i = 1]+\beta_{class2} \mathbf{1}[c_i = 2]+\beta_{class3} \mathbf{1}[c_i = 3]\Big)}{
\sum_j\exp\!\Big(
\beta_v^{explore} z_t(\mu_j^{(t)})+
\beta_u^{explore} z_t(\sigma_j^{(t)})-
\beta_d z_t(d(i_t, j))
+
\beta_{left} \,\mathrm{Left}_j
+
\beta_{switch}\,\mathrm{SwitchSide}_{t,j}
+
\beta_{class1} \mathbf{1}[c_j = 1]
+
\beta_{class2} \mathbf{1}[c_j = 2]
+
\beta_{class3} \mathbf{1}[c_j = 3]
\Big)
}
\]

其中求和在全部 14 个任务节点上进行；该式与 \(P(i_{t+1}=i)=\mathrm{softmax}(S_i^{(t)})\) 完全等价。

因此，下一次注视位置由 value、uncertainty、距离成本、左右侧切换偏好与位置偏好共同决定，而不是简单选取分数最高节点。

### 3. 当前范围

当前版本包含：

- 节点当前 value；
- 节点当前 uncertainty；
- 欧式距离成本；
- 左右偏好；
- 左右侧切换偏好；
- 四类空间位置偏好。

`beta_t1` 已删除，不再单独拟合 exploration temperature。

---

## Exploration 部分的拟合数据、参数、loss 定义和拟合说明

### 1. 拟合数据

对于每个 trial，exploration 模块使用：

- 中央视点初始化后的节点初始表征；
- 自由探索阶段真实发生的注视序列  
  \[
  f_1, f_2, \dots, f_T
  \]

其中 \(f_t\) 表示第 \(t\) 次有效注视对应的节点位置。

### 2. 拟合参数

当前 exploration 模块拟合的参数包括：

- \(\sigma_{\text{prior}}\)
- \(\sigma_{\min,\mathrm{init}}\)
- \(\alpha_{\mathrm{init}}\)
- \(\sigma_{\min,\mathrm{explore}}\)
- \(\alpha_{\mathrm{explore}}\)
- \(\beta_v^{explore}\)
- \(\beta_u^{explore}\)
- \(\beta_d\)
- \(\beta_{left}\)
- \(\beta_{switch}\)
- \(\beta_{class1}\)
- \(\beta_{class2}\)
- \(\beta_{class3}\)

其中：

- \(\mu_{\text{prior}}\) 固定为 `3.5`；
- \(l\) 固定为 `1.0`；
- `beta_t1` 已删除。
- `beta_v`、`beta_u`、`beta_d` 作用在当前候选集合内 z-score 后的相对 value、uncertainty 和距离上。

### 3. loss 定义

当前采用逐步条件预测。在每个时间步，使用真实历史注视序列更新内部状态，并预测下一次真实注视位置的概率：

\[
P(f_t \mid f_1,\dots,f_{t-1})
\]

因此，单个 trial 的 exploration 对数似然为：

\[
\log \mathcal{L}_{\text{explore}}=
\sum_{t=1}^{T}
\log P(f_t \mid f_1,\dots,f_{t-1})
\]

所有 trial 的 exploration loss 为对应对数似然之和。

其中：

- \(t=0\) 时刻只做初始化，不预测 fixation；
- 从初始化后开始预测第一个真实探索 fixation \(f_1\)。

### 4. 拟合说明

当前版本中，exploration 模块先独立拟合。拟合完成后，对每个 trial、每个时间点保存：

- 所有节点的 \(\mu_i^{(t)}\)
- 所有节点的 \(\sigma_i^{(t)}\)
- 所有路径的 \(\mu_p^{(t)}\)
- 所有路径的 \(\sigma_p^{(t)}\)

这些中间结果作为后续 choice 模块和 stopping 模块拟合的输入。因此，当前版本不对 exploration、choice 和 stopping 进行联合参数估计，而采用分阶段拟合。

---

## 问题 5：最终如何根据路径层表征做出选择

最终选择基于路径层表征进行。由于猴子的选择对象是一条完整合法路径，因此先由节点层表征构造路径层表征，再生成最终路径选择概率。

### 1. 路径层表征

对于合法路径 \(p=(i,j,k)\)：

\[
Q_p = V_i + V_j + V_k
\]

因此：

\[
\mu_p = \mu_i + \mu_j + \mu_k
\]

\[
\sigma_p^2 = \sigma_i^2 + \sigma_j^2 + \sigma_k^2
\]

\[
\sigma_p = \sqrt{\sigma_p^2}
\]

其中：

- \(\mu_p\)：路径总价值估计；
- \(\sigma_p\)：路径总不确定性标准差。

### 2. 路径选择打分

\[
S_p = \beta_v^{choice} z(\mu_p) + \beta_u^{choice} z(\sigma_p)
\]

其中：

- \(\beta_v^{choice}\)：路径 value 权重；
- \(\beta_u^{choice}\)：路径 uncertainty 权重；当其取负时表示回避高 uncertainty 路径。
- \(z(\cdot)\)：在 8 条合法路径构成的选择集合内做 z-score；若标准差接近 0，则该项记为全 0。

这表示：

- 相对估计价值越高的路径越容易被选；
- 当 \(\beta_u^{choice}<0\) 时，相对不确定性越高的路径越不容易被选。

### 3. 选择概率

\[
P(\text{choose } p)=
\frac{
\exp(S_p)
}{
\sum_q \exp(S_q)
}
\]

当前实现不再单独拟合 choice softmax temperature；最终选择是一个概率性决策，受路径间相对 value 与相对 uncertainty 共同影响。

---

## Choice 部分的拟合数据、参数、loss 定义和拟合说明

### 1. 拟合数据

对于每个 trial，choice 模块使用：

- 真实最终选择路径 \(c\)
- exploration 模块拟合完成后，在该 trial 最后一个探索时间点得到的路径层表征：
  \[
  \mu_p^{(T)}, \sigma_p^{(T)}
  \]

对于没有有效探索节点、仅盯中心点的 trial，直接使用初始化后的节点表征构造路径层表征。

### 2. 拟合参数

当前 choice 模块拟合的参数包括：

- \(\beta_v^{choice}\)
- \(\beta_u^{choice}\)

这些参数均以 **subject** 为单位独立拟合。

### 3. loss 定义

对于单个 trial，真实选择路径 \(c\) 的对数似然为：

\[
\log \mathcal{L}_{\text{choice}}=
\log P(c \mid f_1,\dots,f_T)
\]

其中 \(P(c \mid f_1,\dots,f_T)\) 由最终时刻的路径打分经 softmax 给出。所有 trial 的 choice loss 为对应对数似然之和。

### 4. 拟合说明

当前版本中，choice 模块不与 exploration 模块联合拟合。其输入完全来自 exploration 模块拟合后保存的末时刻路径层表征。因此，choice 模块只负责回答：在给定最终 belief state 的情况下，真实选择路径的概率如何由路径 value 与路径 uncertainty 共同决定。

---

## 问题 6：时间单位和探索预算如何表示

自由探索阶段的名义时长为 1.2 s，但真实行为中每个 trial 的探索次数并不固定。因此，当前模型不将探索预算表示为固定的探索次数，而将其表示为：**在固定最大时间窗口下，由内部状态动态决定的探索序列长度**。

### 1. 时间单位

模型采用 **有效注视事件（fixation event）** 作为离散时间单位。每个时间步对应一次有效注视，并在该时间步完成以下过程：

1. 以当前注视位置为中心，对所有节点进行一次距离衰减式观测；
2. 更新所有节点的 value 和 sigma；
3. 基于更新后的路径层表征，计算当前时刻是否停止探索的概率；
4. 若不停，则进入下一次注视选择。

因此，当前模型中的时间步不直接对应连续物理时间，而对应一次有效的信息采样事件。

### 2. 探索预算

在当前设定中：

- 1.2 s 视为自由探索阶段的最大时间窗口；
- 模型不预先固定每个 trial 的探索次数；
- 实际探索长度由 stopping rule 动态决定。

因此，不同 trial 可以对应不同长度的探索序列。在部分 trial 中，模型可在较早时刻停止进一步探索；在另一些 trial 中，则可能持续探索至接近时间窗口结束。

### 3. 当前路径层表征

在每个时间步 \(t\) 后，先根据当前节点层表征计算所有合法路径的路径层表征。

对于任一路径 \(p=(i,j,k)\)，有：

\[
\mu_p^{(t)} = \mu_i^{(t)} + \mu_j^{(t)} + \mu_k^{(t)}
\]

\[
\sigma_p^{2(t)} = \sigma_i^{2(t)} + \sigma_j^{2(t)} + \sigma_k^{2(t)}
\]

\[
\sigma_p^{(t)} = \sqrt{\sigma_p^{2(t)}}
\]

定义当前内部 belief 下的**领先路径**为：

\[
p_{\text{lead}}^{(t)} = \arg\max_p \mu_p^{(t)}
\]

定义当前内部 belief 下的**第二领先路径**为：

\[
p_{\text{runner-up}}^{(t)} = \arg\max_{p \neq p_{\text{lead}}^{(t)}} \mu_p^{(t)}
\]

随后，定义当前的决策确定度为：

\[
D_t =
\frac{
\mu_{p_{\text{lead}}}^{(t)} - \mu_{p_{\text{runner-up}}}^{(t)}
}{
\sqrt{
\sigma_{p_{\text{lead}}}^{2(t)} + \sigma_{p_{\text{runner-up}}}^{2(t)}
}
}
\]

其中：

- 分子表示当前领先路径与第二领先路径之间的估计价值差；
- 分母表示这两条竞争路径合并后的不确定性尺度。

该量用于刻画：在当前内部状态下，模型对于“哪条路径当前最值得选择”已经有多大把握。

### 4. 概率性停止规则

当前版本中，探索停止不采用确定性硬阈值，而采用概率性 stopping rule。在每个时间步 \(t\)，定义停止探索的概率为：

\[
P(y_t=1) = \mathrm{sigmoid}\!\left(\beta_s \left(D_t - \theta_{\text{stop}}\right)\right)
\]

其中：

- \(y_t=1\)：表示在完成时刻 \(t\) 的 belief 更新后，探索在该时刻终止；
- \(y_t=0\)：表示在完成时刻 \(t\) 的 belief 更新后，探索继续进行；
- \(\theta_{\text{stop}}\)：停止阈值参数；
- \(\beta_s\)：停止函数的陡峭程度参数。

### 5. 当前设定的含义

这一设定表示：

- 探索停止是一个逐时刻评估的概率性决策；
- 模型会在每次注视更新后判断：当前内部表征是否已经足以支持停止进一步探索；
- 不同 trial 中探索长度的差异，来源于达到足够决策确定度的速度不同。

### 6. 当前版本的范围

在当前版本中：

- 时间采用离散的 fixation event 表示；
- 探索预算采用“最大时间窗口 + 概率性停止”的方式表示；
- 停止概率由当前路径层表征中领先路径与第二领先路径的可分性决定。

当前版本暂不显式建模：

- 每次 fixation 的持续时间差异；
- 停止后回到中心点的具体动力学；
- 1.2 s 时间窗口与离散 fixation 次数之间的精确映射关系。

---

## 探索停止部分的拟合数据、参数、loss 定义和拟合说明

### 1. 拟合数据

对于每个 trial，stopping 模块使用：

- 真实探索序列长度 \(T\)；
- exploration 模块拟合完成后，在每个时间点保存的路径层表征：
  \[
  \mu_p^{(t)}, \sigma_p^{(t)}
  \]
- 由此计算得到的每个时间点的决策确定度 \(D_t\)。

在当前定义下，一个长度为 \(T\) 的探索序列将对应 \(T+1\) 个 stopping 标签：

\[
y_0, y_1, \dots, y_T
\]

其中：

- \(y_t=0\)：表示在完成时刻 \(t\) 的更新后，探索继续；
- \(y_t=1\)：表示在完成时刻 \(t\) 的更新后，探索停止。

### 2. 拟合参数

当前 stopping 模块拟合的参数包括：

- \(\theta_{\text{stop}}\)
- \(\beta_s\)

### 3. loss 定义

在每个时间点 \(t\)，定义停止概率：

\[
\pi_t = P(y_t=1) = \mathrm{sigmoid}\!\left(\beta_s \left(D_t - \theta_{\text{stop}}\right)\right)
\]

则单个 trial 的 stopping 对数似然为：

\[
\log \mathcal{L}_{\text{stop}}=
\sum_{t=0}^{T}
\left[
y_t \log \pi_t + (1-y_t)\log(1-\pi_t)
\right]
\]

### 4. 拟合说明

当前版本中，stopping 模块不单独生成内部状态，而完全依赖 exploration 模块已经拟合得到并保存的路径层表征序列。

---

## 九、参数总表

| 参数 | 所属模块 | 含义 | 拟合层级 |
|---|---|---|---|
| \(\mu_{\text{prior}}\) | 初始化 / exploration | 节点先验均值，固定为 3.5 | fixed |
| \(\sigma_{\text{prior}}\) | 初始化 / exploration | 节点先验标准差 | subject-level |
| \(\sigma_{\min,\mathrm{init}}\) | 初始化 / exploration | 初始化阶段最小观测噪声标准差 | subject-level |
| \(\alpha_{\mathrm{init}}\) | 初始化 / exploration | 初始化阶段噪声随距离增长的速率 | subject-level |
| \(\sigma_{\min,\mathrm{explore}}\) | exploration | 探索阶段最小观测噪声标准差 | subject-level |
| \(\alpha_{\mathrm{explore}}\) | exploration | 探索阶段噪声随距离增长的速率 | subject-level |
| \(\beta_v^{explore}\) | exploration | value 对注视选择的权重 | subject-level |
| \(\beta_u^{explore}\) | exploration | uncertainty 对注视选择的权重 | subject-level |
| \(\beta_d\) | exploration | 距离成本权重 | subject-level |
| \(\beta_{left}\) | exploration | 左侧位置偏好 | subject-level |
| \(\beta_{switch}\) | exploration | 左右侧切换偏好 | subject-level |
| \(\beta_{class1}\) | exploration | 第 1 类空间位置偏好 | subject-level |
| \(\beta_{class2}\) | exploration | 第 2 类空间位置偏好 | subject-level |
| \(\beta_{class3}\) | exploration | 第 3 类空间位置偏好 | subject-level |
| \(\theta_{\text{stop}}\) | stopping | 停止阈值 | subject-level |
| \(\beta_s\) | stopping | 停止 sigmoid 的陡峭程度 | subject-level |
| \(\beta_v^{choice}\) | choice | 路径 value 权重 | subject-level |
| \(\beta_u^{choice}\) | choice | 路径 uncertainty 权重 | subject-level |

注：\(\beta_v^{explore}\)、\(\beta_u^{explore}\)、\(\beta_d\)、\(\beta_v^{choice}\)、\(\beta_u^{choice}\) 当前均作用在 z-score 后的相对量上；`beta_t1` 与 `beta_t2` 均不再作为当前实现的待拟合参数。

---

## 十、模块时序接口总结

当前版本采用分阶段拟合，各模块的接口关系如下：

1. **初始化模块**  
   输入：中央白点位置、节点真实值、节点坐标、先验参数  
   输出：初始化后的节点 \(\mu_i^{(0)}, \sigma_i^{(0)}\)

2. **Exploration 模块**  
   输入：初始化后的节点表征、真实 exploration fixation 序列  
   输出：每个时间点的节点表征 \(\mu_i^{(t)}, \sigma_i^{(t)}\)，以及路径表征 \(\mu_p^{(t)}, \sigma_p^{(t)}\)

3. **Stopping 模块**  
   输入：exploration 输出的路径表征序列  
   输出：每个时间点的停止概率 \(P(y_t=1)\)

4. **Choice 模块**  
   输入：exploration 末时刻的路径表征  
   输出：最终路径选择概率 \(P(\text{choose }p)\)

因此，当前版本的依赖关系为：

- **exploration 是上游模块**
- **stopping 和 choice 都依赖 exploration 的输出**
- **stopping 与 choice 之间不直接耦合**

---


---

## 九、归一化与前向计算的当前实现约定

无论归一化方式为何，当前实现都遵循同一顺序：

1. 先基于当前 belief 计算每个候选动作的**原始连续 regressor**；
2. 再根据 `raw`、`global_scaling` 或 `stepwise_zscore` 进入不同归一化函数；
3. 然后把未归一化的离散 bias 项加入线性打分；
4. 最后通过 softmax 生成 exploration 或 choice 概率。

对于 `global_scaling`：

- exploration 会先收集全部 trial、全部有效预测步、全部 14 个候选节点的原始连续 regressor；
- choice 会先收集全部 trial 的 8 条合法路径的原始连续 regressor；
- 再分别在整批样本的列上计算统一均值和标准差；
- 最后将归一化后的值还原回各自的决策集合中做 softmax。
