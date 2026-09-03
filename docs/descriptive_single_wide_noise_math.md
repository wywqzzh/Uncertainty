# Single-update 宽噪声五偏置描述模型

## 1. 模型范围

本文描述当前 descriptive exploration 主流程使用的数学部分。固定数据流程为：

- 中心初始化和探索更新共用同一个观测噪声函数；
- 探索开始前先用中心点 \(O\) 初始化；
- 第一眼也进入预测似然；
- 节点均值、节点不确定性和距离均使用原始尺度；
- 贝叶斯更新中的观测值直接取真实奖励；
- \(\sigma_{\mathrm{prior}}=5\)，不进入优化。

仍然保留的模型开关包括：

- `enabled_biases`：distance、side、switch、class、tree 的任意子集；
- `forgetting`：是否在真实 fixation 更新后遗忘未注视节点；
- `exploration_policy`：direct 或 lookahead_focal；
- `lookahead_objective`：expected_reward 或 sigma_confidence；
- `fixed_beta_u`、`fixed_gamma_obs`、`\(\sigma_{\max}^{\mathrm{cap}}\)` 和 bound preset。

这里的“五个偏置”指五个特征家族，并不表示只有五个系数。class 家族包含
三个自由系数，因此五个家族一共包含七个偏置系数。

## 2. 记号

任务包含节点集合

\[
\mathcal F=\{1,\ldots,14\}.
\]

对一个 trial：

- \(r_j\) 是节点 \(j\) 的真实奖励；
- \(f_t\in\mathcal F\) 是第 \(t\) 次真实注视，\(t=1,\ldots,T\)；
- \(c_0=O\)，且 \(c_{t-1}=f_{t-1}\)（\(t>1\)），表示预测第 \(t\) 眼时的当前位置；
- \(\mu_j^{(t)}\) 和 \(\sigma_j^{(t)}\) 分别是处理完第 \(t\) 次真实注视后，
  节点 \(j\) 的后验均值和后验标准差；
- \(d(a,j)\) 是位置 \(a\in\{O,1,\ldots,14\}\) 与节点 \(j\) 的欧氏距离；
- \(D=\max_{a,b\in\{O,1,\ldots,14\}}d(a,b)\) 是当前任务几何中的最大距离。

上标 \((0)\) 专指中心观测初始化完成、第一眼预测开始之前的 belief。

## 3. 共享观测噪声

### 3.1 端点参数化

优化器使用

\[
\eta=\log\sigma_{\min},\qquad q\in[0,1],
\]

并将最远距离处的观测标准差定义为

\[
\log\sigma_{\max}
=\eta+q\bigl(\log 200-\eta\bigr),
\]

即

\[
\sigma_{\max}=\sigma_{\min}^{\,1-q}200^q.
\]

因此始终有

\[
\sigma_{\min}\leq\sigma_{\max}\leq200.
\]

当 \(q=0\) 时，\(\sigma_{\max}=\sigma_{\min}\)，观测噪声不随距离变化；
当 \(q=1\) 时，\(\sigma_{\max}=200\)。

### 3.2 距离函数

由于固定 \(\gamma_{\mathrm{obs}}=1\)，注视位置 \(a\) 对节点 \(j\) 的观测标准差为

\[
\sigma_{\mathrm{obs},j}(a)
=\sigma_{\min}
+(\sigma_{\max}-\sigma_{\min})\frac{d(a,j)}{D}.
\tag{1}
\]

对应观测方差为

\[
v_j(a)=\sigma_{\mathrm{obs},j}^2(a).
\tag{2}
\]

式 (1) 同时用于中心点 \(O\) 的初始化和所有真实注视更新，
不存在两套独立的噪声端点。

## 4. Belief 初始化与更新

### 4.1 统一先验

每个 trial 开始时，各节点相互独立且具有相同先验：

\[
r_j\sim\mathcal N(3.5,5^2).
\tag{3}
\]

记高斯分布的精度和自然参数为

\[
\tau_j=\frac{1}{\sigma_j^2},
\qquad
h_j=\tau_j\mu_j.
\tag{4}
\]

因此先验自然参数为

\[
\tau_j^{\mathrm{prior}}=\frac{1}{25},
\qquad
h_j^{\mathrm{prior}}=\frac{3.5}{25}.
\tag{5}
\]

### 4.2 中心观测初始化

expected 模式令观测向量直接等于真实奖励向量，即对所有节点 \(j\)，

\[
o_j(O)=r_j.
\]

中心点 \(O\) 的一次初始化更新为

\[
\tau_j^{(0)}
=\frac{1}{25}+\frac{1}{v_j(O)},
\qquad
h_j^{(0)}
=\frac{3.5}{25}+\frac{r_j}{v_j(O)},
\tag{6}
\]

\[
\mu_j^{(0)}=\frac{h_j^{(0)}}{\tau_j^{(0)}},
\qquad
\sigma_j^{(0)}=\frac{1}{\sqrt{\tau_j^{(0)}}}.
\tag{7}
\]

中心点只用于初始化，不属于 14 个候选注视节点。

### 4.3 真实注视后的更新

在 belief \((\mu^{(t-1)},\sigma^{(t-1)})\) 下先预测第 \(t\) 眼，随后用真实
注视位置 \(f_t\) 更新所有节点。expected 模式仍使用 \(o_j(f_t)=r_j\)：

\[
\tau_j^{(t)}
=\tau_j^{(t-1)}+\frac{1}{v_j(f_t)},
\qquad
h_j^{(t)}
=h_j^{(t-1)}+\frac{r_j}{v_j(f_t)},
\tag{8}
\]

\[
\mu_j^{(t)}=\frac{h_j^{(t)}}{\tau_j^{(t)}},
\qquad
\sigma_j^{(t)}=\frac{1}{\sqrt{\tau_j^{(t)}}}.
\tag{9}
\]

一次注视会对全部 14 个节点产生边缘观测；距离只通过式 (1) 改变各节点的
观测精度。若开启遗忘，遗忘步骤在这次真实更新之后执行。

## 5. 五个偏置家族

以下特征均针对预测时刻 \(t\) 的候选节点 \(j\)。对候选集合做中心化只减去
所有节点共有的常数，不改变 softmax 概率；这样写与当前实现一致。

### 5.1 左右侧偏置（side）

令 \(L_j=1\) 表示左侧节点，\(L_j=0\) 表示右侧节点，则

\[
x_j^{\mathrm{side}}=L_j-\frac12.
\tag{10}
\]

\(\beta_{\mathrm{side}}>0\) 表示偏好左侧，
\(\beta_{\mathrm{side}}<0\) 表示偏好右侧。

### 5.2 左右切换偏置（switch）

第一眼的当前位置是中心点 \(O\)，没有左右侧，因此

\[
x_{j,1}^{\mathrm{switch}}=0.
\]

从第二眼开始，

\[
x_{j,t}^{\mathrm{switch}}
=\mathbb I(L_j\neq L_{c_{t-1}})-\frac12,
\qquad t>1.
\tag{11}
\]

\(\beta_{\mathrm{switch}}>0\) 表示偏好切换左右侧，负值表示偏好停留在同侧。

### 5.3 空间类别偏置（class）

四类节点固定为

\[
\begin{aligned}
\mathcal C_1&=\{1,2\},\\
\mathcal C_2&=\{3,4,5,6\},\\
\mathcal C_3&=\{7,10,11,14\},\\
\mathcal C_4&=\{8,9,12,13\}.
\end{aligned}
\tag{12}
\]

\(\mathcal C_4\) 是参考类别，其系数固定为 0。定义

\[
x_j^{\mathrm{class},k}
=\mathbb I(j\in\mathcal C_k)-\frac{|\mathcal C_k|}{14},
\qquad k=1,2,3.
\tag{13}
\]

class 家族的总贡献为

\[
B_j^{\mathrm{class}}
=\sum_{k=1}^{3}\beta_{\mathrm{class},k}
x_j^{\mathrm{class},k}.
\tag{14}
\]

### 5.4 有向树结构偏置（tree）

令 \(g(c,j)\) 为树上从当前节点 \(c\) 到候选节点 \(j\) 的最短边数，并定义
有符号树距离

\[
a(c,j)=
\begin{cases}
+g(c,j), & j\text{ 是 }c\text{ 的严格后代},\\
0, & j=c,\\
-g(c,j), & \text{其他情况}.
\end{cases}
\tag{15}
\]

中心点不产生树结构偏置，即 \(a(O,j)=0\)。中心化后的特征为

\[
x_{j,t}^{\mathrm{tree}}
=a(c_{t-1},j)-\frac1{14}\sum_{m=1}^{14}a(c_{t-1},m).
\tag{16}
\]

\(\beta_{\mathrm{tree}}>0\) 偏好沿树向后代移动；负值偏好非后代方向。

### 5.5 欧氏距离成本（distance）

定义当前位置到候选节点的中心化距离

\[
x_{j,t}^{\mathrm{distance}}
=d(c_{t-1},j)-\frac1{14}\sum_{m=1}^{14}d(c_{t-1},m).
\tag{17}
\]

该项以成本形式进入得分，且 \(\beta_d\geq0\)，因此更远的候选节点不会因
距离项而获得更高得分。

## 6. 注视得分与概率

由于使用 raw，节点均值 \(\mu_j^{(t-1)}\) 和标准差
\(\sigma_j^{(t-1)}\) 不做 z-score。候选节点 \(j\) 的得分为

\[
\begin{aligned}
S_{j,t}={}&
\beta_v\mu_j^{(t-1)}
+\beta_u\sigma_j^{(t-1)}
-\beta_d x_{j,t}^{\mathrm{distance}}\\
&+\beta_{\mathrm{side}}x_j^{\mathrm{side}}
+\beta_{\mathrm{switch}}x_{j,t}^{\mathrm{switch}}
+\sum_{k=1}^{3}\beta_{\mathrm{class},k}x_j^{\mathrm{class},k}
+\beta_{\mathrm{tree}}x_{j,t}^{\mathrm{tree}}.
\end{aligned}
\tag{18}
\]

其中 \(\beta_u>0\) 表示趋向不确定节点，\(\beta_u<0\) 表示回避不确定节点；
\(\beta_v\geq0\) 表示更高的当前价值估计不会降低注视倾向。

下一眼的预测概率为

\[
P(f_t=j\mid\mathcal H_{t-1},r)
=\frac{\exp(S_{j,t})}
{\sum_{m=1}^{14}\exp(S_{m,t})}.
\tag{19}
\]

14 个节点始终都是候选节点，包括当前位置本身，因此模型允许重复注视。

## 7. 时序与拟合目标

每个 trial 的计算顺序为：

1. 从式 (3) 的统一先验开始，用中心观测按式 (6)–(7) 得到
   \((\mu^{(0)},\sigma^{(0)})\)；
2. 令 \(c_0=O\)，用式 (18)–(19) 预测真实第一眼 \(f_1\)；
3. 用真实 \(f_t\) 按式 (8)–(9) 更新 belief；
4. 令下一时刻当前位置为 \(c_t=f_t\)，继续预测 \(f_{t+1}\)。

这是一种 teacher-forcing 回放：预测使用真实历史注视，但第 \(t\) 眼的更新只在
第 \(t\) 眼的预测完成之后发生。

对全部 trial 的探索负对数似然为

\[
\mathcal L(\theta)
=-\sum_{n=1}^{N}\sum_{t=1}^{T_n}
\log P_\theta\!\left(f_{n,t}\mid\mathcal H_{n,t-1},r_n\right).
\tag{20}
\]

因为设置为 predict first，内层求和从 \(t=1\) 开始；中心初始化本身不作为
一个待预测的注视。

## 8. 当前 wide-noise 参数范围

全五偏置模型共有 11 个自由参数。当前优化器参数化和范围为：

| 参数 | 含义 | 优化范围 | 当前初始值 |
|---|---|---:|---:|
| \(\eta=\log\sigma_{\min}\) | 最近端观测噪声的对数 | \([\log 10^{-4},\log 10]\) | \(\log 0.2\) |
| \(q\) | 最远端噪声的对数插值比例 | \([0,1]\) | \(0.3656367\) |
| \(\beta_v\) | 节点均值权重 | \([0,20]\) | \(1.0\) |
| \(\beta_u\) | 节点不确定性权重 | \([-200,200]\) | \(0.5\) |
| \(\beta_d\) | 欧氏距离成本 | \([0,3]\) | \(0.5\) |
| \(\beta_{\mathrm{side}}\) | 左右侧偏置 | \([-3,3]\) | \(0.3\) |
| \(\beta_{\mathrm{switch}}\) | 左右切换偏置 | \([-10,10]\) | \(-0.8\) |
| \(\beta_{\mathrm{class},1}\) | 空间类别 1 偏置 | \([-10,10]\) | \(2.1\) |
| \(\beta_{\mathrm{class},2}\) | 空间类别 2 偏置 | \([-10,10]\) | \(1.4\) |
| \(\beta_{\mathrm{class},3}\) | 空间类别 3 偏置 | \([-10,10]\) | \(1.0\) |
| \(\beta_{\mathrm{tree}}\) | 有向树距离偏置 | \([-3,3]\) | \(0.3\) |

由 \((\eta,q)\) 派生出的可解释端点满足

\[
10^{-4}\leq\sigma_{\min}\leq10,
\qquad
\sigma_{\min}\leq\sigma_{\max}\leq200.
\tag{21}
\]

固定而不进入优化器的参数为

\[
\mu_{\mathrm{prior}}=3.5,
\qquad
\sigma_{\mathrm{prior}}=5,
\qquad
\gamma_{\mathrm{obs}}=1,
\qquad
\sigma_{\max}^{\mathrm{cap}}=200.
\tag{22}
\]

## 9. 可选遗忘机制

遗忘机制由 `forgetting=True` 启用，并新增保留率参数

\[
\rho\equiv\mathrm{retention}\in[0,1].
\]

中心观测初始化完成后不执行遗忘。每次真实注视仍先按式 (8)–(9) 对全部
14 个节点完成贝叶斯更新，然后只对当前未注视的 13 个节点执行遗忘。

为区分两个连续步骤，在启用遗忘时，将式 (8)–(9) 刚完成后的自然参数记为
\(\tau_j^{(t,+)}\) 和 \(h_j^{(t,+)}\)。对于当前真实注视节点 \(j=f_t\)，
更新结果保持不变：

\[
\tau_{f_t}^{(t)}=\tau_{f_t}^{(t,+)},
\qquad
h_{f_t}^{(t)}=h_{f_t}^{(t,+)}.
\tag{F1}
\]

对于所有未注视节点 \(j\neq f_t\)，其自然参数向 trial 先验收缩：

\[
\tau_j^{(t)}
=\tau_j^{\mathrm{prior}}
+\rho\left(
\tau_j^{(t,+)}-\tau_j^{\mathrm{prior}}
\right),
\tag{F2}
\]

\[
h_j^{(t)}
=h_j^{\mathrm{prior}}
+\rho\left(
h_j^{(t,+)}-h_j^{\mathrm{prior}}
\right).
\tag{F3}
\]

遗忘后的 belief 仍由自然参数还原：

\[
\mu_j^{(t)}=\frac{h_j^{(t)}}{\tau_j^{(t)}},
\qquad
\sigma_j^{(t)}=\frac{1}{\sqrt{\tau_j^{(t)}}}.
\tag{F4}
\]

两个端点具有精确含义：

- \(\rho=1\)：完整保留所有历史证据，数值上严格等价于关闭遗忘；
- \(\rho=0\)：每次真实注视后，未注视节点完全重置为
  \(\mu_{\mathrm{prior}}=3.5,\sigma_{\mathrm{prior}}=5\)。

因此 \(\rho\) 越大表示遗忘越少，而不是遗忘越多。这里插值的是高斯自然参数
\((\tau,h)\)，不是直接在线性空间内插值 \((\mu,\sigma)\)。

启用遗忘后的真实 teacher-forcing 时序为：

1. 使用当前真实 belief 预测数据中的下一眼；
2. 使用该真实 fixation 对全部 14 个节点执行式 (8)–(9)；
3. 保留当前注视节点，对其余 13 个节点执行式 (F2)–(F4)；
4. 将该结果作为下一次预测唯一使用的真实 belief。

遗忘模型相对第 8 节的基准模型只新增一个自由参数 \(\rho\)，其优化范围为
\([0,1]\)，当前默认初始值为 \(0.9\)。

## 10. 可选 Focal One-step Lookahead policy

Lookahead 由 `exploration_policy=lookahead_focal` 启用。它只替换式 (18)
中的 direct value/uncertainty 决策项，不改变真实 observation、贝叶斯更新、
遗忘顺序或 teacher-forcing 目标。

### 10.1 候选 fixation 的临时观测

在预测时刻 \(t\)，对每个候选节点 \(f\in\mathcal F\) 分别复制一份当前
belief。临时规划只假设候选节点 \(f\) 获得一次直接观测，不假设同时看见
周边节点。该直接观测的噪声方差为

\[
\nu_f^2=v_f(f)
=\sigma_{\mathrm{obs},f}^2(f).
\tag{L1}
\]

当前 hidden reward belief 和未来观测模型为

\[
r_f\mid b_t\sim
\mathcal N\!\left(\mu_f,\sigma_f^2\right),
\qquad
O_f\mid r_f,f\sim
\mathcal N\!\left(r_f,\nu_f^2\right).
\tag{L2}
\]

边缘化 \(r_f\) 后，

\[
O_f\mid b_t,f\sim
\mathcal N\!\left(
\mu_f,\sigma_f^2+\nu_f^2
\right).
\tag{L3}
\]

候选节点的临时 posterior variance 为

\[
\sigma_{f,\mathrm{temp}}^2
=
\left(
\frac{1}{\sigma_f^2}
+\frac{1}{\nu_f^2}
\right)^{-1}.
\tag{L4}
\]

临时 posterior mean 可写为

\[
\mu_{f,\mathrm{temp}}
=
\mu_f+
\frac{\sigma_f^2}{\sigma_f^2+\nu_f^2}
\left(O_f-\mu_f\right).
\tag{L5}
\]

因此在真正看到未来 observation 之前，

\[
\mu_{f,\mathrm{temp}}
\sim
\mathcal N\!\left(
\mu_f,\,
\sigma_f^2-\sigma_{f,\mathrm{temp}}^2
\right).
\tag{L6}
\]

这一步已经解析地积分掉未来 observation，不需要 Monte Carlo 样本数或额外
planning seed。

### 10.2 临时遗忘

如果同时启用了遗忘机制，临时规划会预见：假设注视 \(f\) 后，其他
13 个节点将按式 (F2)–(F4) 向先验收缩。候选节点 \(f\) 不执行临时遗忘。
记临时遗忘后、临时观测前的节点均值为

\[
\bar\tau_{j\mid f}
=\tau_j^{\mathrm{prior}}
+\rho\left(\tau_j-\tau_j^{\mathrm{prior}}\right),
\qquad
\bar h_{j\mid f}
=h_j^{\mathrm{prior}}
+\rho\left(h_j-h_j^{\mathrm{prior}}\right),
\qquad j\neq f,
\]

\[
\bar\mu_{j\mid f}
=
\begin{cases}
\mu_f, & j=f,\\
\bar h_{j\mid f}/\bar\tau_{j\mid f}, & j\neq f.
\end{cases}
\tag{L7}
\]

如果未启用遗忘，则所有节点均满足
\(\bar\mu_{j\mid f}=\mu_j\)。

### 10.3 Sigma-confidence Lookahead value

当前只保留一种 Lookahead：`sigma_confidence + path-margin confidence`。它不积分
未来 observation 的具体取值，而是假设下一眼看候选节点 \(f\) 后，只让该点
的不确定性按贝叶斯方差下降，均值保持不变：

\[
\sigma_{f,\mathrm{temp}}^2
=
\left(
\frac{1}{\sigma_f^2}
+
\frac{1}{\nu_f^2}
\right)^{-1},
\qquad
\mu_{f,\mathrm{temp}}=\mu_f.
\tag{L8}
\]

若启用遗忘，临时 belief 中其他 13 个节点先按式 (F2)–(F4) 遗忘，候选节点
\(f\) 不遗忘；若未启用遗忘，其他节点保持当前 belief。

当前实现不再估计“哪条路径的真实 reward 最大”的概率，而是先把每条路径压缩成
一个 value-risk path score。令路径层 belief 为

\[
 \mu_p=\sum_{j\in p}\mu_j,
\qquad
\sigma_p=\sqrt{\sum_{j\in p}\sigma_j^2}.
\tag{LC1}
\]

路径 \(p\) 的 path score 定义为

\[
Z_p(b)=
\beta_{v,\mathrm{path}}\mu_p-\beta_{u,\mathrm{path}}\sigma_p.
\tag{LC2}
\]

将 8 条路径的 score 做 softmax，并取最大概率作为当前路径选择确信度：

\[
U_{\mathrm{conf}}(b)
=
\max_p
\frac{\exp Z_p(b)}
{\sum_{q=1}^{8}\exp Z_q(b)}.
\tag{LC3}
\]

候选节点 \(f\) 的 Lookahead value 定义为临时 belief 下的路径确信度：

\[
Q(f)=U_{\mathrm{conf}}(b_{t,f}^{\mathrm{temp}}).
\tag{LC4}
\]

对应的 advantage 是“看 \(f\) 后路径选择确信度增加多少”：

\[
A_t(f)=Q(f)-U_{\mathrm{conf}}(b_t).
\tag{LC5}
\]

这里的确信度是确定性函数，不包含 Sobol/QMC 采样，也不包含多维正态积分。
Python replay 与 Numba loss 使用同一个 path-margin 定义。代码不再暴露其他
lookahead objective、confidence method、求积阶数或样本数选项。

### 10.4 Lookahead 得分与真实更新

在本文固定的 raw 模式下，lookahead advantage 不做 z-score。候选节点
\(f\) 的得分为

\[
\begin{aligned}
S_{f,t}^{\mathrm{lookahead}}={}&
\beta_q A_t(f)
-\beta_d x_{f,t}^{\mathrm{distance}}
+\beta_{\mathrm{side}}x_f^{\mathrm{side}}\\
&+\beta_{\mathrm{switch}}x_{f,t}^{\mathrm{switch}}
+\sum_{k=1}^{3}
\beta_{\mathrm{class},k}x_f^{\mathrm{class},k}
+\beta_{\mathrm{tree}}x_{f,t}^{\mathrm{tree}}.
\end{aligned}
\tag{L17}
\]

最终仍将式 (L17) 代入式 (19) 的 14 节点 softmax。Lookahead policy
使用 \(\beta_q\)，不使用 direct policy 的 \(\beta_v\) 和 \(\beta_u\)。
sigma-confidence 输入是无量纲概率增益，\(\beta_q\) 优化范围为 \([0,50]\)，
默认初始值为 \(10\)。

所有候选节点的临时 belief 只用于计算 \(Q(f)\)，随后立即丢弃：

1. 用 14 个 \(Q(f)\) 计算 fixation probability；
2. 用数据中的真实 fixation 累计式 (20) 的 NLL；
3. 丢弃全部临时 belief；
4. 仅使用数据中的真实 fixation，对唯一的真实 belief 执行式 (8)–(9)；
5. 若启用遗忘，再对真实更新后的其他 13 个节点执行式 (F2)–(F4)。

因此 lookahead 不会把假设观测写入保存的
\(\mu^{(t)},\sigma^{(t)}\) 轨迹，也不会改变下一时刻的真实 belief。

相对于第 8 节的 11 参数 direct 基准：

- 仅启用遗忘：保留 direct 参数并增加 \(\rho\)，共 12 个自由参数；
- 仅启用 lookahead：用 \(\beta_q\) 替换
  \((\beta_v,\beta_u)\)，共 10 个自由参数；
- 同时启用 lookahead 和遗忘：再增加 \(\rho\)，共 11 个自由参数。
