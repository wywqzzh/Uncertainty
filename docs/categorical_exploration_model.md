# Categorical-Belief Exploration 模型

> 当前版本：`categorical-exploration-v3-uniform`，更新于 2026-09-06。
> 核心代码位于 `src/uncertainty/categorical/`，拟合配置位于
> `scripts/descriptive/categorical_exploration.yaml`。
>
> 当前方法：六类别 belief + 距离相关均匀混合观测 + 精确枚举平均 posterior
> + 归一化熵 + direct softmax。本文包括拟合与诊断流程，不包含 stopping、choice、
> lookahead 或遗忘，也不改变独立的 Gaussian 模型。

## 1. 模型目标

任务中每个节点的真实 value 都是离散变量：

\[
V_j\in\mathcal V=\{1,2,3,4,5,6\},
\qquad j=1,\ldots,14.
\]

因此每个节点不再使用无界高斯 belief，而使用一个六维 categorical belief。
模型需要描述：

1. 盯住位置 \(f\) 后，对14个节点分别产生什么内部 observation；
2. 如何根据这些 observation 更新14个节点的 belief；
3. 如何从 belief 计算下一盯点的概率；
4. 如何计算真实 fixation sequence 的 exploration likelihood。

## 2. 记号与维度

一个 trial 中：

- \(V=(V_1,\ldots,V_{14})\)：真实节点 value，维度为 \(14\)；
- \(f_t\in\{1,\ldots,14\}\)：第 \(t\) 次真实 fixation；
- \(c_{t-1}\in\{0,1,\ldots,14\}\)：预测第 \(t\) 眼时的当前位置，
  \(c_0=0\) 表示中心点，之后 \(c_{t-1}=f_{t-1}\)；
- \(d(c,j)\)：位置 \(c\) 到节点 \(j\) 的欧氏距离；
- \(B_t\in[0,1]^{14\times6}\)：预测下一眼前的 categorical belief；
- \(b_{j,t}(v)\)：\(B_t\) 第 \(j\) 行第 \(v\) 列的概率；
- \(O_{t,j}\in\mathcal V\)：当前 fixation 对节点 \(j\) 产生的内部类别判断。

每个节点的 belief 满足：

\[
b_{j,t}(v)=P(V_j=v\mid\mathcal H_t),
\]

\[
b_{j,t}(v)\ge 0,
\qquad
\sum_{v=1}^{6}b_{j,t}(v)=1.
\]

这里 \(\mathcal H_t\) 表示内部 observation 历史；上述条件概率是单个历史分支上的
belief 含义。实际拟合没有观测到该历史，而使用第6节的平均 posterior 递推近似，
不能将其解释为完整历史边缘化后的精确后验。

模型采用节点间条件独立近似：

\[
P(V\mid\mathcal H_t)
\approx
\prod_{j=1}^{14}b_{j,t}(V_j).
\]

因此不需要保存包含 \(6^{14}\) 个状态的联合概率表。

## 3. 初始 Belief

令 \(\pi_0\in[0,1]^6\) 为任务给定的 value 先验：

\[
b_{j,\mathrm{prior}}(v)=\pi_0(v),
\qquad j=1,\ldots,14.
\]

如果任务中1–6等概率出现，则固定：

\[
\pi_0(v)=\frac{1}{6}.
\]

此时初始期望 value 为：

\[
\mu_{j,\mathrm{prior}}
=
\sum_{v=1}^{6}v\pi_0(v)
=3.5.
\]

初始 uncertainty 使用归一化熵：

\[
u_{j,\mathrm{prior}}
=
-\frac{\sum_{v=1}^{6}\pi_0(v)\log\pi_0(v)}{\log6}
=1.
\]

初始不确定性已经由 \(\pi_0\) 唯一决定，不再额外设置
\(\sigma_{\mathrm{prior}}\)。

## 4. 距离相关 Categorical Observation

### 4.1 Observation 的定义

盯住位置 \(f\) 后，被试对每个节点 \(j\) 产生一个类别判断：

\[
O_j\in\{1,2,3,4,5,6\}.
\]

给定真实 value 和 fixation，各节点 observation 条件独立：

\[
P(O\mid V,f)
=
\prod_{j=1}^{14}
P(O_j\mid V_j,d(f,j)).
\]

一次 fixation 因而产生14个 categorical observations。距离增大时，整个观测矩阵
逐渐趋向均匀分布，而不是让正确识别率下降到0。

### 4.2 距离相关视觉信息权重

定义归一化距离：

\[
x(f,j)=\frac{d(f,j)}{d_{\max}},
\qquad 0\le x(f,j)\le1.
\]

其中最大距离来自整个任务几何，而非当前 fixation 所在行的最大值：

\[
d_{\max}=\max_{r,s\in\{0,\ldots,14\}}d(r,s).
\]

代码使用 `geometry.distances.max()`；距离矩阵为 \(15\times15\)，包含中心及
同点距离0。当前 `scale=1` 时最大距离约为5.6844。

令 \(a(d)\) 表示距离为 \(d\) 时保留近距离识别结构的权重：

\[
a(d)
=
a_{\mathrm{far}}
+
(1-a_{\mathrm{far}})
\left(1-\frac{d}{d_{\max}}\right)^\gamma.
\]

约束为：

\[
0\le a_{\mathrm{far}}\le1,
\qquad
\gamma>0.
\]

其中：

- \(a(0)=1\)：直接注视时使用近距离观测矩阵；
- \(a_{\mathrm{far}}=a(d_{\max})\)：最远节点保留的视觉信息权重，不是正确识别率；
- \(\gamma\)：信息权重随距离变化的形状参数。

\(a_{\mathrm{far}}=0\) 时最远处完全均匀；大于0时保留部分视觉信息；等于1时
观测不随距离变化。拟合参数为 `q_near`、`a_far`、`gamma`，不再使用 `q_far`。

### 4.3 基础视觉混淆矩阵

任务中的 value 由六种图形表示：

\[
1=\mathrm{star},\quad
2=\mathrm{triangle},\quad
3=\mathrm{circle},\quad
4=\mathrm{semicircle},\quad
5=\mathrm{diamond},\quad
6=\mathrm{pentagon}.
\]

识别错误由图形的视觉相似性决定，不使用 value 数值距离 \(|o-v|\)。令固定矩阵
\(C\in[0,1]^{6\times6}\) 表示已经发生识别错误时的错误方向：

\[
C_{o,v}
=
P(O=o\mid V=v,\ O\neq v).
\]

其中行索引 \(o\) 是感知到的类别，列索引 \(v\) 是真实类别，并且：

\[
C_{v,v}=0,
\qquad
C_{o,v}\ge0,
\qquad
\sum_{o\neq v}C_{o,v}=1.
\]

当前暂时使用受控生成图形的多尺度视觉特征相似性构造以下固定矩阵：

\[
C=
\begin{pmatrix}
0     & .227 & .164 & .248 & .200 & .175\\
.190  & 0    & .161 & .167 & .154 & .145\\
.165  & .194 & 0    & .181 & .195 & .270\\
.235  & .188 & .170 & 0    & .195 & .154\\
.218  & .201 & .211 & .225 & 0    & .255\\
.193  & .191 & .294 & .179 & .257 & 0
\end{pmatrix}.
\]

文中只显示三位小数；实际计算必须使用归一化后的完整精度矩阵。图形和矩阵的生成方法见
[shape similarity analysis](../figures/shape_similarity/shape_similarity_analysis.png)，
生成代码见 [generate_shape_similarity.py](../scripts/analysis/generate_shape_similarity.py)。

完整精度数值以 YAML 中的 `model.confusion_matrix` 为准。它是固定的视觉特征候选
矩阵，不是通过猴子识别实验测得的混淆概率，本轮不参与优化。

### 4.4 距离相关观测矩阵

先构造近距离识别矩阵：

\[
K^{\mathrm{near}}_{o,v}
=
\begin{cases}
q_{\mathrm{near}}, & o=v,\\[4pt]
\left(1-q_{\mathrm{near}}\right)C_{o,v}, & o\neq v.
\end{cases}
\]

为了保证近距离真实类别至少与任意错误类别一样可能，设置：

\[
\frac{C_{\max}}{1+C_{\max}}\le q_{\mathrm{near}}\le1,
\qquad C_{\max}=\max_{o,v}C_{o,v}.
\]

当前固定视觉矩阵给出的下界为 `0.2269980568787163`，写入 YAML 并由代码核对。
完整的距离相关观测矩阵为：

\[
K_{o,v}(d)=a(d)K^{\mathrm{near}}_{o,v}+[1-a(d)]\frac16.
\]

两个矩阵每列和均为1，因此它们的凸组合非负且每列和为1：

\[
\sum_{o=1}^{6}K_{o,v}(d)
=a(d)\left[q_{\mathrm{near}}+(1-q_{\mathrm{near}})\sum_{o\ne v}C_{o,v}\right]
+[1-a(d)]\sum_{o=1}^{6}\frac16=1.
\]

实际正确识别率为：

\[
q(d)=\frac16+a(d)\left(q_{\mathrm{near}}-\frac16\right).
\]

因此正确识别率不低于六分之一，真实类别始终至少与任意错误类别一样可能。
`a_far=0` 时最远处所有元素均为六分之一：任意 observation 都不含真实类别信息，
标准 Bayes update 和精确枚举更新均保持原 belief 不变，而不是“必然识别错误”。

`a_far>0` 时最远处不必严格等于六分之一，因而允许无遮挡条件下仍能识别远处图形。
各数据集独立拟合同一套参数；`mask_num` 不直接进入观测公式。

这个 observation model 是离散 categorical 分布，不包含连续高斯 observation。

## 5. 给定真实 Observation 的贝叶斯更新

假设当前盯住位置 \(f\)，节点 \(j\) 的内部 observation 为 \(O_j=o_j\)。
更新前 belief 为 \(b_j(v)\)，则未归一化后验为：

\[
\widetilde b'_j(v)
=
b_j(v)K_{o_j,v}(d(f,j)).
\]

归一化后：

\[
b'_j(v)
=
\frac{
b_j(v)K_{o_j,v}(d(f,j))
}{
\sum_{r=1}^{6}
b_j(r)K_{o_j,r}(d(f,j))
}.
\]

实际计算直接完成上述六类归一化，并检查分母有限且严格大于0。由于每次更新后都会
重新归一化，这与对应的 log-space 计算在数学上等价。

该计算分别应用于14个节点，因此：

\[
B_t\in\mathbb R^{14\times6}
\longrightarrow
B_{t+1}\in\mathbb R^{14\times6}.
\]

距离只改变每个节点使用的 confusion matrix，不改变贝叶斯公式。

## 6. 未记录内部 Observation 时的精确枚举更新

实验数据记录了真实 value \(V_j=v_j^*\)，但没有记录被试的内部判断
\(O_j\)。因此第5节的精确更新不能直接用于 teacher-forcing replay。

不能简单地把 observation 边缘化掉，因为：

\[
\sum_{o=1}^{6}P(O=o\mid V=v,d)=1.
\]

如果既不知道 observation 的结果，也不保留它对后续行为的影响，边缘化后不会产生
belief 更新。

本设计不随机采样内部 observation，而是直接枚举全部六种可能结果。真实 value
为 \(v_j^*\) 时，节点 \(j\) 产生每种 observation 的概率为：

\[
w_j(o)
=
K_{o,v_j^*}(d(f,j)).
\]

对于每个可能结果 \(o\)，先按照第5节执行一次标准 Bayes update：

\[
b'_{j,o}(v)
=
\frac{
b_j(v)K_{o,v}(d(f,j))
}{
\sum_{r=1}^{6}
b_j(r)K_{o,r}(d(f,j))
}.
\]

然后按照六种 observation 的真实发生概率，对六个 posterior 加权：

\[
\overline b'_j(v)
=
\sum_{o=1}^{6}
w_j(o)b'_{j,o}(v).
\]

展开后为：

\[
\overline b'_j(v)
=
\sum_{o=1}^{6}
K_{o,v_j^*}(d(f,j))
\frac{
b_j(v)K_{o,v}(d(f,j))
}{
\sum_{r=1}^{6}
b_j(r)K_{o,r}(d(f,j))
}.
\]

该更新仍然是合法的 categorical belief，因为：

\[
\sum_{v=1}^{6}\overline b'_j(v)
=
\sum_{o=1}^{6}w_j(o)
\sum_{v=1}^{6}b'_{j,o}(v)
=1.
\]

拟合回放将 \(\overline b'_j\) 作为节点 \(j\) 更新后的唯一 belief。这个计算只包含
六种 observation 和六个候选 value，不需要 Monte Carlo 样本，也不需要
observation seed。

这里“精确枚举”表示单次更新对六种 observation 的期望计算没有采样误差。将平均
posterior 作为下一时刻唯一 belief，仍然是对完整潜在 observation history 的确定性
状态压缩。若要计算严格的行为 likelihood，需要保留所有 observation 分支及其诱导的
belief history；这不属于当前设计。

注意两个不同方向的索引：生成 observation 权重时取真实 value 对应的 **列**
`K[:, true_value]`；计算某个 observation 的 posterior 时取对应的 **行**
`K[observation, :]`。权重为0的分支直接跳过；其余分支的分母必须严格为正。

## 7. 从 Belief 提取 Value 与 Uncertainty

节点 \(j\) 的期望 value 为：

\[
\mu_j
=
\sum_{v=1}^{6}v\,b_j(v).
\]

Uncertainty 使用归一化熵，衡量对类别判断的不确定程度，不要求判断正确：

\[
u_j
=
-\frac{1}{\log6}\sum_{v=1}^{6}b_j(v)\log b_j(v).
\]

其范围固定为：

\[
0\le u_j\le1.
\]

约定零概率项贡献为零。均匀 belief 的熵为1，集中于单个类别的熵为0，即使该类别
是错误的。熵不区分“1与2之间不确定”和“1与6之间不确定”。

决策、拟合 NLL、回放与模拟共用此定义。这里计算的是精确枚举得到的平均 belief
的熵，不是各个 posterior 熵的平均，也不保证每次更新都单调下降。

由于熵是凹函数，两者一般满足：

\[
u\left(\sum_o w_j(o)b'_{j,o}\right)
\ge \sum_o w_j(o)u\left(b'_{j,o}\right).
\]

模型使用左侧。真实类别在观测矩阵中概率最大，也不能保证每个 trial、每个节点的熵
逐步下降；跨 trial 平均曲线下降更不能证明这种逐节点单调性。

改变 uncertainty 或观测矩阵后必须重新拟合；不同版本结果不能混用当前回放代码。
当前结果版本为 `categorical-exploration-v3-uniform`。续跑与回放检查版本、配置和
trial ID；正则主流程的数据和图保存在 `exploration/categorical_uniform_gamma100_reg001/`。

## 8. Direct Exploration Policy

预测下一眼时，模型从当前 categorical belief 计算每个候选节点的期望 value 和
uncertainty。候选节点 \(j\) 的 logit 为：

\[
L_t(j)
=
\beta_v\mu_{j,t}
+
\beta_u u_{j,t}
+
\beta_I A_t(j)
-
\beta_d d(c_{t-1},j)
+
\mathrm{Bias}_t(j).
\]

其中：

- \(\beta_v\)：节点期望 value 权重；
- \(\beta_u\)：节点 uncertainty 权重；
- \(\beta_I\)：可选的节点与最优路径互信息权重；
- \(\beta_d\)：几何移动距离成本；
- \(\mathrm{Bias}_t(j)\)：可选的 side、switch、class 和 tree bias 之和，
  与 belief 矩阵 \(B_t\) 区分。

`enabled_biases` 统一控制 `distance/side/switch/class/tree`，未启用的项从 logit
和优化向量中删除。具体编码为：

| 特征 | 编码 | 系数解释 |
|---|---|---|
| distance | 原始欧氏距离 | 正系数惩罚远距离 |
| side | 左侧 +0.5，右侧 -0.5 | 左侧相对右侧的 logit 差 |
| switch | 换侧 +0.5，同侧 -0.5；第一眼全0 | 换侧相对同侧的 logit 差 |
| class | 三个中心化 dummy，class4 为隐式基准 | 各类别相对 class4 的 logit 差 |
| tree | 后代为正树距离，同点为0，其余为负；第一眼全0 | 沿树转移的有符号距离权重 |

class 的第 \(k\) 个特征为：

\[
x_k(j)=\mathbf 1[j\in\mathcal C_k]-\frac{|\mathcal C_k|}{14},
\qquad k=1,2,3.
\]

四类节点依次为 `{1,2}`、`{3,4,5,6}`、`{7,10,11,14}`、`{8,9,12,13}`。
tree 的 sibling、cousin、ancestor 和跨树转移均为负，跨树路径经过中心。
distance 和 tree 直接读取几何矩阵对应行，不中心化；不对 value、熵或特征做 z-score。
side/switch/class 的中心化是固定编码，不是按每一步方差归一化。

下一眼的 categorical probability 为：

\[
P(f_t=j\mid B_t,c_{t-1})
=
\frac{\exp L_t(j)}{
\sum_{k=1}^{14}\exp L_t(k)
}.
\]

## 9. Exploration 时序

每个 trial 的 teacher-forcing replay 固定为：

1. 将14个节点初始化为共同 categorical prior \(\pi_0\)；
2. 在中心位置 \(c_0=0\) 对14个节点执行一次六类别精确枚举更新；
3. 使用更新后的 \(B_1\) 预测第一眼 \(f_1\)；
4. 累计真实第一眼的 negative log likelihood；
5. 使用真实 fixation \(f_1\) 对14个节点执行六类别精确枚举更新；
6. 令当前位置变为 \(c_1=f_1\)，继续预测下一眼。

实验数据中的真实 fixation 只作为 policy likelihood 的 target 和下一次 observation
位置，不直接改变节点 value belief。

因此模型不是先按预测选一个点再继续拟合：无论预测是否正确，下一步都使用数据中
实际盯过的位置更新。中心观察和每次 fixation 均更新全部14个节点。

## 10. Exploration Loss

设数据集包含 \(N\) 个 trial，第 \(n\) 个 trial 有 \(T_n\) 次 fixation。
exploration negative log likelihood 为：

\[
\mathcal L_{\mathrm{explore}}
=
-\sum_{n=1}^{N}
\sum_{t=1}^{T_n}
\log
P\left(
f_{n,t}^{\mathrm{data}}
\mid
B_{n,t},c_{n,t-1}
\right).
\]

belief replay 使用数据中的真实 fixation sequence，因此模型始终执行 teacher forcing。

## 11. Dirichlet 不作为节点 Belief

本模型不使用 Dirichlet 作为单个节点的动态 belief。原因是每个 trial 中的节点只有一个
固定真实 value，而不是从某个未知 categorical probability 中反复产生新的 value。

Dirichlet 更适合以下层级模型：

\[
\pi\sim\operatorname{Dirichlet}(\alpha),
\qquad
V\sim\operatorname{Categorical}(\pi),
\]

其中 \(\pi\) 表示跨 trial 的 value 生成频率。如果任务的 value 分布未知，可以在
跨 trial 层级使用 Dirichlet 学习 \(\pi\)；但在单个 trial 内，节点 belief 仍然是
六维 categorical probability vector。

## 12. 当前设计的自由参数

只考虑 direct exploration 时，核心连续参数为：

\[
q_{\mathrm{near}},
\quad
a_{\mathrm{far}},
\quad
\gamma,
\quad
\beta_v,
\quad
\beta_u,
\quad
\text{enabled bias coefficients}.
\]

该模型不包含：

- 高斯 belief 的 \(\sigma_{\mathrm{prior}}\)；
- 高斯 observation 的 \(\sigma_{\min}\) 和 \(\sigma_{\max}\)；
- Dirichlet concentration；
- stopping、choice、lookahead 或 forgetting 参数。

## 13. 当前拟合配置

当前 YAML 启用全部五类 bias，共12个自由参数，没有固定 `beta_uncertainty` 或
`gamma`：

| 参数 | 当前范围 | 含义 |
|---|---|---|
| `q_near` | [0.2269980568787163, 1] | 直接注视时正确识别率 |
| `a_far` | [0, 1] | 最远处残留视觉信息权重 |
| `gamma` | [0.05, 100] | 距离衰减形状 |
| `beta_value` | [-100, 100] | 期望 value 权重 |
| `beta_uncertainty` | [-100, 100] | 归一化熵权重 |
| `beta_distance` | [0, 20] | 欧氏距离成本 |
| `beta_side`, `beta_switch`, `beta_tree` | 各 [-10, 10] | 对应 bias 权重 |
| `beta_class1/2/3` | 各 [-10, 10] | 三个 class 权重 |

每个参数在 YAML 中只能设置 `bounds` 或 `fixed` 之一；固定参数不进入优化向量。
没有手动 `initial`，也没有内部多 restart。每个 fit seed 执行一次 DE，再从 DE
最优点执行 L-BFGS-B；仅当局部结果不差于 DE 时采用它。

当前配置为 Latin-hypercube 初始种群，`population_size=15` 是 SciPy DE 的种群
倍数，12个自由参数对应180个个体。DE 和 L-BFGS-B 各最多1000次迭代，允许正常
提前收敛。主流程设置 `gamma_lambda=0.01`，优化第10节 NLL 加第17节 gamma
惩罚；准确率用于诊断，不进入损失。

YAML 的 `seed=1234` 是起始值，200次拟合使用1234至1433，数据集之间保持同一组
seed。外层按 seed 多进程并行，单进程内 Numba、BLAS、OpenMP 均单线程。
`success` 保留历史含义，有限的优化结果不代表已经收敛或达到全局最优。
新结果另存 `de_converged`、`lbfgsb_converged` 及各自的 `de_message`、
`lbfgsb_message`；`selected_stage` 表示返回参数来自哪个阶段，`converged`
表示该阶段是否收敛。全部参数固定时未运行优化器，收敛状态为 `None`。
旧结果缺失这些字段时视为未知，不改写旧文件，也不据此改变优质 seed 筛选。

评分和回放均直接通过稳定的 log-sum-exp 计算 NLL，避免对接近零的概率
截断后取对数。拟合在开始时验证固定输入并准备评分函数，每次候选参数只验证一次。

## 14. 数据、结果与运行入口

拟合入口读取 `data/processed/<dataset>.joblib`，仅筛选 `choice_valid`，保留
原 `trial_uid`。不额外按 `trial_error` 过滤，不在拟合脚本内部按 mask 分组。
零 fixation trial 可保留，但贡献零 exploration NLL。全部 trial 用于拟合，
当前实验不划分训练集和测试集。

可用数据集的预测样本量如下。当前仅保留 `Xixi_mask_8_mask-20` 的200份最终
正则拟合，以及第18节的900份固定 gamma 验证结果。

| 数据集 | 筛选后 trial 数 | exploration 预测数 |
|---|---:|---:|
| `Xixi_mask_8_mask-15` | 1,987 | 11,613 |
| `Xixi_mask_8_mask-18` | 911 | 5,850 |
| `Xixi_mask_8_mask-20` | 4,129 | 25,072 |
| `Yaya20` | 13,171 | 40,943 |
| `Xixi15` | 11,636 | 35,658 |

以一个数据集为例：

```bash
python scripts/descriptive/categorical/fit_multiseed.py \
  --datasets Xixi_mask_8_mask-20 \
  --config scripts/descriptive/categorical_exploration.yaml \
  --n-seeds 200 --max-workers 200

python scripts/descriptive/categorical/plot_diagnostics.py \
  --datasets Xixi_mask_8_mask-20
```

`--dry-run` 只显示任务；`--smoke-test` 每个数据集取最多三个非空 fixation trial，
使用一个 seed 做短拟合且不保存。正常续跑只跳过配置、seed、trial ID及分数元数据
匹配的已有结果，不覆盖不匹配的文件。

每个 fit 原子保存一个 joblib：

```text
exploration/categorical_uniform_gamma100_reg001/data/<dataset>/<dataset>_seed-<seed>.joblib
exploration/categorical_uniform_gamma100_reg001/figs/<dataset>/*.png
```

joblib 包含实际配置、seed、trial ID、参数、NLL、预测数和优化状态；不保存完整
belief 轨迹、额外 summary、CSV、JSON 或日志。绘图时根据已保存参数重新回放。
该目录保留全部200份拟合，诊断图只使用按优化目标筛选出的199份优质结果。

## 15. 诊断图与轨迹索引

所有图使用同一批优质 seed。先按优化目标从小到大排序（无正则时为 NLL，
有正则时为 NLL 加 gamma 惩罚），令相邻差为 \(g_i\)，阈值为：

\[
\tau=\max\left(2,\operatorname{median}(g)
+10\times1.4826\operatorname{median}|g-\operatorname{median}(g)|\right).
\]

保留第一个满足 \(g_i>\tau\) 的跳跃之前的结果；不存在则全部保留。
这是当前操作性筛选规则，并不证明入选结果属于同一严格优化盆地。

| 图文件 | 内容 |
|---|---|
| `parameter_diagnostics.png` | 入选优化目标排名、参数均值与标准差、边界命中率 |
| `prediction_diagnostics.png` | 逐眼与总体 top-1 accuracy、逐眼 NLL、样本数、节点预测矩阵 |
| `belief_diagnostics.png` | value 与熵时间曲线、14节点熵、末次 fixation 后按真实 value 分组的 belief |
| `observation_diagnostics.png` | 正确识别率随距离变化、近/中/远距离的观测矩阵 |

参数边界命中定义为距某侧边界不超过允许范围的1%。曲线先在每个 seed 内按当时
仍有数据的 trial 求均值，再跨 seed 求均值和总体标准差；阴影不是置信区间。
总体 accuracy 按全部有效预测点计算，不是逐 trial accuracy 的等权平均。
不同时间点的 trial 数可能不同，后期曲线必须结合图中样本数阅读。

代码中 belief 轨迹形状为 \((N,T_{\max}+2,14,6)\)，value/熵轨迹为
\((N,T_{\max}+2,14)\)，预测概率为 \((N,T_{\max},14)\)：

| 数组索引 | 图中标签 | 含义 |
|---|---|---|
| 0 | Prior | 均匀先验，尚未观察中心 |
| 1 | Center | 中心观察更新后，用于预测第一眼 |
| t+1 | Ft | 第 t 次真实 fixation 更新后，t 从1开始 |

`fixation_probabilities[:, t-1]` 是第 t 眼更新前的预测。padding 不进入 NLL 或
曲线均值；图中的所有准确率均为样本内 teacher-forcing 结果。

## 16. 代码执行对应关系

| 入口 | 更新方式 | 输出 |
|---|---|---|
| `score_model()` | 中心及真实 fixation 的六分支精确枚举 | NLL、预测数；不分配轨迹 |
| `run_model()` | 与拟合相同的精确枚举及 teacher forcing | 完整 belief、value、熵及预测概率 |
| `simulate_model()` | 采样 fixation；中心和每眼各节点采样一个内部 observation 后 Bayes 更新 | 固定长度模拟行为、真实采样的 observation 和轨迹 |

三者共用同一套观测矩阵、belief 统计与 policy 数学内核。模拟中的单次随机 history
不等于拟合中逐步传播的平均 belief；不能据此要求二者的平均行为完全相同。
热循环由 Numba 加速，设置 `NUMBA_DISABLE_JIT=1` 后可进行普通 Python 调试。

## 17. 可选 Gamma 正则

YAML 在 `fit` 下指定：

```yaml
regularization:
  gamma_lambda: 0.01
```

主配置默认 `gamma_lambda: 0.01`。省略此项或设置 `gamma_lambda: 0.0` 表示无正则。
系数必须有限且非负。
DE 和 L-BFGS-B 使用同一个优化目标：

\[
\mathcal L(\theta)
=\mathrm{NLL}(\theta)+N_{\mathrm{pred}}\lambda\gamma.
\]

其中 \(N_{\mathrm{pred}}\) 为参与 exploration loss 的实际 fixation 总数，
包括第一眼，不包括 padding；不是 trial 数或 seed 数。该目标等价于
平均 NLL 加 \(\lambda\gamma\)。只惩罚 gamma，其余参数不受直接惩罚。
gamma 固定时，此惩罚是常数；自由拟合时，惩罚参与参数搜索。

生成模型的 `score_model()` 仍返回未加惩罚的 NLL。每个拟合文件保存
`fit_result.score.exploration_nll`、`fit_result.regularization_penalty` 和
`fit_result.objective_value`。未开启第19节排序损失时，最后一项为前两项之和。
拟合配置保留实际 lambda。
诊断按优化目标选择优质 seed，但预测 NLL、准确率和 belief 回放保持原定义。
修改 lambda 后需使用独立输出目录，避免与已有配置的结果混合。

## 18. 保留的 Gamma 验证

`scripts/descriptive/categorical_gamma_profile.yaml` 是独立的无正则配置。
为精确匹配已有结果的配置字段，此 YAML 省略 `regularization`，其解析值为0。
`fit_gamma_profile.py` 拒绝非零正则系数，避免主流程的正则影响 profile 定义。

保留 gamma 为 `0.2, 1, 3, 5, 10, 20, 40, 70, 100`、每个100个 seed 的900份结果。
给定 gamma 后，其余参数重新优化；数据与图均位于 `exploration/categorical_gamma_profile/`。
当前 profile 与主流程共享生成模型和拟合实现，区别在于参数配置。

```bash
python scripts/descriptive/categorical/fit_gamma_profile.py --dry-run
python scripts/descriptive/categorical/plot_gamma_profile.py
python scripts/descriptive/categorical/plot_gamma_penalty.py
python scripts/analysis/plot_categorical_gamma_distances.py
```

## 19. 可选最强竞争节点排序损失

排序项只改变训练目标，不改变观测矩阵、belief 更新、policy 或 softmax。
第 \(t\) 个决策点的真实 fixation 为 \(y_t\)，候选节点的决策分数为
\(L_t(j)\)，共14个标量。排除真实节点后，选取当前分数最高的竞争者：

\[
c_t=\arg\max_{j\ne y_t}L_t(j),\qquad
\ell_{\mathrm{rank},t}
=\log\left(1+\exp\bigl(L_t(c_t)-L_t(y_t)\bigr)\right).
\]

竞争者随参数及当前 belief 重新确定，不预先固定。真实节点已经排第一时，
仍与最强错误节点比较；竞争者并列时 loss 相同。对较大正负分数差，使用稳定
softplus 计算，避免指数溢出。选取最大竞争者使目标在竞争者切换的并列处不可微。

YAML 在已有 `fit.regularization` 中增加：

```yaml
regularization:
  gamma_lambda: 0.01
  rank_lambda: 0.0
```

`rank_lambda` 必须有限且非负，省略时为0。它是训练超参数，不进入模型优化向量。
DE 和 L-BFGS-B 使用同一个总目标：

\[
\mathcal L
=\mathrm{NLL}
+\lambda_{\mathrm{rank}}\sum_{t=1}^{N_{\mathrm{pred}}}\ell_{\mathrm{rank},t}
+N_{\mathrm{pred}}\lambda_\gamma\gamma.
\]

排序项已按所有真实预测求和，包括第一眼，不包括 padding，不再额外乘预测数。
`rank_lambda=0` 时跳过排序计算，保持原来的拟合目标。
`score_model(..., include_ranking=True)` 在同一次 Numba 评分循环中返回未加权的
`ranking_loss`；未计算时该字段为 `None`，不误报为零。评分不分配轨迹。

结果分别保存：

- `fit_result.score.exploration_nll`：原始 NLL。
- `fit_result.score.ranking_loss`：未加权排序损失总和，未启用时为 `None`。
- `fit_result.ranking_penalty`：排序损失乘以 `rank_lambda`，未启用时为0。
- `fit_result.regularization_penalty`：原有 gamma 惩罚，含义不变。
- `fit_result.objective_value`：NLL、排序惩罚及 gamma 惩罚之和。

旧结果缺失排序字段时按未启用处理，不重写旧文件。续跑接受旧配置中省略的
`rank_lambda` 与新配置显式0等价；非零权重变化仍拒绝混用，应使用独立输出目录。
诊断按完整目标筛选 seed，报告的 NLL 保持原始似然定义，不把排序项算入似然。
无正则 gamma profile 要求两个 lambda 都为0。

NLL 本身也促进正确排序；当仅一个错误候选占主导时，两种损失可能很接近。
加入排序项不保证 Top-1 提高，也可能影响参数及 uncertainty 轨迹，需要独立实验检验。

## 20. 多排序权重实验入口

拟合与分析分开运行，两个脚本不会自动调用对方：

```bash
python scripts/descriptive/categorical/fit_rank_sweep.py --dry-run
python scripts/descriptive/categorical/fit_rank_sweep.py
python scripts/descriptive/categorical/plot_rank_sweep.py
```

默认数据集为 `Xixi_mask_8_mask-20`，排序权重为 `0.1, 0.3, 0.5, 0.7, 1`。
每组先拟合100个 seed，使用 YAML 起始 seed 的连续序列，即当前1234至1333。
按完整目标的首个显著跳跃筛选；不足20个有效 fit 的组追加1334至1433。
第二批完成后，用该组全部结果重新筛选；最多200个，不足20个时明确报告，不继续第三批。
“有效”表示属于首个优质盆地，不代表已证明收敛或全局最优。

拟合脚本支持 `--rank-lambdas`、`--seed-batch-size`、`--min-effective`、
`--max-workers`、`--dataset`、`--config`、`--data-dir` 和 `--output-dir`。
默认最多200个外层 worker，单个进程保持单线程。每一批中，各权重交错放入同一个
进程池，不按权重依次运行。续跑只补齐缺失任务，不重新拟合已完成且匹配的结果。

新数据写入：

```text
exploration/categorical_rank_sweep/data/rank-0.1/Xixi_mask_8_mask-20/...
exploration/categorical_rank_sweep/data/rank-0.3/Xixi_mask_8_mask-20/...
exploration/categorical_rank_sweep/data/rank-0.5/Xixi_mask_8_mask-20/...
exploration/categorical_rank_sweep/data/rank-0.7/Xixi_mask_8_mask-20/...
exploration/categorical_rank_sweep/data/rank-1/Xixi_mask_8_mask-20/...
```

每次拟合一个原子保存的 joblib。拟合脚本不导入画图库，不生成图或额外分析数据。
`--dry-run` 只读取数据和检查已有结果；第一批尚未完成时，不能预先确定哪些组要追加。

分析脚本先检查全部请求组的自适应批次完整性，再回放优质 seed；不补跑、不修改结果。
默认只读复用 `categorical_uniform_gamma100_reg001/data` 中的零权重基线。
基线也先从前100个 seed 筛选，只有不足20个才使用已有的后100个，不复制旧数据。
可通过 `--baseline-dir` 指定来源，或 `--no-include-baseline` 关闭该对照。
改变批次参数时，分析脚本的 `--seed-batch-size`、`--min-effective` 必须与拟合时一致。

每组四张诊断图写入 `categorical_rank_sweep/figs/rank-<weight>/<dataset>/`。
四张综合图写入 `categorical_rank_sweep/figs/comparison/<dataset>/`：

- `rank_summary.png`：总体、第一眼及后续 Top-1/Top-2，原始平均 NLL、gamma、有效数量和准确率与 NLL 的权衡。
- `rank_trajectories.png`：观测距离函数、归一化熵轨迹及逐 fixation Top-1/Top-2。
- `rank_parameters.png`：各参数在不同排序权重下的均值和跨 seed 标准差。
- `rank_optimization.png`：各组相对自身最优值的目标排序与首个平台截断点。

不同权重的总目标不能跨组比较绝对大小。各组代表是最小完整目标对应的 seed，
而非最高准确率 seed；误差条是优化 seed 间标准差，不是数据抽样置信区间。
不保存 summary、catalog、CSV、JSON、日志或回放轨迹文件。

后三个脚本分别绘制 profile 诊断、已有候选上的惩罚敏感性、固定端点的距离函数
敏感性。图片统一保存到 `exploration/categorical_gamma_profile/figs/`。
`plot_gamma_penalty.py` 只对已有结果重新评分，不执行连续 gamma 的正则拟合。
距离函数示意图使用独立固定端点，不代表最终正则模型的参数。

## 21. 节点与最优路径的互信息

`categorical/path_information.py` 提供两个 Numba 接口，不保留旧的独立路径概率接口：

```python
joint = node_path_joint_probabilities(beliefs, geometry.paths)  # (14, 6, 8)
information = path_mutual_information(beliefs, geometry.paths)  # (14,)
```

输入为14个节点的归一化六类别 belief，类别对应整数 value 1–6。路径沿用
`TaskGeometry.paths` 的分组顺序。节点独立，路径共享节点；并列最优按路径均分。
联合分布定义为：

\[
J_f(v,p)=P(R_f=v,\ P^\star=p\mid b).
\]

对任意节点，沿类别求和都得到相同的八维路径边缘概率；沿路径求和得到节点 belief。
归一化互信息为：

\[
A(f)=\frac{1}{\log8}\sum_{v,p}J_f(v,p)
\log\frac{J_f(v,p)}{b_f(v)\pi_p},\qquad
\pi_p=\sum_vJ_f(v,p).
\]

零概率项贡献为0，仅将浮点误差量级的负互信息修正为0。该指标表示节点 value 中
关于最优路径身份的信息量，不等于带观测噪声的一次实际注视收益。

实现先计算一次底层分支及左右子树消息，再共同传递八条路径的外部获胜权重，
不再针对每条路径分别反向计算。严格胜出使用 CDF，同分时按全局并列数量
分配概率。底层通过叶节点累计概率和父节点卷积计算，替代三个节点的216种
组合枚举。最终直接累积全部联合概率，不做全树枚举，也不通过84次修改
belief、重跑完整 DP 来计算。上面的两个单状态 Numba 接口继续用于独立计算、
simulation 和数值参考；它们不启用 `fastmath` 或 `prange`。

该计算不采样、不构造假设观测、不执行临时后验更新，也不修改输入 belief。
`model.path_information=true` 时，每个决策点从当前 belief 计算一次 \(A(f)\)，并在
logit 中加入 \(\beta_I A(f)\)；`beta_path_information` 的拟合范围为 `[0,100]`。
关闭时不调用互信息内核，该参数也不进入优化向量。互信息只影响 fixation policy，
不改变 observation kernel 或真实 belief 更新。

### 21.1 拟合与回放的 trial 批量执行

评分和 teacher-forcing 回放共用 `generative._replay_trials()`：时间步串行，
每一步处理全部 active trials。拟合准备阶段按 fixation 长度稳定排序，内部 belief
存为 `(N,14,6)`；仍活跃的 trial 始终占据连续前缀，因此无需每一步复制或打包。
原始输入、trial ID、输出轨迹顺序不变，padding 仍为 NaN。

中心观察发生在第一眼预测之前；每一步先用当前 belief 计算所有决策特征，
随后按数据中的 fixation 更新全部14个节点。每个预测点的 NLL 和 ranking loss
写入原始 trial-major 位置，最终按原始顺序逐项累加。
评分只保存当前 belief 和损失，不分配完整轨迹；回放保存 prior、中心更新及每眼更新的轨迹。

开启互信息时，连续的 `(B,14,6)` belief 通过一次原生调用生成 `(B,14)` 特征。
`node_mi.c` 对固定任务执行跨 trial SIMD：AVX-512 使用8条lane，AVX2使用4条lane。
每条lane是独立的belief，数学定义、全局tie处理和 `I/log(8)` 归一化均不改变。
C内核启用快速浮点运算与向量对数，允许严格浮点容差内的舍入差异。
固定节点与路径顺序在 Python 入口校验一次。关闭互信息时跳过该步骤，
无需C编译器或动态库，评分与回放仍使用同一个时间步执行流程。

原生加速要求 Linux x86-64、支持AVX2或AVX-512的CPU以及系统 `libmvec`。
默认使用系统 `cc`（也可通过 `CC` 指定），显式链接 `-lmvec -lm`；
编译或加载失败时报告错误，不静默回退。动态库按源码、编译参数和CPU信息缓存到
`src/uncertainty/categorical/.cache/`，不提交生成文件。
拟合父进程在启动worker前完成构建并显示实际backend；worker只加载动态库。
父进程使用bounds中点参数执行一次评分来预热Numba缓存，该参数不作为优化器初值，
该评分不保存结果，也不改变各seed的DE初始化。
原生函数指针作为参数传给Numba，支持跨进程复用Numba磁盘编译缓存。

外层仍用 `--max-workers` 控制fit seed进程数；进程内Numba、BLAS和OpenMP均为单线程，
不使用 `prange`。新结果记录 `parallel_mode=outer_seed_trial_batch` 和实际
`path_information_backend`，这些执行字段不改变模型配置或旧结果续跑规则。

设置 `NUMBA_DISABLE_JIT=1` 后，批量互信息使用可逐行调试的参考实现，
无需构建原生库。simulation保留原来的trial和随机数消费顺序，本轮不做批量化。

本机验收（AMD EPYC 9754，系统 GCC 13.3，SIMD8，单线程）：
`Xixi_mask_8_mask-20` 的4,129条合法选择trial、25,072个预测，固定同一组参数，
同时计算NLL与ranking loss，预热后15次中位数：无MI为0.0463秒（旧版0.0460秒），
MI系数10时为0.1259秒（旧版0.3499秒），约加速2.78倍。
无MI的NLL、概率及belief轨迹与冻结基线逐元素一致；有MI时NLL误差为0，
ranking loss误差约7.3e-12，35条trial回放概率最大误差约5.0e-16，belief轨迹误差为0。
这些是固定参数评分的性能与数值回归结果，不代表完整多seed优化的耗时或拟合结论。

### 21.2 局部优化的特征缓存与混合梯度

DE仍使用原始完整目标函数。L-BFGS-B使用同一个目标函数的混合梯度：
`q_near`、`a_far`、`gamma`通过bounds内的一阶数值差分求导；value、节点熵、
互信息和各bias的系数使用解析梯度。固定参数不进入梯度向量。
数值差分默认步长为 `1e-8`，靠近上界时向后取差分。

局部优化按 `(q_near, a_far, gamma)` 精确匹配缓存最近一组决策特征。
缓存由原有 `_replay_trials()` 在预测前写入，顺序仍为trial-major；只保存
value、节点熵，以及启用时的MI，不保存完整belief轨迹。任一观测参数改变时重算；
只改变policy系数时直接复用。差分探测调用普通评分器，不改写基准特征缓存。

缓存评分继续调用原有logit、稳定NLL和ranking loss函数。bias导数的特征也由
同一个logit函数生成，避免引入第二套编码。NLL对系数的梯度为所有决策点的
“模型概率加权特征减去真实节点特征”之和。启用ranking loss时，再加上
最强错误节点与真实节点特征差乘以对应的sigmoid权重；错误节点并列时使用
第一个最大节点，给出合法次梯度。gamma正则仍包含在观测参数差分的完整目标中。

这项修改保持同参数下的loss、概率、belief更新和数据顺序不变。解析梯度与原先
对所有参数进行有限差分的梯度存在舍入差异，局部搜索轨迹和最终参数不要求逐位相同。
最终候选仍通过原评分器生成保存的NLL、ranking loss和正则项，参数与结果schema不变。
`evaluations`继续计入目标评估，包括局部优化的三个（或更少的自由）观测参数差分探测。
