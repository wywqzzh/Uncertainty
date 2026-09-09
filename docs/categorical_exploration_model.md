# Categorical-Belief Exploration 模型

> 当前版本：`categorical-exploration-v3-uniform`，更新于 2026-09-06。
> 核心代码位于 `src/uncertainty/categorical/`，拟合配置位于
> `scripts/descriptive/categorical_entropy.yaml`。
>
> 当前方法：六类别 belief + 距离相关均匀混合观测 + 精确枚举平均 posterior
> + 归一化熵 + direct softmax。本文包括拟合与诊断流程，不包含 stopping、choice、
> lookahead。可选遗忘作用于未注视节点，不改变独立的 Gaussian 模型。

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

### 可选决策特征归一化

YAML 的 `model.normalize_features` 默认为 `false`，旧配置省略该字段也表示关闭。
开启时只转换决策特征：节点均值使用 `(mu - 3.5) / 2.5`（由配置的 value levels
两端推导中点和半跨度），distance 除以完整几何矩阵的最大距离，signed tree distance
除以完整矩阵的最大绝对值。节点熵、MI 已分别除以 `log(6)`、`log(8)`，保持原值；
其余二元 bias 和 centered class 编码保持原值。不做数据集或逐决策点 z-score。

评分、缓存梯度、回放与模拟使用相同转换。观测模型仍使用原始距离，belief、
value 轨迹和诊断图保留原始含义。参数的 `bounds` 与 `fixed` 由 YAML 自行指定，
程序不随开关自动换算；开启后系数解释为对归一化特征的权重。因此保持相同系数
数值切换开关可能改变预测，应使用独立输出目录拟合，并由保存配置重建对应模型。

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
trial ID；当前主流程的数据和图保存在 `exploration/categorical/`。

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
- \(\mathrm{Bias}_t(j)\)：可选的 side、switch、class、tree、二元树关系、绝对上下和相对方向 bias 之和，
  与 belief 矩阵 \(B_t\) 区分。

`enabled_biases` 统一控制
`distance/side/switch/class/tree/descendant/ancestor/same_level/vertical/relative_vertical/relative_horizontal`，未启用的项从 logit
和优化向量中删除。具体编码为：

| 特征 | 编码 | 系数解释 |
|---|---|---|
| distance | 原始欧氏距离 | 正系数惩罚远距离 |
| side | 左侧 +0.5，右侧 -0.5 | 左侧相对右侧的 logit 差 |
| switch | 当前配置使用连续同侧长度的指数特征；旧配置使用换侧 +0.5、同侧 -0.5 | 同侧与对侧的动态偏好强度 |
| class | 三个中心化 dummy，class4 为隐式基准 | 各类别相对 class4 的 logit 差 |
| tree | 后代为正树距离，同点为0，其余为负；第一眼全0 | 沿树转移的有符号距离权重 |
| descendant | 候选点是当前点的孩子或孙子时为1，否则为0 | 向任意后代移动的额外 logit |
| ancestor | 候选点是当前点的任务节点祖先时为1，否则为0 | 向父节点或祖父节点回退的额外 logit |
| same_level | 候选点与当前点同层且不是当前点时为1，否则为0 | 同层搜索的额外 logit |
| vertical | 坐标 y>0 为 +0.5，y<0 为 -0.5，y=0 为0 | 上方相对下方的 logit 差 |
| relative_vertical | 候选点高于当前点 +0.5，同层0，低于当前点 -0.5 | 向上相对向下的 logit 差 |
| relative_horizontal | 候选点在当前点右侧 +0.5，同列0，左侧 -0.5 | 向右相对向左的 logit 差 |

class 的第 \(k\) 个特征为：

\[
x_k(j)=\mathbf 1[j\in\mathcal C_k]-\frac{|\mathcal C_k|}{14},
\qquad k=1,2,3.
\]

四类节点依次为 `{1,2}`、`{3,4,5,6}`、`{7,10,11,14}`、`{8,9,12,13}`。
tree 的 sibling、cousin、ancestor 和跨树转移均为负，跨树路径经过中心。
三个二元树关系在第一眼均为0；`descendant` 不区分孩子和孙子，`ancestor`
不区分父节点和祖父节点。`same_level` 同时覆盖同树与跨树节点，跨树差异继续由
`switch` 表示。tree 与这些关系项都是独立开关，可以单独启用或同时启用。
distance 和 tree 直接读取几何矩阵对应行，不中心化；不对 value、熵或特征做 z-score。
side/class 和静态 switch 的中心化是固定编码，不是按每一步方差归一化。

### 可选上下偏好

`vertical` 是静态位置偏好，默认不启用。仅当 `enabled_biases` 显式包含
`vertical` 时，模型使用 `beta_vertical`，其固定值或范围仍由 YAML 指定。

\[
B_{\mathrm{vertical},t}(j)
=\tfrac12\beta_{\mathrm{vertical}}\operatorname{sign}(y_j).
\]

正系数偏向上方，负系数偏向下方；节点1、2在水平轴上，特征为0。
该项从第一眼起生效，不依赖注视历史，不改变 belief 更新。使用坐标的符号而非
高度本身，因此不随几何缩放改变。新增实验可在原有 bias 列表后加入 `vertical`，
并在 `fit.parameters` 中增加：

```yaml
beta_vertical:
  bounds: [-10.0, 10.0]
```

未启用时不要配置 `beta_vertical`；旧配置和旧结果保持未启用行为。
现有实验 YAML 不自动加入此项，新实验需显式配置并使用独立输出目录。

### 可选相对上下与左右

两个相对方向项默认关闭，仅由 `enabled_biases` 中的 `relative_vertical` 和
`relative_horizontal` 分别启用。它们保留绝对 `vertical`、`side`、`switch` 等已有项，
不替代或自动启用这些项。

按确认的任务图片使用以下显示层级：

- 从上到下：`{7,11}`、`{8,3,5,12}`、`{1,0,2}`、`{9,4,6,13}`、`{10,14}`。
- 从左到右：`{8,9}`、`{7,3,4,10}`、`{1}`、`{0}`、`{2}`、`{11,5,6,14}`、`{12,13}`。

中心点0在六个候选节点竖列之间单独占据中线位置。令高度标签随向上递增，
水平标签随向右递增，当前节点为 i，候选节点为 j，则：

\[
B_{\mathrm{relative},t}(j)
=\frac{\beta_{\mathrm{relative\_vertical}}}{2}\operatorname{sign}(h_j-h_i)
+\frac{\beta_{\mathrm{relative\_horizontal}}}{2}\operatorname{sign}(c_j-c_i).
\]

标签只用于判断相对方向，不乘跨层数、不按高度或距离加权。`3→8` 同高且向左，
`3→7` 向上且同列；同一节点到自身的两个特征均为0。第一眼以中心点0为参照，
之后使用数据中的真实上一盯点；模拟则使用实际采样的上一盯点。

这套显示层级单独定义于 `task.geometry.relative_direction_features()`，返回两张
只读 `(15,15)` 表，不从旧欧氏坐标推导，也不修改旧坐标、距离、观测模型或 belief 更新。
层级并非树的深度，与 `same_level` 的含义不同。

启用对应项后，在 `fit.parameters` 中增加所需参数；例如两项都启用时：

```yaml
beta_relative_vertical:
  bounds: [-10.0, 10.0]
beta_relative_horizontal:
  bounds: [-10.0, 10.0]
```

也可使用现有 `fixed` 配置。未启用的参数必须缺省，旧配置不会增加自由参数。
方向表在拟合准备阶段构造；热循环只查表并加权，参数梯度为同一特征。
两者均为 policy 参数，改变它们不使 belief/MI 缓存失效，分步优化仍在内层拟合它们。
现有实验 YAML 不变，新实验需显式配置并使用独立输出目录。

### 连续同侧长度 Switch

当前节点级主配置固定 `switch_mode: exponential`、`switch_center: 2.66`、
`switch_tau: 1.762726437`。预测第 t 眼之前，令 r_t 表示此前连续注视同侧的点数：
第一眼为0；第一眼实际注视后为1；同侧继续时加1，换侧后重置为1。
中心 observation、padding 和其他 trial 均不参与计数。

\[
h(r)=\exp\left(\frac{r-2.66}{1.762726437}\right)-1,
\qquad
B_{\mathrm{switch},t}(j)=\beta_{\mathrm{switch}}
\begin{cases}
h(r_t),&j\text{ 位于对侧},\\
-h(r_t),&j\text{ 位于同侧}.
\end{cases}
\]

第一眼的整个 switch 项为0。指数不截断，不再乘0.5，也不受
`normalize_features` 影响。系数范围仍为 `[-10, 10]`：正系数对应短时偏同侧、
长时偏换侧，负系数方向相反。2.66 是选定的特征零点，不是由行为统计确定的因果阈值。
center 和 tau 是 YAML 固定结构设置，不增加自由参数或 BIC 参数数。

评分与 teacher forcing 根据真实 fixation 更新连续长度，simulation 根据实际采样的
fixation 更新。`policy_logits(..., same_side_run=r)` 在动态模式的非第一眼必须显式
提供 r。分步优化的 switch 梯度与评分使用同一个动态特征，保持特征复用和解析梯度。

旧配置省略新字段时仍为 `switch_mode: static`，保留原来的 +/-0.5 编码和数值结果。
结果 schema 不变，新设置保存在 `config.model`；新旧配置不得混合续跑或分析。
当前动态实验保存在
`exploration/categorical_dynamic_switch_vertical_relative_no_forgetting_accuracy_lbfgsb/`，
其余 categorical 实验结果已清理。

下一眼的 categorical probability 为：

\[
P(f_t=j\mid B_t,c_{t-1})
=
\frac{\exp L_t(j)}{
\sum_{k=1}^{14}\exp L_t(k)
}.
\]

### 可选第一眼独立 Bias

`model.separate_first_biases: true` 将第一眼与后续注视的 bias 系数分开。
第一眼仍使用中心 observation 更新后的同一份 belief，预测全部14个节点：

\[
L_1(j)=\beta_v\mu_{j,1}+\beta_u u_{j,1}+\beta_I I_{j,1}
-\beta_{d,1}d(0,j)+\beta_{s,1}S(j)+\beta_{z,1}Z(j)
+\sum_{k=1}^{3}\beta_{c,k,1}C_k(j).
\]

MI 项仅在 `path_information: true` 时存在。第一眼固定使用 distance、side、vertical
和三个中心化 class 特征，不使用 switch、tree、descendant、ancestor、same_level。
中心处 relative_vertical 与 vertical 相同，relative_horizontal 与 side 互为相反数，
所以不重复加入相对方向参数。若要复现共享模型在中心的方向贡献，应设置
`beta_first_vertical = beta_vertical + beta_relative_vertical`、
`beta_first_side = beta_side - beta_relative_horizontal`，未启用项按0计。

新增六个参数为 `beta_first_distance`、`beta_first_side`、`beta_first_vertical`、
`beta_first_class1/2/3`，全部支持 `fixed` 或 `bounds`。参数对象将三个 class 系数保存为
`beta_first_class` tuple；六项追加到原参数顺序末尾。开启时 `enabled_biases`
只控制第二眼及以后，不影响第一眼四类特征的存在。

`q_near/a_far/gamma/retention` 和 value、entropy、MI 系数始终共享。
第一眼实际注视后照常更新所有节点，再对未注视节点遗忘，直接进入第二眼；belief 不重置。
所有实际注视仍计入 NLL 和平滑准确率损失。新增系数仅属于 policy 参数，
不会使 belief 特征缓存失效；缓存评分和解析梯度使用与回放相同的 logit 函数。

缺省为 `false`，旧参数中缺少新增字段时按 `None` 读取。关闭时不接受第一眼参数，
新旧模式不可在同一目录混合续跑或分析。独立第一眼功能仍可通过自定义 YAML 开启，
使用 `--output-dir` 指定独立结果目录；参数图标注 Shared、First、Later 三组系数。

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
- stopping、choice 或 lookahead 参数。

### 12.1 可选遗忘

设置 `model.forgetting: true` 后增加记忆保留率 `retention`，记为
\(\rho\in[0,1]\)。每次真实 fixation 先按原观测函数更新14个节点，
再让未注视节点的更新后 belief 向配置中的先验 \(\pi_0\) 回退：

\[
b_{j,\mathrm{next}}(v)=
\begin{cases}
b_{j,\mathrm{post}}(v), & j=f_t,\\
\rho b_{j,\mathrm{post}}(v)+(1-\rho)\pi_0(v), & j\ne f_t.
\end{cases}
\]

下一眼的 value、entropy、MI 和概率均使用遗忘后的 belief。
中心初始化不遗忘；模拟在实际采样 fixation 的观测更新后执行相同遗忘。
轨迹中的每次 fixation 后状态包含遗忘。

`retention=1` 精确等价于无遗忘；`retention=0` 将未注视节点恢复到先验。
均匀先验下，单独的遗忘步骤不会降低熵，但观测与遗忘合起来不保证熵单调。
该参数按 fixation 计步，既削弱旧记忆，也削弱本次周边观测的信息。
它不是由回看行为直接测得的真实遗忘率。

旧配置缺少开关时默认为关闭，旧参数缺少 `retention` 时为 `None`。
关闭时不接受该参数，开启时必须按现有规则设置为自由或固定参数：

```yaml
model:
  forgetting: true
fit:
  parameters:
    retention:
      bounds: [0.0, 1.0]
```

启用遗忘时在模型配置中设置 `forgetting: true`，并为 `retention` 提供
`bounds` 或 `fixed`。新实验应显式指定独立输出目录。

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

数据集名称直接对应 `data/processed/<dataset>.joblib`；按 mask、线宽或连续重复
fixation 去重得到的数据集使用各自完整文件名，不在拟合入口中再次分组。

以一个数据集为例：

```bash
python scripts/descriptive/categorical/fit_multiseed.py \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup \
  --config scripts/descriptive/categorical_entropy.yaml \
  --n-seeds 200 --max-workers 200

python scripts/descriptive/categorical/plot_diagnostics.py \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup
```

`--dry-run` 只显示任务；`--smoke-test` 每个数据集取最多三个非空 fixation trial，
使用一个 seed 做短拟合且不保存。正常续跑只跳过配置、seed、trial ID及分数元数据
匹配的已有结果，不覆盖不匹配的文件。

每个 fit 原子保存一个 joblib：

```text
exploration/categorical/data/<dataset>/<dataset>_seed-<seed>.joblib
exploration/categorical/figs/<dataset>/*.png
```

joblib 包含实际配置、seed、trial ID、参数、NLL、预测数和优化状态；不保存完整
belief 轨迹、额外 summary、CSV、JSON 或日志。绘图时根据已保存参数重新回放，
并按优化目标的首个显著跳跃选择优质结果。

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

## 18. 历史 Gamma 验证

早期固定 gamma 搜索结果和专用脚本已经清理。当前只保留通用的
`fit_multiseed.py`、`plot_diagnostics.py` 和当前实验配置。

## 19. 可选平滑准确率损失

准确率项只改变训练目标，不改变观测矩阵、belief 更新、policy 或 softmax。
第 \(t\) 个决策点的真实 fixation 为 \(y_t\)，候选节点的决策分数为
\(L_t(j)\)，共14个标量。排除真实节点后，选取当前分数最高的竞争者：

\[
c_t=\arg\max_{j\ne y_t}L_t(j),\qquad
\ell_{\mathrm{acc},t}
=\frac{1}{1+\exp\left[-\left(L_t(c_t)-L_t(y_t)\right)/\tau\right]}.
\]

该损失位于0和1之间；真实节点明显排第一时接近0，明显预测错误时接近1，
是 Top-1 错误指示量的平滑近似。竞争者随参数及 belief 重新确定，不预先固定。
当前固定 \(\tau=0.02\)，使梯度集中在真实节点与最强竞争节点接近的决策点。

YAML 在已有 `fit.regularization` 中增加：

```yaml
regularization:
  gamma_lambda: 0.01
  accuracy_lambda: 0.0
  accuracy_tau: 0.02
```

`accuracy_lambda` 必须有限且非负，省略时为0；`accuracy_tau` 必须有限且为正。
二者都是固定训练超参数，不进入模型优化向量。DE 和 L-BFGS-B 使用同一个总目标：

\[
\mathcal L
=\mathrm{NLL}
+\lambda_{\mathrm{acc}}\sum_{t=1}^{N_{\mathrm{pred}}}\ell_{\mathrm{acc},t}
+N_{\mathrm{pred}}\lambda_\gamma\gamma.
\]

准确率项按所有真实预测求和，包括第一眼，不包括 padding。
`accuracy_lambda=0` 时跳过该计算，保持原来的 NLL 与 gamma 正则目标。
`score_model(..., include_accuracy=True, accuracy_tau=0.02)` 在同一次 Numba 评分循环中
返回未加权的 `accuracy_loss`；未计算时该字段为 `None`。

结果分别保存：

- `fit_result.score.exploration_nll`：原始 NLL。
- `fit_result.score.accuracy_loss`：未加权平滑准确率损失总和。
- `fit_result.accuracy_penalty`：准确率损失乘以 `accuracy_lambda`。
- `fit_result.regularization_penalty`：原有 gamma 惩罚，含义不变。
- `fit_result.objective_value`：NLL、准确率惩罚及 gamma 惩罚之和。

旧 `rank_lambda` 配置不再作为当前模型输入。新损失改变拟合目标，结果必须写入
独立目录，不与旧 rank-loss 结果混合。诊断按完整目标筛选 seed，但单独报告原始 NLL。

## 20. 节点与最优路径的互信息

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

### 20.1 拟合与回放的 trial 批量执行

评分和 teacher-forcing 回放共用 `generative._replay_trials()`：时间步串行，
每一步处理全部 active trials。拟合准备阶段按 fixation 长度稳定排序，内部 belief
存为 `(N,14,6)`；仍活跃的 trial 始终占据连续前缀，因此无需每一步复制或打包。
原始输入、trial ID、输出轨迹顺序不变，padding 仍为 NaN。

中心观察发生在第一眼预测之前；每一步先用当前 belief 计算所有决策特征，
随后按数据中的 fixation 更新全部14个节点。每个预测点的 NLL 和 accuracy loss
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
同时计算NLL与辅助损失，预热后15次中位数：无MI为0.0463秒（旧版0.0460秒），
MI系数10时为0.1259秒（旧版0.3499秒），约加速2.78倍。
无MI的NLL、概率及belief轨迹与冻结基线逐元素一致；有MI时NLL误差为0，
辅助损失误差约7.3e-12，35条trial回放概率最大误差约5.0e-16，belief轨迹误差为0。
这些是固定参数评分的性能与数值回归结果，不代表完整多seed优化的耗时或拟合结论。

### 20.2 局部优化的特征缓存与混合梯度

DE仍使用原始完整目标函数。L-BFGS-B使用同一个目标函数的混合梯度：
`q_near`、`a_far`、`gamma`及启用时自由的`retention`通过bounds内的一阶数值差分求导；value、节点熵、
互信息和各bias的系数使用解析梯度。固定参数不进入梯度向量。
数值差分默认步长为 `1e-8`，靠近上界时向后取差分。

局部优化按 `(q_near, a_far, gamma, retention)` 精确匹配缓存最近一组决策特征。
缓存由原有 `_replay_trials()` 在预测前写入，顺序仍为trial-major；只保存
value、节点熵，以及启用时的MI，不保存完整belief轨迹。任一观测或遗忘参数改变时重算；
只改变policy系数时直接复用。差分探测调用普通评分器，不改写基准特征缓存。

缓存评分继续调用原有 logit、稳定 NLL 和平滑准确率损失函数。bias导数的特征也由
同一个logit函数生成，避免引入第二套编码。NLL对系数的梯度为所有决策点的
“模型概率加权特征减去真实节点特征”之和。启用准确率损失时，再加上
最强错误节点与真实节点特征差乘以该损失对 margin 的导数；错误节点并列时使用
第一个最大节点，给出合法次梯度。gamma正则仍包含在观测参数差分的完整目标中。

这项修改保持同参数下的loss、概率、belief更新和数据顺序不变。解析梯度与原先
对所有参数进行有限差分的梯度存在舍入差异，局部搜索轨迹和最终参数不要求逐位相同。
最终候选仍通过原评分器生成保存的 NLL、accuracy loss 和正则项。
`evaluations`继续计入目标评估，包括局部优化的所有自由观测与遗忘参数差分探测。

### 20.3 独立多起点 L-BFGS-B

设置 `fit.optimizer: lbfgsb` 后，每个 worker 从一个起点执行一次全参数 L-BFGS-B，
复用现有特征缓存、policy 解析梯度和观测参数有限差分；不执行 DE 或 profile 搜索。
模型归一化仍单独由 `model.normalize_features` 控制，参数 bounds 与 fixed 由 YAML 给定。

多 seed 脚本中的 `--n-seeds` 此时表示起点总数。主进程用 YAML seed 生成
`ceil(n/2)` 行 Latin Hypercube 样本，每行展开为交替排列的 small/full 两个起点：
`q_near`、`a_far` 在 bounds 内线性分层，`gamma` 在对数尺度分层；同一对的观测
参数完全相同。small 的 policy 系数在 bounds 与 `[-2,2]` 的交集内初始化，没有
交集时取最近的允许边界；full 使用完整 bounds。固定参数不进入 LHS，所有起点
后续均在 YAML 完整 bounds 内搜索。奇数个起点时最后一行只保留 small。

220个起点即110个 small 加110个 full，各数据集共享这些初始向量。
结果增加 `initialization`（method、seed、count、start_id、kind）以及
`fit_result.initial_parameter_values`；向量对应 `free_parameter_names`，固定初始值
由 `fixed_parameters` 给出。续跑验证初始向量和设计总数，改变总数需使用新输出目录
或显式覆盖。旧 DE 结果保持可读。

核心 `fit_exploration(..., initial_values=...)` 可接收一个明确起点，未提供时按
fit seed 生成一个 small 起点。纯 L-BFGS-B 的 `de_converged/de_message` 为 `None`，
收敛状态由 L-BFGS-B 实际返回值决定，不把有限 objective 当作收敛。

### 20.4 分层全局优化

`profile_de_lbfgsb`只改变求解顺序，不改变模型或目标函数。外层DE仅搜索
`q_near`、`a_far`、`gamma`，以及启用时自由的`retention`；给定这些参数后，内层L-BFGS-B从固定的零系数
起点优化所有自由policy系数。固定起点使同一个观测参数候选的结果不依赖DE评估顺序。
外层结束后，再从最佳完整参数出发，对所有自由参数执行一次联合L-BFGS-B精修。

正式保存前仍调用普通评分器复算 NLL、gamma 正则和可选 accuracy loss。因此分层模式与
`de_lbfgsb`使用相同参数范围、参数数量和损失定义，但两者的搜索路径和最终局部最优解
可以不同。分层模式要求三个观测参数均为自由参数，并至少存在一个自由policy参数。

## 21. 按目标树区分上下偏好

`enabled_biases` 中的可选 `target_vertical` 使用两个共享 policy 系数：

\[
B_z(j)=\begin{cases}
\beta_{\mathrm{vertical,left}}Z(j),&j\text{ 属于左树},\\
\beta_{\mathrm{vertical,right}}Z(j),&j\text{ 属于右树}.
\end{cases}
\]

节点3、5、7、8、11、12的 `Z=+0.5`；4、6、9、10、13、14的 `Z=-0.5`；
中间节点1、2的 `Z=0`。系数由候选目标节点所在树决定，不由当前fixation决定，
中心观察后的第一眼与后续使用同一组系数。`side` 仍表示独立的左右偏好。

参数名为 `beta_vertical_left` 和 `beta_vertical_right`，支持 `fixed/bounds`；
目标树实验使用 `[-10,10]`。两者相等时与原共享 `vertical` 完全等价，
因此禁止同时启用这两个bias家族。当前 `target_vertical` 仅支持
`separate_first_biases=false`；与独立第一眼模式同时配置时明确报错。

该项默认关闭，旧方向项及旧结果仍可回放。当前保留实验关闭 `vertical`、
`relative_vertical` 和 `relative_horizontal`，保留其他bias和节点熵，关闭遗忘与MI。
新系数只影响policy，可复用belief缓存。
配置为 `scripts/descriptive/categorical_entropy.yaml`，
使用17个自由参数，gamma正则0.01、accuracy权重2、tau=0.02。
结果保存在 `exploration/categorical_entropy/`。
三个mask条件使用动态switch；Xixi15和Yaya20的已有结果保存的是静态switch配置。
当前只保留上述一个YAML；后续需要静态switch时，将其中的 `switch_mode` 改为 `static`。
诊断回放使用结果内部的配置，不依赖被删除的YAML。

## 22. 按数据集校准动态 switch

独立模块 `uncertainty.categorical.switch_calibration` 提供
`switch_statistics(fixations, lengths, side)` 和
`estimate_switch_parameters(fixations, lengths, side)`。
输入为已经通过数据验证的节点ID序列，不改变数据、模型参数或belief。

拟合脚本增加 `--calibrate-switch`。启用后，主进程在每个数据集的
`choice_valid` trial 上估计一次 center/tau，所有seed共用该估计。
不传开关时继续使用原YAML固定值。校准要求启用指数switch；
开关启用时，YAML中的center/tau被数据估计值覆盖。

1. 每次实际换侧结束一个完整同侧段，其长度参与center均值。
   trial末尾尚未换侧的段是右截尾段，不进入完整段均值。
   因而center是观察到的完整段均值，不声称是未经截尾的总体期望长度。
2. 每个有下一眼的决策点为对应r提供一次机会；下一眼换侧则计一次事件。
   最后一眼没有下一眼，不进入分母。截尾段中已经观察到的转移仍进入统计。
3. 用换侧次数/机会数得到经验概率。以机会数为权重，拟合单调指数曲线，
   不人工删除r=1或2；早期下降由整体单调拟合平滑。

具体校准曲线为

\[
p(r)=p_0+(p_R-p_0)
\frac{\exp((r-r_{\min})/\tau)-1}
{\exp((r_{\max}-r_{\min})/\tau)-1},
\qquad 0\le p_0\le p_R\le1.
\]

最小化 `sum(n_r * (p(r)-switches_r/n_r)^2) / sum(n_r)`。
端点概率只辅助估计tau，不进入正式policy。数值搜索使用三个确定起点，
tau范围为观测r跨度的0.001至1000倍，用稳定指数比值避免溢出。
缺少完整段、少于三个有效r、平坦或数值极限曲线时明确报错，
不静默回退到2.66或其他常数。该检查不是统计意义上的可辨识性证明。

正式特征仍为 `expm1((r-center)/tau)`；仅beta_switch参与主优化器。
校准不在worker或优化循环内执行，smoke模式也先用完整拟合样本校准，
随后只用三个非空trial做短拟合；dry-run允许计算校准但不拟合、不保存。

结果的 `config.model` 保存实际center/tau，额外的 `switch_calibration`
保存方法版本、完整段数量、各r机会数/换侧数及拟合概率。
绘图与回放仅使用保存值；续跑重新校准一次并核对配置和校准记录，禁止混用。
这些量来自同一批行为数据，并非外部已知常数；当前自由参数表只统计主优化器参数，
不能据此宣称额外的数据驱动校准没有复杂度。未来有测试集时只能在训练集校准。

例如，沿用现有无遗忘配置并为新实验指定独立目录：

```bash
PYTHONPATH=src python scripts/descriptive/categorical/fit_multiseed.py \
  --config scripts/descriptive/categorical_entropy.yaml \
  --datasets Xixi_mask_8_mask-20_width-0.050_dedup \
  --calibrate-switch --n-seeds 150 --max-workers 150 \
  --output-dir exploration/categorical_switch_calibration_example/data
```

## 23. 三层时间查表 class 特征

`class_mode: fixed` 为默认模式，继续使用原四类及三个相对基准系数。
`class_mode: time_table` 将原 class 项替换为一个时间查表项；两者不叠加，
仍由 `enabled_biases` 中的 `class` 控制是否启用。

查表的三层依次为节点1、2，节点3至6，节点7至14。对每个数据集，
在与拟合一致的 `choice_valid` trial 中统计实际第t眼的层级计数：

\[
\widehat p_\ell(t)=\frac{n_{t,\ell}}{\sum_{k=1}^{3}n_{t,k}},
\qquad
B_{\mathrm{class},t}(j)=\beta_{\mathrm{class,time}}\widehat p_{\ell(j)}(t).
\]

第一眼t=1使用中心观察后的belief，中心观察本身不计数。padding与已结束trial
不进入该时间点分母。使用所有实际时间点，不平滑、不合并尾部，也不根据先前
曲线分析删除第11眼。该特征是原始层级比例，不取对数，不除以该层节点数，
也不额外归一化；14节点softmax不会自动复现表中的层级概率。

新参数 `beta_class_time` 支持fixed/bounds，参考范围为[-10,10]；查表模式不允许
`beta_class1/2/3`，固定模式不允许 `beta_class_time`。第一版查表模式要求
`separate_first_biases=false`。其他bias、belief更新、遗忘与损失均不变。

拟合入口为每个数据集生成一次表，所有seed共用。结果的 `config.model`
保存 `class_mode` 与完整的 `class_probabilities`，顶层 `class_time_counts`
保存计数。续跑核对表和计数，回放只使用已保存的表，不重新估计。
核心评分不自动从传入trial推导表，以免分析或模拟时改变模型。
公开 `policy_logits` 在非第一眼使用 `fixation_number` 明确指定时间；
simulation超过表覆盖的长度时明确报错，不静默外推。

查表与梯度只需要每步访问3个概率。概率表在拟合准备阶段绑定，改变
`beta_class_time` 不触发belief/MI重算。现有参数图会显示新系数，查表模式额外
生成 `class_time_table.png`，标示三条经验概率曲线及各时间点的样本数。

该功能保留在模型和通用拟合、诊断脚本中，专用实验配置与结果已清理。
后续使用时需在自定义 YAML 中设置查表模式，并通过 `--output-dir` 指定独立目录。

该表来自同一批行为数据，属于样本内经验特征。不能因为优化系数从3个降为1个，
就认定模型总体复杂度降低，或直接用只计优化参数的BIC宣称更优。
尾部小样本比例须谨慎解释；将来进行样本外检验时，应只用训练集生成并冻结表。
