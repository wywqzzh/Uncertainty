# Categorical 路径—节点两层 Exploration 模型

> 状态：已实现独立核心、配置与验证测试；尚未进行正式多 seed 拟合。
> 本文沿用现有 categorical belief 和真实观测更新，将下一眼决策改为两层：
> 先选择探索路径，再选择路径上的注视节点。
> 当前 direct 模型的定义见 [categorical_exploration_model.md](categorical_exploration_model.md)。

## 1. 模型假设与范围

每次预测下一眼时，模型完成两次概率分配：

1. 根据当前 belief、当前位置和路径特征，在8条合法路径之间分配探索概率。
2. 对每条路径，在它的3个节点之间分配注视概率。
3. 将所有包含同一节点的路径贡献相加，得到14个节点的最终注视概率。

这里的“选择路径”是本次探索方向，不是 trial 最终选择的路径，也不是该路径为
客观最优路径的概率。路径层使用当前 belief，不读取真实 `chosen_path` 或
`optimal_path`。拟合数据没有记录本次探索路径，因此计算 likelihood 时需要对
这个潜变量求和。

第一版每次决策都重新选择探索路径，不维护跨时间持续的路径意图。第一版不加入
假设观测、lookahead、遗忘或 MI 特征；节点层暂不单独加入节点 value。

### 可选决策特征归一化

YAML 的 `model.normalize_features` 默认为 `false`，旧配置缺少该字段时保持原行为。
开启后，路径层 value 均值使用 `(V - 10.5) / 7.5`，中心和尺度由三节点路径及
value levels 推导；节点层 distance 除以完整几何矩阵的最大距离，signed tree
distance 除以完整矩阵的最大绝对值。路径熵 `H/log(16)`、节点熵 `H/log(6)`、
静态路径 bias、相对路径 bias 及其他节点 bias 保持现有编码。

该转换在评分、缓存特征与梯度、回放和模拟中一致执行。不做逐决策点或数据集
z-score，不改变观测更新、路径总价值分布以及输出轨迹中的原始 value。
所有参数的 `bounds` 和 `fixed` 继续由 YAML 设置，开关不会自动更改它们。
开启后参数表示归一化特征的权重；相同数值可能产生不同预测，新拟合应使用
独立输出目录，画图时读取结果保存的开关。

## 2. 任务、时间与符号

以下先描述单个 trial。多 trial 拟合时，在同一公式上增加 trial 下标即可。

| 符号 | 维度或取值 | 含义 |
|---|---|---|
| \(j\) | \(1,\ldots,14\) | 任务节点ID |
| \(0\) | 中心点 | 仅作为观测位置，不作为候选注视节点 |
| \(v\) | \(1,\ldots,6\) | 节点 value 类别，数值就是1–6 |
| \(v_j^*\) | 标量 | trial 中节点 \(j\) 的真实 value |
| \(t\) | \(1,\ldots,T\) | 实际 fixation 编号 |
| \(f_t\) | \(1,\ldots,14\) | 数据中第 \(t\) 眼的真实注视节点 |
| \(c_{t-1}\) | \(0,\ldots,14\) | 预测第 \(t\) 眼前的位置；\(c_0=0\)，其后为 \(f_{t-1}\) |
| \(B_t\) | \(14\times6\) | 预测第 \(t\) 眼前的 belief；\(B_1\) 已经过中心观察 |
| \(b_{j,t}(v)\) | 标量 | 节点 \(j\) 的 belief 在类别 \(v\) 上的概率 |
| \(\mu_t,u_t\) | 各 \(14\) 维 | 节点期望 value 和归一化熵 |
| \(p\) | \(1,\ldots,8\) | 合法路径索引 |
| \(\mathcal P_p\) | 3个节点ID | 第 \(p\) 条路径的节点集合 |
| \(S_p\) | \(3,\ldots,18\) | 路径三个节点的总 value 随机变量 |
| \(h_{p,t}\) | \(16\) 维 | 当前 belief 下，路径总 value 的概率分布 |
| \(V_t,U_t\) | 各 \(8\) 维 | 路径总 value 的均值和归一化熵 |
| \(X^{\mathrm{path}}\) | \(8\times3\) | 路径的固定方向特征：左右、上下分支、叶节点上下 |
| \(F_t^{\mathrm{path}}\) | \(8\times3\) | 相对当前位置的特征：同侧、同分支、同路径 |
| \(\pi_t\) | \(8\) 维 | 探索路径概率 |
| \(\rho_t\) | \(8\times14\) | 各路径内的条件节点概率；不在路径上的元素为0 |
| \(P_t\) | \(14\) 维 | 最终下一眼节点概率 |

8条合法路径沿用任务几何的固定顺序：

| 路径 | 三个节点 |
|---|---|
| 1 | \((1,3,7)\) |
| 2 | \((1,3,8)\) |
| 3 | \((1,4,9)\) |
| 4 | \((1,4,10)\) |
| 5 | \((2,5,11)\) |
| 6 | \((2,5,12)\) |
| 7 | \((2,6,13)\) |
| 8 | \((2,6,14)\) |

belief 的每一行满足：

\[
b_{j,t}(v)\ge0,\qquad \sum_{v=1}^{6}b_{j,t}(v)=1.
\]

## 3. 从节点 Belief 得到 Value 和 Entropy

对每个节点计算当前期望 value：

\[
\mu_{j,t}=\sum_{v=1}^{6}v\,b_{j,t}(v).
\]

使用自然对数计算归一化熵：

\[
u_{j,t}=-\frac{1}{\log6}
\sum_{v=1}^{6}b_{j,t}(v)\log b_{j,t}(v),
\qquad 0\log0:=0.
\]

因此 \(1\le\mu_{j,t}\le6\)，\(0\le u_{j,t}\le1\)。均匀 belief 的熵为1，
集中在单一类别的 belief 的熵为0，无论那个类别是否符合真实 value。

## 4. 第一层：探索哪一条路径

### 4.1 路径总价值分布与均值

设路径 \(p\) 包含节点 \(j_1,j_2,j_3\)，路径总 value 随机变量为：

\[
S_p=V_{j_1}+V_{j_2}+V_{j_3}\in\{3,4,\ldots,18\}.
\]

其中 \(V_j\) 是节点 value 随机变量，当前分布为 \(b_{j,t}\)；它与路径期望值
\(V_t(p)\) 区分。在当前节点 belief 相互独立的近似下，总价值概率为：

\[
h_{p,t}(s)
=\sum_{\substack{v_1,v_2,v_3\in\{1,\ldots,6\}\\v_1+v_2+v_3=s}}
b_{j_1,t}(v_1)b_{j_2,t}(v_2)b_{j_3,t}(v_3),
\qquad s=3,\ldots,18.
\]

即对三个六维 belief 做离散卷积：

\[
h_{p,t}=b_{j_1,t}*b_{j_2,t}*b_{j_3,t}.
\]

先卷积前两个节点，得到总 value 为2–12的11维分布；再与第三个节点卷积，
得到总 value 为3–18的16维分布。数组第0项对应总 value 3，第15项对应总 value 18。
不同节点组合只要总价值相同，就累加到同一类别。例如 \((1,2,6)\) 和 \((2,2,5)\)
都计入总价值9的概率。

该分布满足：

\[
h_{p,t}(s)\ge0,\qquad \sum_{s=3}^{18}h_{p,t}(s)=1.
\]

由此计算路径均值：

\[
V_t(p)=\sum_{s=3}^{18}s\,h_{p,t}(s)
=\sum_{j\in\mathcal P_p}\mu_{j,t}.
\]

一次计算得到8维向量 \(V_t\)，每项范围为 \([3,18]\)。两种均值算法结果相同，
实现时可直接使用节点均值之和。均值的可加性不要求节点独立，但以上卷积分布
使用了当前模型的节点独立近似。不同路径共享节点，并不因此相互独立；这里
只计算每条路径各自的总价值边缘分布。

### 4.2 路径不确定性

根据16类别的路径总价值分布计算归一化熵：

\[
U_t(p)=-\frac{1}{\log16}\sum_{s=3}^{18}
h_{p,t}(s)\log h_{p,t}(s),
\qquad 0\log0:=0.
\]

得到8维向量 \(U_t\)，每项范围为 \([0,1]\)。它衡量“这条路径三个节点加起来
是多少”的不确定程度。除以 \(\log16\) 是按16种总价值类别的理论最大熵归一化，
不按当前实际非零类别数改变分母。

路径总价值集中于单一类别时熵为0。三个节点的 belief 都均匀时，路径总价值
分布仍不均匀：中间总价值对应更多节点组合。因此均匀节点先验下，节点熵为1，
但路径总价值的归一化熵小于1，不额外把初始路径熵缩放成1。

该定义替代路径平均节点熵，不等于三个节点联合状态的熵，也不等于“哪条路径
最优”的身份熵。第二层继续使用第3节定义的各节点六类别熵 \(u_{j,t}\)。

### 4.3 距离仅进入节点层

令任务坐标为 \(x_j\in\mathbb R^2\)，则：

\[
d(c,j)=\lVert x_c-x_j\rVert_2.
\]

\(d\) 读取现有 \(15\times15\) 几何距离矩阵。路径层不计算平均距离，也没有
路径距离系数。节点层保留到实际候选节点的距离成本；它影响路径内部三个节点的
相对选择概率，不对选择远处整条路径的总概率直接施加惩罚。

### 4.4 三个固定方向 Bias

固定方向特征描述不依赖当前位置的空间偏好。将路径按顺序记为
\((j_{p,1},j_{p,2},j_{p,3})\)，分别对应第一层、第二层和叶节点。
令 \(y_j\) 为任务坐标 \(x_j\) 的纵坐标，定义：

\[
x_{\mathrm{LR}}(p)=
\begin{cases}
+\tfrac12,&j_{p,1}=1\quad\text{（左树）},\\
-\tfrac12,&j_{p,1}=2\quad\text{（右树）},
\end{cases}
\]

\[
x_{\mathrm{branch}}(p)=
\begin{cases}
+\tfrac12,&j_{p,2}\in\{3,5\}\quad\text{（上分支）},\\
-\tfrac12,&j_{p,2}\in\{4,6\}\quad\text{（下分支）},
\end{cases}
\]

\[
x_{\mathrm{leaf}}(p)=
\begin{cases}
+\tfrac12,&y_{j_{p,3}}>y_{j_{p,2}},\\
-\tfrac12,&y_{j_{p,3}}<y_{j_{p,2}}.
\end{cases}
\]

叶节点方向是相对于该叶节点的父节点，而不是相对于中心。当前任务中不存在
叶节点与父节点纵坐标相同的情况。完整编码如下：

| 路径 | \(x_{\mathrm{LR}}\) | \(x_{\mathrm{branch}}\) | \(x_{\mathrm{leaf}}\) |
|---|---:|---:|---:|
| \((1,3,7)\) | \(+1/2\) | \(+1/2\) | \(-1/2\) |
| \((1,3,8)\) | \(+1/2\) | \(+1/2\) | \(+1/2\) |
| \((1,4,9)\) | \(+1/2\) | \(-1/2\) | \(-1/2\) |
| \((1,4,10)\) | \(+1/2\) | \(-1/2\) | \(+1/2\) |
| \((2,5,11)\) | \(-1/2\) | \(+1/2\) | \(+1/2\) |
| \((2,5,12)\) | \(-1/2\) | \(+1/2\) | \(-1/2\) |
| \((2,6,13)\) | \(-1/2\) | \(-1/2\) | \(+1/2\) |
| \((2,6,14)\) | \(-1/2\) | \(-1/2\) | \(-1/2\) |

三列构成 \(X^{\mathrm{path}}\in\mathbb R^{8\times3}\)，每条路径编码唯一，
包括相对于当前位置处于另一侧的4条路径。但三个加性系数仍共享方向偏好，
不能任意指定8条路径各自的分数；任意路径偏好需要7个相对基准自由参数。
唯一编码也不保证任意系数下各路径分数都不同，例如全部系数为0时仍然并列。

### 4.5 三个相对当前位置的 Bias

相对特征描述保持刚才探索方向的倾向。参照始终是上一次真实 fixation
\(c=c_{t-1}\)，不使用预测中概率最大的路径，不读取真实最终选择路径，
也不假设已经知道被试心中的当前探索路径。

定义节点所属的第一层树根 \(r(c)\)：

\[
r(c)=
\begin{cases}
1,&c\in\{1,3,4,7,8,9,10\},\\
2,&c\in\{2,5,6,11,12,13,14\}.
\end{cases}
\]

对深度至少为2的节点，定义其第二层分支起点 \(g(c)\)：

\[
g(c)=
\begin{cases}
3,&c\in\{3,7,8\},\\
4,&c\in\{4,9,10\},\\
5,&c\in\{5,11,12\},\\
6,&c\in\{6,13,14\}.
\end{cases}
\]

第一层节点没有唯一第二层分支，因此不定义 \(g(1),g(2)\)。
三个特征分别为：

\[
F_{\mathrm{same\_side}}(c,p)=
\begin{cases}
\mathbf1[j_{p,1}=r(c)],&c\ne0,\\
0,&c=0,
\end{cases}
\]

\[
F_{\mathrm{same\_branch}}(c,p)=
\begin{cases}
\mathbf1[j_{p,2}=g(c)],&\operatorname{depth}(c)\ge2,\\
0,&\operatorname{depth}(c)<2,
\end{cases}
\]

\[
F_{\mathrm{same\_path}}(c,p)=
\begin{cases}
\mathbf1[j_{p,3}=c],&\operatorname{depth}(c)=3,\\
0,&\operatorname{depth}(c)<3.
\end{cases}
\]

这三列构成 \(F_t^{\mathrm{path}}\in\{0,1\}^{8\times3}\)。中心深度为0，
所以第一眼三列全部为0；三个固定方向特征在第一眼仍然启用。

| 当前位置 | 能确定的相对关系 | 设为0的特征 |
|---|---|---|
| 中心 | 无 | 同侧、同分支、同路径 |
| 第一层节点1或2 | 同侧 | 同分支、同路径 |
| 第二层节点3–6 | 同侧、同分支 | 同路径 |
| 第三层节点7–14 | 同侧、同分支、同路径 | 无 |

same_path 在本设计中仅表示“与当前叶节点所属的完整路径相同”。
当当前位置在上层时，即使历史中曾看过叶节点，也不保留那次路径作为额外状态。

### 4.6 路径 Bias 的合并与解释

路径 bias 总和为：

\[
\begin{aligned}
B_t^{\mathrm{path}}(p)
={}&a_{\mathrm{LR}}x_{\mathrm{LR}}(p)
+a_{\mathrm{branch}}x_{\mathrm{branch}}(p)
+a_{\mathrm{leaf}}x_{\mathrm{leaf}}(p)\\
&+a_{\mathrm{same\_side}}F_{\mathrm{same\_side}}(c_{t-1},p)\\
&+a_{\mathrm{same\_branch}}F_{\mathrm{same\_branch}}(c_{t-1},p)\\
&+a_{\mathrm{same\_path}}F_{\mathrm{same\_path}}(c_{t-1},p).
\end{aligned}
\]

六个标量系数分别拟合，各特征保留独立开关。固定方向的正系数分别表示偏左、
偏上分支、偏父节点上方的叶节点。相对关系的正系数分别表示保持同侧、
同分支、同完整路径的偏好；负系数表示相反方向。

三个相对特征是嵌套累加，不是三个互斥类别。例如当前位置为节点7时：

| 候选路径 | 同侧 | 同分支 | 同路径 | 相对 bias 总和 |
|---|---:|---:|---:|---|
| \((1,3,7)\) | 1 | 1 | 1 | \(a_{\mathrm{same\_side}}+a_{\mathrm{same\_branch}}+a_{\mathrm{same\_path}}\) |
| \((1,3,8)\) | 1 | 1 | 0 | \(a_{\mathrm{same\_side}}+a_{\mathrm{same\_branch}}\) |
| \((1,4,9),(1,4,10)\) | 1 | 0 | 0 | \(a_{\mathrm{same\_side}}\) |
| 右侧4条路径 | 0 | 0 | 0 | 0 |

因此 same_branch 系数表示在同侧基础上保持同分支的额外作用，
same_path 系数表示在同分支基础上保持同一路径的额外作用。
右侧4条路径虽然相对特征相同，固定方向编码和各自 belief 特征仍可区分它们。

原来的固定 side 项由 \(x_{\mathrm{LR}}\) 表达，原 switch 项由 same_side
替代，不再重复加入。非第一眼时，旧换侧编码满足
\(W_t(p)=1/2-F_{\mathrm{same\_side}}(c_{t-1},p)\)；
其中 \(1/2\) 是所有路径共享的常数，在 softmax 中抵消。两个系数同时拟合会重复。

### 4.7 路径分数与概率

路径分数为：

\[
L_t^{\mathrm{path}}(p)
=a_vV_t(p)+a_uU_t(p)
+B_t^{\mathrm{path}}(p).
\]

对8条路径做 softmax：

\[
\pi_t(p)
=P(p\mid B_t,c_{t-1})
=\frac{\exp L_t^{\mathrm{path}}(p)}
{\sum_{q=1}^{8}\exp L_t^{\mathrm{path}}(q)}.
\]

所有 \(a\) 都是待拟合的标量系数。例如正的 \(a_v\) 表示偏向高期望价值路径，
正的 \(a_u\) 表示偏向高熵路径。
参数允许的符号和具体 bounds 由独立 YAML 配置指定，本设计不把这些方向
当作已经得到的数据结论。

## 5. 第二层：路径上看哪一个节点

### 5.1 节点层分数

对于路径 \(p\) 内的候选节点 \(j\)，定义：

\[
L_t^{\mathrm{node}}(j\mid p)
=b_u u_{j,t}-b_d d(c_{t-1},j)+B_t^{\mathrm{node}}(j),
\qquad j\in\mathcal P_p.
\]

第一版的节点分数本身不随 \(p\) 改变，路径只决定哪些节点进入分母。
因此一次计算14个节点分数，之后可在每条路径上复用。

\(b_u\) 控制选定路径后是否优先看高熵节点，\(b_d\) 控制路径内部的移动距离成本。
节点熵系数独立于路径熵系数 \(a_u\)，距离只在节点层出现。两层不共享系数。

节点 value 暂不单独进入这一层。其作用通过第一层的路径期望价值体现。

### 5.2 Class 特征

四类节点为：

\[
\mathcal C_1=\{1,2\},\quad
\mathcal C_2=\{3,4,5,6\},\quad
\mathcal C_3=\{7,10,11,14\},\quad
\mathcal C_4=\{8,9,12,13\}.
\]

class4 是隐式基准。三个显式特征为：

\[
x_k(j)=\mathbf1[j\in\mathcal C_k]-\frac{|\mathcal C_k|}{14},
\qquad k=1,2,3.
\]

减去的常数分别为 \(2/14,4/14,4/14\)，沿用现有编码。它们在每条路径的
softmax 中也只是共同常数，因此不改变概率。这里不是按每条路径重新归一化，
也不是 z-score。

### 5.3 Tree 与二元关系特征

任务树的父子边为：中心连接1、2；1连接3、4；2连接5、6；3连接7、8；
4连接9、10；5连接11、12；6连接13、14。

令 \(\ell(c,j)\) 表示这棵完整树上从 \(c\) 到 \(j\) 的最短边数，
\(\operatorname{Desc}(c)\) 为严格后代集合，\(\operatorname{Anc}(c)\) 为严格祖先集合。
定义有符号树距离：

\[
T(c,j)=
\begin{cases}
0,&c=0\ \text{或}\ j=c,\\
+\ell(c,j),&j\in\operatorname{Desc}(c),\\
-\ell(c,j),&\text{其他情况}.
\end{cases}
\]

同胞、同树其他分支、祖先和跨树转移都使用负号；跨树最短路径经过中心。
该特征直接读取现有 `geometry.tree_distances[c, j]`。

另外定义三个二元特征：

\[
F_{\mathrm{desc}}(c,j)=\mathbf1[c\ne0,\ j\in\operatorname{Desc}(c)],
\]

\[
F_{\mathrm{anc}}(c,j)=\mathbf1[c\ne0,\ j\in\operatorname{Anc}(c)],
\]

\[
F_{\mathrm{level}}(c,j)
=\mathbf1[c\ne0,\ j\ne c,\ \operatorname{depth}(j)=\operatorname{depth}(c)].
\]

任务节点深度依次为：\(\{1,2\}\) 为1，\(\{3,4,5,6\}\) 为2，\(\{7,\ldots,14\}\)
为3。候选节点始终排除中心，因此 ancestor 只涉及任务节点祖先。
descendant 包括孩子和孙子；ancestor 包括父节点和祖父节点；same_level 包括
同树及跨树同层节点。第一眼时以上四个树关系特征全部为0。

节点层 bias 总和为：

\[
B_t^{\mathrm{node}}(j)
=\sum_{k=1}^{3}b_{\mathrm{class},k}x_k(j)
+b_{\mathrm{tree}}T(c_{t-1},j)
+b_{\mathrm{desc}}F_{\mathrm{desc}}(c_{t-1},j)
+b_{\mathrm{anc}}F_{\mathrm{anc}}(c_{t-1},j)
+b_{\mathrm{level}}F_{\mathrm{level}}(c_{t-1},j).
\]

所有 \(b\) 都是标量系数。未启用的 bias 项从公式和优化参数中删除。

第4节的六个路径 bias 只进入路径层。它们对一条给定路径的三个节点都是共同
数值，不能通过直接复制到节点层来改变该路径内部的选择概率。

### 5.4 路径内节点概率

每条路径内独立归一化：

\[
\rho_t(j\mid p)=
\begin{cases}
\displaystyle
\frac{\exp L_t^{\mathrm{node}}(j\mid p)}
{\sum_{k\in\mathcal P_p}\exp L_t^{\mathrm{node}}(k\mid p)},
&j\in\mathcal P_p,\\[8pt]
0,&j\notin\mathcal P_p.
\end{cases}
\]

因此每个 \(p\) 都满足 \(\sum_{j=1}^{14}\rho_t(j\mid p)=1\)。已看过的节点
仍然是候选节点，不因曾经被注视而自动排除。

## 6. 合并两层，得到实际注视概率

路径与节点的联合概率为：

\[
J_t(p,j)=\pi_t(p)\rho_t(j\mid p).
\]

\(J_t\) 是 \(8\times14\) 矩阵，只有24个路径内位置可能非零。对潜在路径求和：

\[
P_t(j)=P(f_t=j\mid B_t,c_{t-1})
=\sum_{p:j\in\mathcal P_p}\pi_t(p)\rho_t(j\mid p).
\]

例如：

\[
P_t(1)=\sum_{p=1}^{4}\pi_t(p)\rho_t(1\mid p),
\qquad
P_t(7)=\pi_t(1)\rho_t(7\mid1).
\]

概率天然归一化：

\[
\sum_{j=1}^{14}P_t(j)
=\sum_{p=1}^{8}\pi_t(p)
\sum_{j\in\mathcal P_p}\rho_t(j\mid p)=1.
\]

不能只保留最可能的一条路径，也不能对 \(P_t\) 再做一次 softmax。
报告 top-1 时取 \(\arg\max_j P_t(j)\)；top-2 使用这14个最终概率中最大的两个节点。

## 7. 初始状态与真实 Belief 更新

### 7.1 观测矩阵

沿用当前 uniform-mixture 观测模型。固定混淆矩阵 \(C\in[0,1]^{6\times6}\)
行表示感知类别，列表示真实类别；对角线为0，每列之和为1。
完整数值来自当前配置的 `model.confusion_matrix`。

\[
K^{\mathrm{near}}_{o,v}=
\begin{cases}
q_{\mathrm{near}},&o=v,\\
(1-q_{\mathrm{near}})C_{o,v},&o\ne v,
\end{cases}
\]

\[
d_{\max}=\max_{r,s\in\{0,\ldots,14\}}d(r,s),
\qquad
a(d)=a_{\mathrm{far}}+(1-a_{\mathrm{far}})
\left(1-\frac d{d_{\max}}\right)^\gamma,
\]

\[
K_{o,v}(d)=a(d)K^{\mathrm{near}}_{o,v}+rac{1-a(d)}6.
\]

\(q_{\mathrm{near}}\) 是直接注视时的正确识别概率，\(a_{\mathrm{far}}\) 是最远处
保留的近距离识别结构比例，\(\gamma\) 控制随距离衰减的形状。
沿用当前约束 \(q_{\mathrm{near}}\in[C_{\max}/(1+C_{\max}),1]\)、
\(a_{\mathrm{far}}\in[0,1]\)、\(\gamma>0\)，其中 \(C_{\max}=\max_{o,v}C_{o,v}\)。

### 7.2 单次真实观察的精确枚举平均更新

给定观测位置 \(f\)，对每个节点 \(j\) 取距离 \(d(f,j)\)。对六种可能 observation
逐一计算 Bayes posterior，然后用真实 value 对应的观测概率加权：

\[
w_j(o)=K_{o,v_j^*}(d(f,j)),
\qquad
b'_{j,o}(v)=
\frac{b_j(v)K_{o,v}(d(f,j))}
{\sum_{r=1}^{6}b_j(r)K_{o,r}(d(f,j))},
\]

\[
\overline b'_j(v)=\sum_{o=1}^{6}w_j(o)b'_{j,o}(v).
\]

权重为0的 observation 分支跳过，其余分支的分母必须为正。
每次观察都对14个节点执行这个更新，随后将平均 posterior 作为下一时刻唯一的
belief。这是当前确定性 replay 约定，不是保留全部潜在 observation history 的精确边缘化。

### 7.3 每个 Trial 的顺序

1. 将14个节点都初始化为配置先验；均匀先验示例为 \(b_{j,\mathrm{prior}}(v)=1/6\)。
2. 在中心 \(f=0\) 执行一次上述全局更新，得到 \(B_1\)。
3. 在第 \(t\) 眼前，用 \(B_t,c_{t-1}\) 计算两层概率及最终 \(P_t\)。
4. 用真实 \(f_t\) 累计损失，再以 \(f=f_t\) 更新全部节点得到 \(B_{t+1}\)。
5. 设置 \(c_t=f_t\)，继续下一眼。

预测出的路径和节点概率只影响本次行为损失。实际 replay 的下一个状态始终由
数据中真实 fixation 决定。第一眼也进入损失；空 fixation trial 不贡献预测损失。

## 8. 拟合目标与参数

### 8.1 节点行为 Likelihood

设共有 \(N\) 个 trial，第 \(n\) 个 trial 长度为 \(T_n\)，总预测数为：

\[
N_{\mathrm{pred}}=\sum_{n=1}^{N}T_n.
\]

拟合使用最终节点概率：

\[
\mathrm{NLL}
=-\sum_{n=1}^{N}\sum_{t=1}^{T_n}
\log P_{n,t}(f_{n,t}).
\]

没有真实探索路径标签，不能额外拟合一个“真实路径交叉熵”。

### 8.2 延续当前 Rank Loss 和 Gamma 正则

为与现有模型比较，若继续使用 rank loss，应先定义最终节点的等价 logit：

\[
z_{n,t}(j)=\log P_{n,t}(j).
\]

当前 rank loss 在两层模型中对应：

\[
\mathcal L_{\mathrm{rank}}
=\sum_{n,t}\log\left[
1+\exp\left(
\max_{j\ne f_{n,t}}z_{n,t}(j)-z_{n,t}(f_{n,t})
\right)\right].
\]

完整拟合目标为：

\[
\mathcal J
=\mathrm{NLL}
+\lambda_{\mathrm{rank}}\mathcal L_{\mathrm{rank}}
+N_{\mathrm{pred}}\lambda_\gamma\gamma.
\]

\(\lambda_{\mathrm{rank}}\) 和 \(\lambda_\gamma\) 是配置指定的非负超参数，设为0
时关闭对应项。它们不是新增自由参数。rank loss 作用于最终14个节点的排序，
不分别作用于路径层或各路径内部。

### 8.3 全部特征启用时的参数表

| 部分 | 参数 | 数量 |
|---|---|---:|
| 观测 | \(q_{\mathrm{near}},a_{\mathrm{far}},\gamma\) | 3 |
| 路径层核心 | \(a_v,a_u\) | 2 |
| 路径层固定方向 | \(a_{\mathrm{LR}},a_{\mathrm{branch}},a_{\mathrm{leaf}}\) | 3 |
| 路径层相对关系 | \(a_{\mathrm{same\_side}},a_{\mathrm{same\_branch}},a_{\mathrm{same\_path}}\) | 3 |
| 节点层核心 | \(b_u,b_d\) | 2 |
| 节点层 class | \(b_{\mathrm{class},1},b_{\mathrm{class},2},b_{\mathrm{class},3}\) | 3 |
| 节点层树关系 | \(b_{\mathrm{tree}},b_{\mathrm{desc}},b_{\mathrm{anc}},b_{\mathrm{level}}\) | 4 |
| 合计 | 若全部自由拟合 | 20 |

每个参数后续通过配置指定为固定值或自由范围；不启用的特征不占自由参数。
各层不再额外设置整体温度参数，避免与这一层所有系数的共同缩放重复。

两层混合后的 NLL 不是当前单层线性 softmax 的同一个目标函数。即使 belief 固定，
也不能直接沿用原 policy 梯度或假设内层优化仍然凸；实现时必须对上述最终节点
概率推导和验证梯度。

## 9. 结构本身带来的偏好

若两层所有 policy 系数都为0，则 \(\pi_t(p)=1/8\)，每条路径内的节点概率为
\(1/3\)。节点 \(j\) 的最终概率由包含它的路径数量 \(m_j\) 决定：

\[
m_j=\sum_{p=1}^{8}\mathbf1[j\in\mathcal P_p],
\qquad P_t(j)=\frac{m_j}{24}.
\]

| 节点层级 | 节点数 | 单个节点所属路径数 | 单个节点概率 | 整层总概率 |
|---|---:|---:|---:|---:|
| 第一层 | 2 | 4 | \(1/6\) | \(1/3\) |
| 第二层 | 4 | 2 | \(1/12\) | \(1/3\) |
| 第三层 | 8 | 1 | \(1/24\) | \(1/3\) |

这是模型结构自带的偏好，不需要额外系数。不同路径共享节点，也意味着实际 fixation
并不能唯一识别猴子想探索的路径。后续模型比较应区分结构偏好与 belief 特征各自
带来的收益，不能仅凭拟合改善就断言被试采用了分层策略。

## 10. 单个决策点的计算清单

| 步骤 | 输入 | 输出 |
|---|---|---|
| 节点统计 | \(B_t\)，\(14\times6\) | \(\mu_t,u_t\)，各14维 |
| 路径总价值分布 | 每条路径上三个六维 belief | 8个16维分布 \(h_{p,t}\) |
| 路径特征 | 总价值分布、路径表、当前位置 | \(V_t,U_t\)，各8维；\(X^{\mathrm{path}},F_t^{\mathrm{path}}\)，各 \(8\times3\) |
| 路径 softmax | 8个路径分数 | \(\pi_t\)，8维 |
| 路径内 softmax | 14个节点分数和路径表 | 8组三节点概率 |
| 概率汇总 | 24个路径—节点联合概率 | \(P_t\)，14维 |

这套决策不需要枚举未来观测或采样路径。两个 softmax 都用减去各自最大分数的方式
稳定计算；最终 \(\log P_t(j)\) 可对包含节点 \(j\) 的路径贡献使用 log-sum-exp，
避免极小概率下溢。

## 11. 独立实现与优化

### 11.1 模块和配置

实现位于 src/uncertainty/categorical_hierarchical/：

- generative.py：数据类型、观测更新、路径卷积、两层概率、梯度、评分、回放和模拟。
- fitting.py：YAML mapping 解析、fixed/bounds 参数解码、特征缓存和优化调度。
- __init__.py：公开接口。不依赖已有 categorical 或 Gaussian 包，只共享 task。

示例配置为 scripts/descriptive/categorical_hierarchical.yaml。路径和节点 bias
分别由 path_biases、node_biases 启用，未启用的参数不进入优化向量。初始先验由
配置给定，示例为均匀先验；支持其他严格正且归一化的六维先验。value_levels
在这一版本必须为整数1–6，以便使用长度16的路径总价值分布。

参数使用 beta_path_、beta_node_ 前缀。路径均值、路径熵、节点熵对应
beta_path_value、beta_path_entropy、beta_node_entropy。class 在参数对象中保存为
三元素 beta_node_class，在 YAML 中分别指定 beta_node_class1/2/3。

### 11.2 评分、回放与模拟

score_model 不保存轨迹，run_model 返回完整轨迹，两者共用同一 replay 内核。
内核按 trial、step 顺序执行，无内部线程池。单 fit 的 dataclass/几何配置只在
边界整理，Numba 循环只使用数组和标量，不使用 fastmath 改写概率计算。

回放状态0为先验、1为中心更新后、第 t+1 个状态为第 t 眼更新后。无效 padding
状态为 NaN；空 trial 仍有先验与中心更新后的两个状态，但不贡献行为损失。
实际保存的条件概率是每条路径内三个位置的紧凑数组，而非包含大量零的8×14数组：

| 字段 | Shape |
|---|---|
| belief_trajectory | (N,T+2,14,6) |
| value_trajectory、uncertainty_trajectory | (N,T+2,14) |
| path_probabilities | (N,T,8) |
| conditional_probabilities | (N,T,8,3)，第三维对应 geometry.paths 的三个位置 |
| fixation_probabilities | (N,T,14) |

simulate_model 生成固定长度的 fixation 序列。每次从最终节点概率采样一个实际节点，
再为14个节点分别采样 observation 并执行标准 Bayes 更新；中心观察也采样。
observations 为 (N,T+1,14) 的类别索引0–5，第0项是中心观察，fixation ID仍为1–14。
模拟不使用回放的“平均 posterior”替代实际采样 posterior。

### 11.3 Policy 解析梯度

令路径特征向量为 \(x_p\in\mathbb R^8\)，节点特征向量为
\(z_j\in\mathbb R^9\)，包括对应层的所有特征。分别记两个系数向量为
\(\alpha\in\mathbb R^8\)、\(\beta\in\mathbb R^9\)，路径和节点分数为
\(\alpha^\top x_p\)、\(\beta^\top z_j\)。关闭某项时其系数为0，优化时只提取自由项。

对于节点 \(j\)，定义它对应的潜在路径责任权重：

\[
w_{p\mid j}
=\frac{\pi(p)\rho(j\mid p)}{P(j)},\qquad p:j\in\mathcal P_p.
\]

这些权重只在计算 loss 梯度时使用，不作为下一时间点的路径状态。梯度为：

\[
\frac{\partial\log P(j)}{\partial\alpha}
=\sum_{p:j\in\mathcal P_p}w_{p\mid j}
\left(x_p-\sum_q\pi(q)x_q\right),
\]

\[
\frac{\partial\log P(j)}{\partial\beta}
=\sum_{p:j\in\mathcal P_p}w_{p\mid j}
\left(z_j-\sum_{k\in\mathcal P_p}\rho(k\mid p)z_k\right).
\]

对真实节点取负即得 NLL 梯度。令 \(r\) 为最强错误候选，
\(\delta=\log P(r)-\log P(f)\)，则 ranking loss 的 policy 梯度为：

\[
\operatorname{sigmoid}(\delta)
\left(\nabla\log P(r)-\nabla\log P(f)\right).
\]

实现用24个路径—节点责任贡献反向累计这两个梯度，不保存每个预测点的完整
Jacobian。竞争者并列时使用最小节点索引，梯度在并列处按这一分支取次梯度。

### 11.4 特征缓存与三种搜索

观测参数相同，就不需要重复更新 belief。缓存仅保存一组
q_near/a_far/gamma 对应的路径均值和熵 (M,8,2)、节点熵 (M,14)、
当前位置和目标节点 (M,)，M 为实际预测数。静态 bias 按当前位置查询，不为
每个预测点复制。路径分布计算先复用四个两节点前缀，再与八个叶节点卷积。

- de_lbfgsb：全参数一次 DE，再使用 policy 解析梯度与观测有限差分联合精修。
- profile_de_lbfgsb：外层只搜索自由观测参数，每个候选内优化 policy；
  默认使用截断到 bounds 的零向量和4个由 fit seed 生成的均匀起点。
  所有外层候选复用同一组起点，不依赖访问候选的顺序。最后再联合精修。
- lbfgsb：从一个指定起点执行一次全参数 L-BFGS-B，使用相同缓存和混合梯度。
  不运行 DE，也不调用 profile 内层多起点。

观测有限差分使用边界内方向，探针通过独立回放计算，不覆盖当前缓存；
gamma 正则的梯度精确加入。两个 DE 模式在观测全部固定时直接多起点优化 policy；
纯 lbfgsb 始终只使用当前一个起点。policy 全部固定时只优化观测，全部固定时仅评分。

多起点并不保证非凸内层的全局最优。这些优化模式不能预先宣称等价，后续正式
实验仍需比较。结果分别保存原始 NLL、ranking penalty、gamma penalty、
完整 objective、自由参数数量和各优化阶段的状态/耗时；有限目标值不代表收敛。

### 11.5 拟合与诊断脚本

多 seed 拟合入口为 scripts/descriptive/categorical_hierarchical/fit_multiseed.py。
不同数据集使用同一组从 YAML seed 开始的连续 seed；数据集和 seed 在外层进程池
并行，每个拟合进程内部保持单线程。每个完整 seed 原子保存一个 joblib，不保存
belief 轨迹或中间优化状态：

    PYTHONPATH=src python scripts/descriptive/categorical_hierarchical/fit_multiseed.py \
      --datasets Xixi_mask_8_mask-20_width-0.050_dedup \
      --n-seeds 200 --max-workers 200

默认结果目录为 exploration/categorical_hierarchical/data/<dataset>/。已有结果只有在
模型配置、拟合配置、seed 和 trial ID 完全一致时才会跳过。--smoke-test 只使用至多
三条非空 trial 和一个 seed，且不保存结果；--dry-run 不拟合、不预热也不写文件。

选择 `fit.optimizer: lbfgsb` 时，`--n-seeds` 表示独立起点总数。
主进程用 YAML seed 一次生成 `ceil(n/2)` 行 Latin Hypercube 样本，再将每行展开为
small/full 两个起点，编号从0开始交替排列。`q_near`、`a_far` 在 bounds 内线性分层，
`gamma` 在对数尺度分层；一对起点共享观测参数。small 的 policy 系数在 bounds 与
`[-2,2]` 的交集内初始化（没有交集时取最近的允许边界），full 使用完整 bounds。
奇数个起点时，最后一行只保留 small。因此220个起点包含110个 small 和110个 full。
固定参数不进入 LHS；后续优化始终使用 YAML 的完整 bounds。

各数据集复用同一组起点；worker 只接收一个初始向量，不重新随机初始化。结果增加
`initialization`（method、seed、count、start_id、kind），以及
`fit_result.initial_parameter_values`；初始向量顺序由 `free_parameter_names` 定义，
其余初始参数由 `fixed_parameters` 给出。相同 seed 和总数可续跑，改变总数会改变
LHS 点位，必须使用新输出目录或显式覆盖。旧 DE 结果不要求这些字段。
直接调用 `fit_exploration()` 时可用 `initial_values` 指定一个起点，未提供则按
fit seed 生成一个 small 起点。归一化仍单独由 `model.normalize_features` 控制。

诊断入口为 scripts/descriptive/categorical_hierarchical/plot_diagnostics.py：

    PYTHONPATH=src python scripts/descriptive/categorical_hierarchical/plot_diagnostics.py \
      --datasets Xixi_mask_8_mask-20_width-0.050_dedup

脚本按完整 objective 的首个显著跳跃选择优质 basin。参数均值和标准差使用该 basin；
prediction、belief、observation 和分层决策诊断只回放 objective 最低的单个 seed。
默认输出六张图：parameter_diagnostics.png、prediction_diagnostics.png、
belief_diagnostics.png、observation_diagnostics.png、hierarchical_diagnostics.png
和 path_prediction_diagnostics.png。
参数边界命中使用绝对容差 `1e-8`，不把“距边界不到参数范围的1%”算作命中。
采用配对 LHS 起点时，另输出 initialization_diagnostics.png，比较全部起点的
目标值、耗时、优质 basin 入选比例和优化器收敛状态。
路径是潜变量，因此分层诊断只显示路径概率、路径内节点概率和节点深度匹配，
不把真实最终选择路径当作 exploration 的路径标签。

路径预测图只使用真实 fixation 更新之前的八维路径概率，区分三个指标：

- 全部决策：概率最高的路径是否包含实际下一盯点。这是兼容率，不是唯一路径标签的准确率；
  均匀随机选路径时，根、中层、叶节点的参考兼容率分别为 1/2、1/4、1/8。
- 仅实际盯叶节点的决策：叶节点唯一确定所属路径，统计其是否位于 top-1/2/3 预测路径中。
- 与 trial 最终选择路径的 top-1/2/3 吻合率：仅作事后参照，不把它解释为逐时刻真实的规划路径。

横轴为实际 fixation 编号；逐时刻只使用仍有该次 fixation 的 trial，阴影为 trial bootstrap
95% CI。总体指标按决策点汇总，叶节点指标的分母只包含实际盯叶节点的决策。

### 11.6 可复现验证

专项测试：

    PYTHONPATH=src python -m unittest discover -s tests -p 'test_categorical_hierarchical.py'

关闭 JIT 的相同测试：

    NUMBA_DISABLE_JIT=1 PYTHONPATH=src python -m unittest discover -s tests -p 'test_categorical_hierarchical.py'

只读性能测试与两次三-trial短拟合：

    PYTHONPATH=src python scripts/regression/benchmark_categorical_hierarchical.py --smoke-test

性能工具不写入拟合结果，报告首次调用（包括 JIT 编译或缓存加载）、预热耗时、
缓存收益与进程峰值 RSS。短拟合使用极小迭代预算，只验证流程，不代表找到最优参数。
