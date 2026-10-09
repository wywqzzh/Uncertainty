# 贝叶斯 Belief 与联合决策模型

任务包含 14 个奖励节点和 8 条合法路径，每条路径由 3 个节点组成。每个节点的奖励取自 6 个离散等级：

$$
\mathcal V=\{v_1,\ldots,v_6\}.
$$

下文用 $1,\ldots,14$ 表示奖励节点，用 $0$ 表示中心位置。

## 1. Belief 定义

对于节点 $j$，用 $b_j(k)$ 表示其奖励属于第 $k$ 类的主观概率：

$$
b_j(k)\geq0,\qquad
\sum_{k=1}^{6}b_j(k)=1.
$$

默认配置中，各节点的奖励以相互独立的类别分布表示，并从相同的固定先验 $\pi$ 出发。均匀先验 $\pi_k=1/6$ 表示对各奖励类别没有先验偏好。

为了将 belief 转化为决策所需的低维特征，从每个节点提取两个量：**期望奖励** $\mu_j$ 和**归一化熵** $u_j$：

$$
\mu_j=\sum_{k=1}^{6}v_kb_j(k),
$$

$$
u_j=
-\frac{1}{\log6}
\sum_{k=1}^{6}b_j(k)\log b_j(k).
$$

其中 $u_j\in[0,1]$，越大表示越不确定，约定 $0\log0=0$。

---

## 2. 观测模型

当注视位置为 $s$ 时，节点 $j$ 的观测核由距离权重、中心视野观测核和均匀分布共同构成：

$$
K_{sj}(o,k)
=
P(O_j=o\mid V_j=v_k,s)
=w(d_{sj})K^{\mathrm{near}}_{ok}
+[1-w(d_{sj})]\frac16.
$$

其中，$d_{sj}$ 为节点与注视位置之间的距离；$K^{\mathrm{near}}_{ok}$ 表示直接注视节点时，将真实奖励类别 $k$ 感知为类别 $o$ 的概率；$w(d_{sj})$ 控制这一中心视野观测核所占的比例；$1/6$ 表示不提供类别信息的均匀观测。矩阵的列对应真实奖励类别 $k$，行对应内部观测类别 $o$。

一次注视同时影响全部 14 个节点；距离越远，均匀观测所占比例通常越大，信息越弱。下面分别定义距离权重与中心视野观测核。

### 2.1 距离对观测质量的影响

记任务中最大的位置距离为 $D$，距离权重定义为：

$$
w(d_{sj})
=
a_{\mathrm{far}}
+
(1-a_{\mathrm{far}})
\left(
1-\frac{d_{sj}}{D}
\right)^\gamma.
$$

其中：

- $a_{\mathrm{far}}$ 控制最大距离处仍保留多少视觉信息；
- $\gamma>0$ 控制视觉信息随距离衰减的速度。

直接注视时 $w(0)=1$；在最大距离处，$w(D)=a_{\mathrm{far}}$。

### 2.2 中心视野观测核与混淆矩阵

直接注视某个节点时，其观测由中心视野观测核 $K^{\mathrm{near}}$ 描述：

$$
K^{\mathrm{near}}_{ok}
=
q_{\mathrm{near}}\mathbf1[o=k]
+
(1-q_{\mathrm{near}})C_{ok}.
$$

其中，$q_{\mathrm{near}}$ 表示直接注视节点时正确识别奖励类别的概率，$C$ 为固定的混淆矩阵。

混淆矩阵满足

$$
C_{kk}=0,
\qquad
\sum_o C_{ok}=1.
$$

因此，$K^{\mathrm{near}}$ 的每一列均为合法的概率分布。

混淆矩阵 $C$ 根据六种奖励图形的多尺度视觉特征相似性构造。非对角元素按照列归一化，使外观越相似的图形具有越高的混淆概率。

矩阵的行和列均依次对应：

**星形、三角形、圆形、半圆形、菱形、五边形。**

当前使用的混淆矩阵为

$$
C\approx
\begin{pmatrix}
0 & 0.227 & 0.164 & 0.248 & 0.200 & 0.175\\
0.190 & 0 & 0.161 & 0.167 & 0.154 & 0.145\\
0.165 & 0.194 & 0 & 0.181 & 0.195 & 0.270\\
0.235 & 0.188 & 0.170 & 0 & 0.195 & 0.154\\
0.218 & 0.201 & 0.211 & 0.225 & 0 & 0.255\\
0.193 & 0.191 & 0.294 & 0.179 & 0.257 & 0
\end{pmatrix}.
$$

---

## 3. Belief 更新

设更新前节点 $j$ 的 belief 为 $b_j$。如果内部观测结果为 $o$，则对应的贝叶斯后验为

$$
b_j^{(o)}(k)
=
\frac{
b_j(k)K_{sj}(o,k)
}{
\sum_{\ell=1}^{6}
b_j(\ell)K_{sj}(o,\ell)
}.
$$

记真实奖励类别为 $k_j^*$，按真实奖励条件下各观测的发生概率对后验加权，得到平均后验：

$$
b'_j(k)
=
\sum_{o=1}^{6}
K_{sj}(o,k_j^*)
\,b_j^{(o)}(k).
$$

该更新对内部观测进行边缘化，发生概率为零的观测不贡献更新。

每个试次从中心位置开始。首先以当前先验（默认固定，可选联合学习）作为初始 belief，并通过中心位置的观测得到初始状态 $b_0$。

随后，以 $b_t$ 和当前位置 $s_t$ 预测下一注视 $s_{t+1}$，再更新为 $b_{t+1}$：

$$
b_t
\longrightarrow
s_{t+1}
\longrightarrow
b_{t+1}.
$$

经过 $T$ 次注视后，最终状态 $b_T$ 用于预测路径选择。

belief 随注视历史递归更新，不额外引入遗忘。

---

## 4. Exploration 阶段的决策模型

探索阶段的目标是根据当前 belief 和当前注视位置预测下一次注视。

对于每个候选节点 $j$，模型首先计算一个评分 $z_{t,j}$，再通过 softmax 得到下一次注视该节点的概率：

$$
P(s_{t+1}=j)
=
\frac{
\exp z_{t,j}
}{
\sum_{\ell=1}^{14}\exp z_{t,\ell}
}.
$$

初始位置为 $s_0=0$。三种决策模型的区别在于评分方式。

### 4.1 Local：局部价值、不确定性与空间偏置

Local 模型只使用候选节点自身的奖励信息，并结合其相对于当前注视位置的空间关系进行评分：

$$
z_{t,j}
=
\beta_v\mu_{t,j}
+
\beta_u u_{t,j}
+
\boldsymbol\beta_b^\top\phi(s_t,j).
$$

其中 $\phi(s_t,j)$ 包含下表中的 12 个 bias。记 $s=s_t$，$L_j$ 在左侧取 1、右侧取 0，$y_j$ 为纵坐标，$\ell_{sj}$ 为最短树路径的边数。表中指示特征在条件不成立时均取 0。

| Bias | 特征定义 | 正系数表示 |
|---|---|---|
| 距离 | $-d_{sj}$；原地为 0，其余为负 | 偏好距离当前位置更近的节点 |
| 左右侧 | $2L_j-1$ | 偏好左侧节点 |
| 换侧 | 异侧为 $+1$，同侧为 $-1$；从中心出发为 0 | 偏好切换到另一侧 |
| 类别 1 | $j\in\{1,2\}$ 时为 1 | 偏好第一层节点 |
| 类别 2 | $j\in\{3,4,5,6\}$ 时为 1 | 偏好第二层节点 |
| 类别 3 | $j\in\{7,10,11,14\}$ 时为 1 | 偏好该组叶节点 |
| 有符号树距离 | 后代取 $+\ell_{sj}$，其他不同节点取 $-\ell_{sj}$；原地及从中心出发为 0 | 偏好沿后代方向移动，并编码树路径距离 |
| 后代 | $j$ 为 $s$ 的严格后代时为 1 | 偏好当前节点的后代 |
| 祖先 | $j$ 为 $s$ 的严格祖先时为 1 | 偏好返回当前节点的祖先 |
| 同层 | $j\neq s$ 且二者深度相同时为 1 | 偏好同层的其他节点 |
| 左侧垂直方向 | $L_j\operatorname{sign}(y_j)$ | 在左侧偏好上方节点 |
| 右侧垂直方向 | $(1-L_j)\operatorname{sign}(y_j)$ | 在右侧偏好上方节点 |

类别 4 对应叶节点 $\{8,9,12,13\}$，作为参照组，不单独设置系数。

从中心位置出发时，后代、祖先和同层特征均取 0；原地注视同样不属于这三种关系。

所有候选节点共享同一组价值、不确定性和 bias 系数。

### 4.2 Linear：全局线性读出

每个候选节点的评分都由全部 14 个节点的期望奖励、不确定性和当前注视位置共同决定。将这些信息组成 43 维状态向量：

$$
x_t
=
[
\mu_{t,1:14},
\;
u_{t,1:14},
\;
\operatorname{onehot}_{15}(s_t)
]
\in\mathbb R^{43}.
$$

位置编码包含中心。各候选节点的评分由线性映射得到：

$$
z_t=W_ex_t+c_e,\qquad W_e\in\mathbb R^{14\times43}.
$$

$W_e$ 的第 $j$ 行决定候选节点 $j$ 如何读取整个 43 维状态。因此，不同候选节点可以对同一个全局状态使用不同的线性评分规则。

### 4.3 MLP：全局非线性读出

每个候选节点同样依据全部 14 个节点的期望奖励、不确定性和当前注视位置评分。MLP 将相同输入 $x_t$ 转化为共享的隐藏表示：

$$
h_t
=
\tanh(W_hx_t+c_h)
\in\mathbb R^{16}.
$$

其中 $W_h\in\mathbb R^{16\times43}$。随后计算各候选节点的评分：

$$
z_t=W_eh_t+c_e,\qquad W_e\in\mathbb R^{14\times16}.
$$

因此，MLP 可以表示期望奖励、不确定性以及当前位置之间的非线性关系，并利用这些关系预测下一次注视。

---

## 5. 停止决策

停止机制是一个可微的 evidence accumulation 模型。每个 belief state 的全局特征 $x_t$ 先被映射为非负 drift increment：

$$
\Delta e_t=\mathrm{softplus}(f_{\mathrm{stop}}(x_t)).
$$

trial 内的停止证据按时间累积：

$$
E_t=\sum_{k=0}^{t}\Delta e_k.
$$

停止边界 $B=\mathrm{softplus}(\rho_B)$ 与温度 $\tau=\mathrm{softplus}(\rho_\tau)$ 都是可学习正数。停止 hazard 写成二分类 logits 以复用评估接口：

$$
a_{t,\mathrm{continue}}=0,\qquad
a_{t,\mathrm{stop}}=\frac{E_t-B}{\tau},
$$

$$
P(Z_t=\mathrm{stop})=
\frac{\exp a_{t,\mathrm{stop}}}
{\exp a_{t,\mathrm{continue}}+\exp a_{t,\mathrm{stop}}}
=\sigma\left(\frac{E_t-B}{\tau}\right).
$$

Local 与 Linear 使用全局状态向量 $x_t$ 直接计算 drift。MLP 使用独立于注视和路径选择读出的隐藏层：

$$
h_t^{\mathrm{stop}}=\tanh(W_sx_t+c_s),\qquad
\Delta e_t=\mathrm{softplus}(w_e^\top h_t^{\mathrm{stop}}+c_e).
$$

STOP 是全局状态决策，不作为第 15 个注视目标，也不使用 Local 的目标节点 bias 特征。

---

## 6. 路径选择阶段

探索结束后，模型根据最终 belief 和最终注视位置预测 8 条合法路径的选择概率。

对于路径 $p$，记其评分为 $r_{T,p}$。最终选择概率由 softmax 给出：

$$
P(Y=p)
=
\frac{
\exp r_{T,p}
}{
\sum_{q=1}^{8}\exp r_{T,q}
}.
$$

### 6.1 Local 与 Linear

两种模型采用相同的全局线性选择形式，由终点的 43 维状态 $x_T$ 计算路径评分：

$$
r_T=W_cx_T+c_c,\qquad W_c\in\mathbb R^{8\times43}.
$$

选择阶段的输出权重与截距独立于探索阶段的评分参数。

### 6.2 MLP

MLP 模型首先使用与 exploration 阶段相同的隐藏层：

$$
h_T
=
\tanh(W_hx_T+c_h).
$$

随后计算路径评分：

$$
r_T=W_ch_T+c_c,\qquad W_c\in\mathbb R^{8\times16}.
$$

两个阶段共享隐藏层参数 $W_h,c_h$，但具有各自独立的输出权重和截距。

---

## 7. Loss

模型同时利用**注视序列**、**停止时刻**和**最终路径选择**进行训练，并对距离衰减参数 $\gamma$ 加入正则项。

设有 $B$ 个试次，第 $i$ 个试次包含 $T_i$ 次注视，以 $m_{it}=\mathbf1[t<T_i]$ 标记有效时间。记实际下一注视为 $y_{it}=s_{i,t+1}$，最终选择为 $c_i$，训练集平均注视次数为固定常数 $\bar T_{\mathrm{train}}$。停止标签在 $t<T_i$ 时为 continue，在 $t=T_i$ 时为 stop。

### 7.1 注视预测损失

注视序列的负对数似然定义为

$$
\mathcal L_{\mathrm{fix}}
=
-\frac{1}{B\bar T_{\mathrm{train}}}
\sum_{i,t:m_{it}=1}
\log
P(s_{i,t+1}=y_{it}).
$$

该损失只计算每个试次中的有效时间点。

### 7.2 停止预测损失

停止决策使用完整 stopping-time likelihood。第 $i$ 个试次在 $T_i$ 停止的概率为

$$
P(T_i)
=
\left[
\prod_{t<T_i}
P(Z_{it}=\mathrm{continue})
\right]
P(Z_{iT_i}=\mathrm{stop}).
$$

对应的负对数似然为

$$
\mathcal L_{\mathrm{stop}}
=
-\frac1B
\sum_{i=1}^{B}
\left[
\sum_{t<T_i}
\log P(Z_{it}=\mathrm{continue})
+
\log P(Z_{iT_i}=\mathrm{stop})
\right].
$$

这个损失直接优化停止时间分布。如果真实试次在较晚时间停止，模型在早期给出过高 stop hazard 会被 $\log P(Z_{it}=\mathrm{continue})$ 惩罚。

为了单独鼓励真实停止时刻越过 STOP 边界，可以选择加入 terminal margin：

$$
\mathcal L_{\mathrm{terminal}}
=
\frac1B
\sum_{i=1}^{B}
\mathrm{softplus}(-a_{iT_i,\mathrm{stop}}).
$$

默认 $\lambda_{\mathrm{terminal}}=0$；对该项的实验会显式设置非零系数。

### 7.3 路径选择损失

最终路径选择的负对数似然为

$$
\mathcal L_{\mathrm{choice}}
=
-\frac1B
\sum_i
\log P(Y_i=c_i).
$$

各试次的选择概率由其最终 belief 和最终注视位置共同决定。

### 7.4 总损失

最终训练目标为

$$
\boxed{
\mathcal L
=
\mathcal L_{\mathrm{fix}}
+
\lambda_s\mathcal L_{\mathrm{stop}}
+
\lambda_{\mathrm{terminal}}\mathcal L_{\mathrm{terminal}}
+
\lambda_c\mathcal L_{\mathrm{choice}}
+
\lambda_\gamma\gamma
}.
$$

其中 $\lambda_s=1.0$、$\lambda_{\mathrm{terminal}}=0.0$、$\lambda_c=1.0$、$\lambda_\gamma=0.01$，分别控制停止损失、终点 margin、选择损失与正则强度。

记观测参数为 $\theta_o=(q_{\mathrm{near}},a_{\mathrm{far}},\gamma)$，决策系数、权重和截距为 $\theta_d$，两组参数联合估计：

$$
(\hat\theta_o,\hat\theta_d)
=
\underset{
\theta_o\in\Theta_o,\,
\theta_d
}{
\arg\min
}
\;
\mathcal L(\theta_o,\theta_d).
$$

其中，$\Theta_o$ 表示观测参数的允许范围；混淆矩阵 $C$ 以及任务几何结构保持固定；先验 $\pi$ 默认固定，启用 `learn_prior` 时与其他参数联合优化。
---

## 8. 闭环模拟

拟合后的模型可以作为完整 agent 执行单个 trial。给定 14 个节点的真实值，模型从中心观察后的初始 belief 开始，在每个 belief state 上先更新停止证据并转成 stop hazard；若继续，则用 fixation readout 选择下一眼并通过同一 Bayesian belief 更新规则更新 belief；若停止或达到 `max_fixations`，则用 choice readout 选择最终路径。

包内接口为：

```python
model, geometry, result = load_fitted_model(path, device="cpu")
sim = simulate_trial(model, node_values, geometry, max_fixations=8, policy="deterministic")
```

`policy="deterministic"` 时 stop hazard 达到 0.5 即停止，fixation 和 choice 取最大概率动作；`policy="stochastic"` 时 STOP、fixation 和 choice 均按各自概率采样。当前模拟仍使用模型中的期望 belief 更新，不额外采样感知噪声。

数据集模拟使用 `scripts/descriptive/bayesian_dynamic_decision/simulate.py`。脚本默认读取 `choice_valid=True` 的合法路径 trial，不使用 train/test split；输出 DataFrame 保持原数据集字段名，只替换模型生成的 fixation 和 choice 相关字段。

## 9. 八路径联合停止—选择模型

`JointCommitmentModel` 沿用上述观测核与 belief 更新，但用同一组八维路径证据决定停止和最终路径。每条路径三个节点的奖励总和为 $R_p\in\{3,\ldots,18\}$。在节点 belief 独立的模型假设下，精确枚举三个节点的六类价值，得到

$$
A_{t,p}=2P(R_p\ge\theta_A\mid b_t)-1\in[-1,1].
$$

一个整数阈值 $\theta_A$ 在数据集内跨 trial、时刻和路径共享；分别拟合 $4,\ldots,18$，按验证集预测损失选择。阈值不通过梯度更新，但给定阈值后，$A_{t,p}$ 对 belief 可微。

新状态 $x_t=[\mu_{t,1:14},u_{t,1:14},\operatorname{onehot}_{15}(s_t),A_{t,1:8}]\in\mathbb R^{51}$。独立的 MLP fixation 网络预测 14 个目标。路径证据有两种模式：

$$
\text{state:}\quad E_t=f(x_t),
$$

$$
\text{increment:}\quad E_0=f_{\mathrm{init}}(x_0),\quad
E_t=E_{t-1}+g([x_{t-1},x_t])-g([x_{t-1},\tilde x_t]).
$$

$\tilde x_t$ 保留本次注视位置，其他 belief 特征取上一步的值，因此没有 belief 变化时增量为零。三个网络均采用 16 个 `tanh` 隐藏单元，增量可正可负。

固定停止边界和温度为 1：

$$
h_t=P(\mathrm{stop}\mid t)=\sigma(\max_pE_{t,p}-1),\qquad
c_{t,p}=P(p\mid\mathrm{stop},t)=\operatorname{softmax}(E_t)_p.
$$

`max` 几乎处处可微；停止和选择损失共同训练八维证据。试次 $i$ 在 $T_i$ 停止且选择 $y_i$ 时，训练目标是

$$
\mathcal L=\mathcal L_{\mathrm{fix}}
-\frac1M\sum_i\left[\sum_{t<T_i}\log(1-h_{i,t})+\log h_{i,T_i}+\log c_{i,T_i,y_i}\right]
+0.01\gamma.
$$

$\mathcal L_{\mathrm{fix}}$ 是注视交叉熵总和除以 $M\bar T_{\mathrm{train}}$。训练使用真实注视历史，padding 不进入损失。模拟先根据 $h_t$ 判断是否停止；若继续且已达 `max_fixations`，则标记截断并输出当前最高概率路径。随机模拟从 $c_t$ 抽取路径，确定性模拟选择最高证据路径。`fit_joint.py` 拟合两个模式，`plot_joint.py` 与旧 DDM 结果比较；模拟主数据集保持原字段，额外的停止状态保存为独立 CSV。

### 可学习期望阈值与 43 维消融

整数阈值网格实验保留为历史结果。新的模式 A 实验让期望阈值与 belief 参数、注视网络和路径证据网络联合优化。由于 $R_p$ 是整数，硬事件 $R_p\ge\theta_A$ 对连续阈值几乎处处没有梯度，因此使用固定宽度为 1 的软接受概率：

$$
A_{t,p}=2\sum_{r=3}^{18}P(R_p=r\mid b_t)\,
\sigma(r-\theta_A)-1,
\qquad \theta_A=4+14\sigma(\alpha).
$$

$\alpha$ 为可学习参数，初始 $\theta_A=11$，一份参数跨 trial、时刻和路径共享。此时 $A$ 表示带有固定 logistic 阈值噪声的接受概率，不再是硬阈值事件的精确概率。对照模型去掉八个 $A_{t,p}$，仅保留原来的 43 维 state feature；两组都采用独立的 `tanh(16)` 注视和路径证据网络、相同停止与选择损失及相同 session 划分。`fit_joint_threshold_ablation.py` 分别拟合两组，`plot_joint_threshold_ablation.py` 比较测试结果和阈值轨迹，使用独立 schema 和结果目录。


## 因果注视记忆与泄漏证据候选（2026-09-30）

`HistoryCommitmentModel` 保留联合模型的观测更新、可学习软接受阈值和完整停止时间似然。在原 51 维输入上加入 14 维已访问标记、14 维累计注视比例以及 1 维 `log(1+已完成注视数)`，共 80 维。累计比例分母为已完成注视数加 1；中心初始观察不计数。节点均值用任务已知的奖励上下界变换为 $(\mu-3.5)/2.5$。所有特征都只依赖当前及过去。

两套独立网络均为 $80\to16\ (\tanh)\to14/8$。当前状态版本 $E_t=U_t$；泄漏版本为

\[
E_0=U_0,\qquad E_t=\rho E_{t-1}+(1-\rho)U_t,\qquad \rho=\sigma(\alpha).
\]

$\alpha$ 初始为 0，与观测和读出参数联合训练。这里的泄漏仅作用于决策证据，belief 没有遗忘；没有显式扩散噪声。仍使用 $h_t=\sigma(\max_p E_{t,p}-1)$ 和 $c_t=\mathrm{softmax}(E_t)$。零长度 trial、padding 和闭环单步计算沿用原有语义。

`make_geometry(scale, layout="bhv")` 使用与当前 BHV 眼动提取一致的水平/垂直末端坐标。新实验显式保存 `config.task.layout="bhv"`；历史结果没有该字段时仍按旧 `tilted` 几何加载，避免无声改变旧模型。任务路径编号和顺序不变。

实验脚本集中于 `scripts/descriptive/bayesian_dynamic_decision/optimization/`。`fit.py` 只加载训练/验证 trial，`analyze.py --freeze` 用验证结果冻结 checkpoint 哈希，之后才允许 `--subset test`。随机闭环模拟使用共同随机数重复十次，真实超过 30 次的序列保留为直方图溢出格，不删除、不把模拟截断当自主停止。先前已看过同一测试集，故本轮不能声称新的独立测试验证。完整流程见 `model_optimization_20260930.md`。


自适应候选增加逐路径保留门控 $\rho_t=\sigma(\alpha+W_g[x_t,E_{t-1}])$，代替固定 $\rho$，更新公式不变。门控是 $88\to8$ 无偏置线性层，初始权重为零。新增参数仅调节旧/新路径证据的混合比例，训练和模拟使用相同递推。这是门控递归模型启发的候选，不是严格 normative 最优策略。四种设置均在三个训练 seed 上比较，不选择表现最好的 seed。

## 观察收益与成本候选

`ObservationValueModel` 在 `planning.py` 中独立实现。立即选择价值是 belief 路径均值加中心化路径偏好；继续观察价值是预测观测后最优决策价值的期望减去正的观察/距离成本。STOP 比较两者，choice 对路径价值做 softmax。支持一层和两层前瞻；两层包括自适应第二目标与提前停止。规划只精确枚举中心六种观测，真实更新仍保留周边视野，因此是有限前瞻近似。第三候选只在眼动 logits 中加入因果历史 MLP 残差。

该模型保留完整停止时间似然和联合优化，既不使用真实终点作为特征，也不增加终点标签权重。旧模型与 checkpoint 不变。详细数学、初值、计算近似和验证选择门槛见 [观察收益模型实验](observation_value_model.md)。

规划模型排除紧邻重复节点，以匹配去重注视事件的定义。`leaky_mask` 对照仅为
原注视记忆模型增加相同的动作 mask，训练和模拟一致；历史 checkpoint 默认为不加 mask。

`PathUtilityModel` 是另一个独立候选：以指数效用下的路径确定性等价奖励减去共享期望决定停止，路径价值通过 softmax 决定选择。风险参数、期望、温度、固定路径偏好、观测参数和因果眼动 MLP 联合优化。它使用满意化假设，不宣称规范最优停止；详见观察收益模型实验文档。

BeliefFilter 现在可通过 `learn_prior=True` 和 `prior_groups` 联合学习分组 categorical 先验。当前候选按树的三层分组，用训练集频数加一伪计数初始化；验证/测试不参与。默认仍为历史固定先验，旧 checkpoint 可加载。回放和模拟统一调用 `initial_prior()`。

路径满意化候选可选 `attention=True`，用两项共享正权重为路径已检查比例和当前注视位置提供注意偏向。停止和选择仍使用同一条路径价值；无自由的全局停止 MLP，也不按重复次数不断增加注意项。


## 顺序与当前状态补充记忆候选（2026-09-30）

`memory.py` 增加 `PosteriorCommitmentModel` 和 `RecurrentCommitmentModel`。前者
向读出加入每个节点前五类 posterior 概率；后者使用单向 16 维 GRU，保留截至
当前的注视顺序。可比较路径引导眼动、现有 leaky 当前状态读出加 GRU 补充，以及
独立 STOP 读出。独立 STOP 为 [当前特征, GRU 状态]→16(tanh)→1，路径仍使用
八维证据 softmax；全部观测、先验和决策参数联合优化。所有变体保持四项 forward
输出和闭环单步接口，padding 不参与 loss；没有真实终点或最终选择输入。

这是验证信息和耦合结构的机制候选，不能直接视为已证实的心理机制。数学、
验证规则和误差诊断见 `docs/sequence_memory_model.md`。

本轮三 seed 测试比较中，独立 STOP 记忆候选的路径与终点准确率略升，眼动下降；
全部合法任务的模拟次数 TV 略差。保留为实验候选，不替换现有基准。具体数值见
[顺序记忆实验](sequence_memory_model.md)。
