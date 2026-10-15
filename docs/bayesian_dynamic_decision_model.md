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

各节点的奖励以相互独立的类别分布表示，并从相同的固定先验 $\pi$ 出发。均匀先验 $\pi_k=1/6$ 表示对各奖励类别没有先验偏好。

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

每个试次从中心位置开始。首先以固定先验作为初始 belief，并通过中心位置的观测得到初始状态 $b_0$。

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

### 5.1 独立状态读出

模型在每个 belief state 上单独预测继续探索还是停止探索。令 $z_t\in\{\mathrm{continue},\mathrm{stop}\}$，停止概率由二分类 softmax 给出：

$$
P(Z_t=z)=
\frac{\exp a_{t,z}}{\sum_{z'}\exp a_{t,z'}}.
$$

默认 STOP 只读取当前 belief 的 28 维摘要，不直接读取当前注视位置：

$$
x_t^{\mathrm{stop}}=[\mu_{t,1:14},u_{t,1:14}]\in\mathbb R^{28}.
$$

Local 与 Linear 使用独立线性层 $a_t=W_sx_t^{\mathrm{stop}}+c_s$，其中 $W_s\in\mathbb R^{2\times28}$。MLP 使用独立于注视和路径选择读出的隐藏层：

$$
h_t^{\mathrm{stop}}=\tanh(W_sx_t^{\mathrm{stop}}+c_s),\qquad
a_t=W_zh_t^{\mathrm{stop}}+c_z.
$$

STOP 是全局状态决策，不作为第 15 个注视目标，也不使用 Local 的目标节点 bias 特征。

训练和单步模拟使用同一个 STOP 输入；固定 belief 时，改变当前注视位置不会改变 STOP 概率。位置仍通过观测核影响 belief。可选 PathInformation 不进入此 28 维 STOP 输入。新配置记录 `model.stop_input: belief`，结果 schema 为 `bayesian-dynamic-decision-belief-stop-v1`；缺少该字段的历史 checkpoint 按原来的 43 维 state 输入恢复，仅用于历史结果对照。

开启 `model.path_features` 时，STOP 改用第 6.3 节的 16 维路径摘要。

### 5.2 时间基线与 belief 调节

`model.stop_mode` 可选 `independent`（默认）、`time_only` 和 `time_belief`。后两种采用离散时间 hazard：

$$
h_{it}=P(T_i=t\mid T_i\ge t,b_{it})
=\sigma\bigl(g_t+f_\theta(x_{it}^{\mathrm{stop}})\bigr).
$$

$t$ 是已完成的节点注视次数，中心观察之后为 $t=0$，训练回放和模拟采用相同索引。它不是实际毫秒时间，也不使用 trial 的未知最终长度。`time_only` 固定 $f=0$；`time_belief` 使用独立 `28→16→2` 网络（隐藏层 `tanh`），取 stop 与 continue 两个输出之差作为 $f$。输出层无 bias 且权重初始化为零。开启路径特征时输入改为 16 维；当前位置 one-hot 和 VOI/IG 不进入时间型 STOP。

$g_t$ 为逐时间点的可学习 logit 表，初始化仅使用训练集的事件数 $d_t=\#\{i:T_i=t\}$ 和风险集大小 $n_t=\#\{i:T_i\ge t\}$：

$$
\hat h_t=\frac{d_t+0.5}{n_t+1},\qquad
g_t^{\mathrm{init}}=\log\frac{\hat h_t}{1-\hat h_t}.
$$

表覆盖 $0,\ldots,T_{\max,\mathrm{train}}$；超过该范围时沿用最后一个 logit。加入固定系数的平滑项

$$
\mathcal R_g=0.01\operatorname{mean}_t(g_{t+2}-2g_{t+1}+g_t)^2.
$$

基线和 belief 调节均不要求单调。所有观测、注视、选择和 STOP 参数仍联合训练。`time_only` 用于检验时间分布本身能解释多少；只有额外改善留出集 likelihood 才支持 belief 的增量预测价值。$g$ 与 $f$ 的共同偏移并不完全可辨识，因此不能单独将拟合的 $g$ 解释为被试的心理时间成本。

---

## 6. 路径选择阶段

探索结束后，模型预测 8 条合法路径的选择概率。默认输入包含最终 belief 和最终注视位置；开启路径特征后只读取最终 belief 的路径摘要。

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

### 6.3 可选路径特征：STOP 与 choice

`CategoricalModel(path_features=True)` 同时将 STOP 和 choice 的输入改为 16 维路径特征。路径顺序沿用 `TaskGeometry.paths`。对于路径 $p$，在现有节点 belief 独立的假设下计算路径总奖励的均值和后验方差：

$$
\mu_{t,p}^{\mathrm{path}}=\sum_{j\in p}\mu_{t,j},\qquad
v_{t,p}^{\mathrm{path}}=\sum_{j\in p}\left[\sum_{k=1}^6v_k^2b_{t,j}(k)-\mu_{t,j}^2\right].
$$

$$
x_t^{\mathrm{path}}=[\mu_{t,1:8}^{\mathrm{path}},v_{t,1:8}^{\mathrm{path}}]\in\mathbb R^{16}.
$$

方差直接从完整 belief 计算，不能由节点熵恢复。该计算可微，按 batch、时间和路径统一向量化，不采样。

Local 与 Linear 分别使用独立的 `16→2` STOP 层和 `16→8` choice 层；MLP 为两者分别使用独立的 `16→hidden_size→输出` 网络，隐藏层为 `tanh`。fixation 保持原来的节点特征、位置输入和读出结构。路径摘要不含位置 one-hot，也不含 VOI/IG；它与可选 `PathInformation` 是不同功能。

配置项 `model.path_features` 默认 `false`，旧 checkpoint 缺少该字段时也按关闭恢复：STOP 保持原输入，choice 保持 43 维状态输入，MLP 的 choice 继续共享 fixation encoder。CLI 使用 `--path-features` 开启，`--no-path-features` 关闭：

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit.py \
  --readout linear --datasets Xixi_mask_bhv-c0.0625_dedup \
  --path-features --device cuda --smoke-test
```

开启选项不改变 loss，观测参数与所有决策参数仍联合训练。

训练计时脚本默认复用 Xixi c0.0625、$\alpha=0.7$ 的已保存配置与划分：训练集 3357 个 trial，验证集 791 个 trial。每组先热身 3 轮，再计时 10 轮，比较路径特征开关以及同一 GPU 上 1／3 个拟合并行。计时包含每轮训练及 train/validation 评估，不评估 test，也不保存正式 checkpoint：

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/benchmark.py --device cuda
```

结果写入 `exploration/bayesian_dynamic_decision_path_timing/` 下的 `summary.csv`、`epochs.csv` 和 `benchmark.json`。报告按 659 轮和 1500 轮估算完整耗时；659 轮仅参考旧模型的早停轮数，不保证新模型同样早停，1500 轮为完整训练上限。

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

停止决策分别平均 continue 和 stop 的负对数似然，再使用可配置权重 $\alpha$ 加权。记 continue 状态集合为
$\mathcal C=\{(i,t):t<T_i\}$，terminal stop 状态集合为
$\mathcal S=\{(i,T_i):i=1,\ldots,B\}$：

$$
\mathcal L_{\mathrm{stop}}
=
\alpha
\left[
-\frac{1}{|\mathcal C|}
\sum_{(i,t)\in\mathcal C}
\log P(Z_{it}=\mathrm{continue})
\right]
+
(1-\alpha)
\left[
-\frac1B
\sum_{i=1}^B
\log P(Z_{iT_i}=\mathrm{stop})
\right].
$$

`training.stop_continue_weight` 设置 $\alpha$，stop 的权重为 $1-\alpha$。默认 $\alpha=0.5$，沿用原来的类别均衡目标；$\alpha=0.7,0.8,0.9$ 提高 continue 的权重。padding 不进入损失；没有 continue 状态时其损失项为零。该加权目标一般不是完整停止时刻 likelihood，生成概率需要通过随机模拟检验。

验证集的 `weighted_stop_nll_mean` 使用同一个 $\alpha$，最佳 epoch 根据 fixation NLL、weighted STOP NLL 和 choice NLL 之和选择。`balanced_stop_nll_mean` 与各类准确率继续保留用于统一比较。旧 checkpoint 缺少该配置时使用 $\alpha=0.5$。

时间型 STOP 改用完整停止时刻 likelihood，不使用 $\alpha$：

$$
\mathcal L_{\mathrm{stop}}^{\mathrm{time}}
=-\frac1B\sum_{i=1}^{B}\left[
\sum_{t=0}^{T_i-1}\log(1-h_{it})+\log h_{iT_i}\right].
$$

零次注视 trial 仅贡献 $-\log h_{i0}$，padding 不进入损失。总目标采用该 STOP 项并加上 $\mathcal R_g$，其余系数不变。验证选择分数为 fixation 每事件 NLL、STOP 每 trial NLL 和 choice 每 trial NLL 之和；指标 `stopping_time_nll_mean` 表示中间一项。模型只根据验证集选择 epoch，最后评估测试集。

`time_stop/run.py` 复用 node-belief linear 基准的配置和 session 划分，从头并行拟合 `time_only` 与 `time_belief`。注视和 choice 保持 linear，STOP 调节使用上述独立小 MLP；路径特征关闭。脚本随后执行 stochastic 模拟（最多 30 次注视）和单模型机制分析，结果分别保存在 `exploration/bayesian_dynamic_decision_time_stop/time_only/` 与 `time_belief/`。`time_stop/compare.py` 对比测试集准确率、完整停止时刻 NLL、hazard 校准及全部/测试 trial 的生成分布；不使用测试分布调参。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/time_stop/run.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/time_stop/compare.py
```

### 7.3 路径选择损失

最终路径选择的负对数似然为

$$
\mathcal L_{\mathrm{choice}}
=
-\frac1B
\sum_i
\log P(Y_i=c_i).
$$

各试次的选择概率由对应的终点 choice 输入决定；开启路径特征时不直接使用最终注视位置。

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
\lambda_c\mathcal L_{\mathrm{choice}}
+
\lambda_\gamma\gamma
}.
$$

其中 $\lambda_s=1.0$、$\lambda_c=0.3$、$\lambda_\gamma=0.01$，分别控制停止损失、选择损失与正则强度。

当前 linear 基准及 STOP 权重实验使用干净 CE 设置：$\lambda_s=\lambda_c=1$，fixation surrogate 系数为零，$\lambda_\gamma=0.01$。`fit.py --reference-fit` 复用基准 checkpoint 的配置与 session 划分，但从相同 seed 初始化重新联合拟合全部参数；它不加载基准的已拟合权重。`--stop-continue-weight` 只修改 $\alpha$。

新拟合固定使用 belief-only STOP，包括通过 `--reference-fit` 复用旧配置时。`stop_weight/run.py` 默认依次运行 $\alpha=0.70,0.74,0.78,0.82,0.86,0.90$，GPU 最多同时拟合三个模型，保存到 `exploration/bayesian_dynamic_decision_belief_stop/alpha-<alpha>/`。每次拟合后进行 stochastic 模拟（最多 30 次注视）、单模型绘图和机制对比；所有设置的测试指标与分布距离均报告，不根据测试集选择 $\alpha$。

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

其中，$\Theta_o$ 表示观测参数的允许范围；先验 $\pi$、混淆矩阵 $C$ 以及任务几何结构均保持固定。
---

## 8. 闭环模拟

拟合后的模型可以作为完整 agent 执行单个 trial。给定 14 个节点的真实值，模型从中心观察后的初始 belief 开始，在每个 belief state 上先用 STOP readout 判断继续或停止；若继续，则用 fixation readout 选择下一眼并通过同一 Bayesian belief 更新规则更新 belief；若停止或达到 `max_fixations`，则用 choice readout 选择最终路径。

包内接口为：

```python
model, geometry, result = load_fitted_model(path, device="cpu")
sim = simulate_trial(model, node_values, geometry, max_fixations=8, policy="deterministic")
```

`policy="deterministic"` 时 STOP、fixation 和 choice 均取最大概率动作；`policy="stochastic"` 时三者均按 softmax 概率采样。当前模拟仍使用模型中的期望 belief 更新，不额外采样感知噪声。

数据集模拟使用 `scripts/descriptive/bayesian_dynamic_decision/simulate.py`。脚本默认读取 `choice_valid=True` 的合法路径 trial，不使用 train/test split；输出 DataFrame 保持原数据集字段名，只替换模型生成的 fixation 和 choice 相关字段。

数据集模拟脚本默认使用 `--policy stochastic`。当前机制对比默认读取 `simulations/stochastic_maxfix-30_seed-1234/` 中的数据，最大注视次数为 30，随机种子为 1234；确定性策略仍可通过 `--policy deterministic` 指定。

## 任务几何配置

mask/BHV 数据使用 `task.layout="bhv"`，与眼动提取共用水平／垂直叶节点坐标。其他数据沿用 `tilted` 布局。拟合配置保存布局；回放、绘图和模拟使用 checkpoint 中的配置。旧 checkpoint 未指定布局时沿用 `tilted`，不改变旧参数对应的观测距离。自由探索时长由被试决定，contrast 越低图像越不清晰。
