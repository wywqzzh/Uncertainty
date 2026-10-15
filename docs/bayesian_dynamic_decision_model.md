# 贝叶斯动态决策模型

## 当前模型

模型由无遗忘 Bayesian belief 更新、注视读出、时间与 belief 调节的停止读出、终点路径选择读出组成。所有观测参数和决策参数联合优化，张量均为 `torch.float64`。

保留 `local`、`linear`、`mlp` 三种注视/选择设置；三种设置使用相同的 STOP 结构。当前保存的最佳结果使用 `linear`，数据集为 `Xixi_mask_bhv-c0.0625_dedup`。

| 设置 | 注视读出 | 路径选择读出 | STOP 读出 |
|---|---|---|---|
| linear | 43→14 线性层 | 43→8 线性层 | 28→16→2 MLP＋时间表 |
| local | 节点级 14 维特征→单个节点 score | 43→8 线性层 | 同上 |
| mlp | 43→16（tanh）→14 | 共享注视 encoder，再 16→8 | 同上，独立 encoder |

## 任务和序列

外部任务节点编号为 1..14，几何索引 0 为中心。八条合法路径及其顺序由 `TaskGeometry.paths` 定义。每条路径包含三个节点，节点奖励取值为 1..6。

$b_t\in\mathbb R^{14\times6}$ 表示完成 $t$ 次节点注视后的 belief；$b_0$ 已包含中心观察。每个 trial 的注视次数 $T_i$ 可以不同，$b_{T_i}$ 用于最终路径选择。padding 不更新 belief，也不进入任何 loss。

当前结果与默认拟合配置使用 `scale=1.0, layout=tilted`。几何配置明确写入 checkpoint，加载和模拟使用同一配置；清理过程保持这一布局。

## 观测核与 belief 更新

令 $d$ 为源位置与目标节点的几何距离，$d_{\max}$ 为任务最大距离：

$$
w(d)=a_{\mathrm{far}}+(1-a_{\mathrm{far}})
\left(1-\frac d{d_{\max}}\right)^\gamma.
$$

观测核的行为观测、列为真实价值：

$$
K_d(o\mid v)=w(d)\left[q_{\mathrm{near}}\mathbf1[o=v]
+(1-q_{\mathrm{near}})C_{ov}\right]+\frac{1-w(d)}6.
$$

$C$ 为固定混淆矩阵，每列和为 1，对角线为 0。先验、混淆矩阵和观测参数初值集中定义在 `scripts/descriptive/bayesian_dynamic_decision/common.py` 的 `BELIEF` 中：

| 参数 | 初值 | 边界 |
|---|---:|---|
| q_near | 0.894173534389064 | [0.2269980568787163, 1] |
| a_far | 0 | [0, 1] |
| gamma | 5.323548782078812 | [0.05, 100] |

拟合变量为 $q_{\mathrm{near}},a_{\mathrm{far}},\log\gamma$，每次优化后投影回边界。

对节点 $j$ 和可能观测 $o$，先计算条件后验：

$$
\widehat b_j^o(v)=\frac{b_j(v)K_j(o\mid v)}{\sum_u b_j(u)K_j(o\mid u)}.
$$

当前实现用真实节点价值对应的观测核加权后验：

$$
b'_j(v)=\sum_o K_j(o\mid V_j^{\mathrm{true}})\widehat b_j^o(v).
$$

这是枚举观测后的期望更新；训练与模拟都不额外采样感知噪声。中心及后续每次注视均使用同一更新规则，并按距离更新全部十四个节点。

## 决策特征与读出

节点均值和归一化熵为：

$$
\mu_{t,j}=\sum_{k=1}^{6}k b_{t,j,k},\qquad
u_{t,j}=-\frac{\sum_k b_{t,j,k}\log b_{t,j,k}}{\log6}.
$$

注视与选择读取 43 维状态：

$$
x_t=[\mu_{t,1:14},\nu_{t,1:14},\operatorname{onehot}_{15}(s_t)].
$$

$s_0=0$，之后 $s_t$ 为刚完成的注视节点。注视 logits 经 softmax 得到十四个目标概率；选择 logits 仅在 $t=T_i$ 取出，经 softmax 得到八条路径的选择概率。

Local 的每个目标节点使用：均值、熵、负几何距离、目标左右侧、是否换侧、三类节点类型、树距离、后代、祖先、同层、左右侧垂直方向，共十四个特征。所有目标共享一组线性权重。

## 时间基线与 belief 调节 STOP

STOP 仅读取 $x_t$ 的前 28 维，不直接读取位置 one-hot：

$$
h_t=\tanh(W_1x_{t,1:28}+c_1),\qquad a_t=W_2h_t.
$$

$W_1\in\mathbb R^{16\times28}$，$W_2\in\mathbb R^{2\times16}$；输出层无 bias，初始化权重为零。STOP encoder 与注视/选择 encoder 独立。

时间 $t$ 是已完成注视次数。为每个训练集时间点建立可学习的 logit 表 $g_0,\ldots,g_{T_{\max,\mathrm{train}}}$，在 trial 间共享。超出训练最大时间时沿用最后一个值。

$$
\begin{aligned}
z_{t,\mathrm{continue}}&=a_{t,\mathrm{continue}},\\
z_{t,\mathrm{stop}}&=a_{t,\mathrm{stop}}+g_t,\\
P(\mathrm{stop}_t)&=\sigma(g_t+a_{t,\mathrm{stop}}-a_{t,\mathrm{continue}}).
\end{aligned}
$$

初始化只使用训练集停止事件数 $d_t=\#\{i:T_i=t\}$ 和风险集大小 $n_t=\#\{i:T_i\ge t\}$：

$$
\widehat h_t=\frac{d_t+0.5}{n_t+1},\qquad
 g_t^{\mathrm{init}}=\log\frac{\widehat h_t}{1-\widehat h_t}.
$$

初始化后时间表继续参与联合优化。它是当前时刻的基线，不是逐步累积的证据。时间项和 belief 调节的共同偏移并不完全可辨识，不单独将时间表解释为心理时间成本。

## 联合 loss 与拟合

设一个 batch 有 $B$ 个 trial，训练集平均注视次数为固定值 $\bar T_{\mathrm{train}}$，注视标签为 $y_{it}$，路径标签为 $c_i$，STOP 概率为 $p_{it}$：

$$
\mathcal L_{\mathrm{fixation}}
=-\frac{\sum_i\sum_{t<T_i}\log P(y_{it}\mid b_{it},s_{it})}
{B\bar T_{\mathrm{train}}},
$$

$$
\mathcal L_{\mathrm{stop}}
=-\frac1B\sum_i\left[\sum_{t<T_i}\log(1-p_{it})+\log p_{iT_i}\right],
\qquad
\mathcal L_{\mathrm{choice}}=-\frac1B\sum_i\log P(c_i\mid b_{iT_i},s_{iT_i}).
$$

非终点标签为 continue，终点标签为 stop；所有有效 state 各贡献一项，不进行类别均衡加权。零次注视 trial 只训练 STOP 和 choice。

$$
\mathcal L=\mathcal L_{\mathrm{fixation}}+\mathcal L_{\mathrm{stop}}
+\mathcal L_{\mathrm{choice}}+0.01\gamma
+0.01\operatorname{mean}_t(g_{t+2}-2g_{t+1}+g_t)^2.
$$

时间表不足三个元素时平滑项为零。没有 margin surrogate 或额外终点 loss。

只读取 `choice_valid=True` 的合法路径 trial。按排序后的 session 划分约 70%/15%/15%，不随机拆分同一 session。默认 seed 1234、Adam 学习率 0.001、batch 128、最多 1500 epoch、patience 100、梯度裁剪 5、相对改善阈值 $10^{-6}$。

验证选择分数为 fixation 每事件 NLL＋STOP 每 trial NLL＋choice 每 trial NLL，不含正则。只根据验证集选 epoch，之后评估测试集。每次拟合从初值开始，不依赖旧实验 checkpoint。

## 结果、模拟和分析

唯一 schema 为 `bayesian-dynamic-decision-time-belief-v1`。当前 linear 结果在 `exploration/bayesian_dynamic_decision/`；未来 local/MLP 拟合默认使用各自独立目录，避免覆盖 linear。拟合文件为 `data/<dataset>/<dataset>_seed-1234.joblib`。

`simulate_trial()` 从中心观察开始，只依据任务节点价值、模型 belief 和生成历史执行任务。`deterministic` 对三个决策取最大概率，`stochastic` 对三个决策按概率采样。达到 `max_fixations` 后强制选择路径。随机过程通过 seed 控制。

数据集模拟默认对所有 `choice_valid=True` 的 trial 执行，使用相同任务设置，输出保留原始字段，仅替换生成的注视和选择字段。机制统计在每个数据集内配对真实与模拟 trial；注视次数比例是该次数的 trial 数除以该来源总 trial 数。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/compare_readouts.py
```

完整入口依次执行拟合、单模型绘图、随机模拟和机制分析。`--smoke-test` 只做小规模拟合且不保存结果；多个数据集可通过 `--datasets` 和 `--max-workers` 并行拟合。综合绘图跳过尚未拟合的设置和数据集。
