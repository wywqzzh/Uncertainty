# 贝叶斯动态决策模型

## 当前模型

模型由无遗忘 Bayesian belief 更新、注视读出、时间与 belief 调节的停止读出、终点路径选择读出组成。所有观测参数和决策参数联合优化，张量均为 `torch.float64`。

保留 `local`、`linear`、`mlp` 三种注视/选择设置；三种设置使用相同的 STOP 结构。当前保存的最佳结果使用 `linear`，数据集为 `Xixi_mask_bhv-c0.0625_dedup`。

| 设置 | 注视读出 | 路径选择读出 | STOP 读出 |
|---|---|---|---|
| linear | 43→14 线性层 | 43→8 线性层 | 28→16→2 MLP＋时间表 |
| local | 节点级 14 维特征→单个节点 score | 43→8 线性层 | 同上 |
| mlp | 43→16（tanh）→14 | 共享注视 encoder，再 16→8 | 同上，独立 encoder |

### 独立节点 choice 实验

`model.choice_readout="shared"`（默认）沿用表中的路径选择方式。`node_mlp` 改为与 STOP 相同的 belief 读出结构，独立使用14个节点均值与14个归一化熵：

$$
h^c_t=\tanh(W^c_1x_{t,1:28}+b^c_1),\qquad
\ell^c_t=W^c_2h^c_t,\qquad
P(y=p\mid b_t)=\operatorname{softmax}(\ell^c_t)_p.
$$

$W^c_1\in\mathbb R^{16\times28}$，$W^c_2\in\mathbb R^{8\times16}$。与 STOP 一样，输出层无 bias、权重初始化为零；两套网络不共享参数。Choice 不使用位置 one-hot、时间基线或路径特征。训练只计算终点 $t=T_i$ 的 choice 网络，模拟则在当前状态计算；零次注视时使用 $b_0$。注视与 STOP 的结构、联合 loss、观测参数边界及训练设置保持不变，所有参数仍联合优化。

在 `fit.py` / `run.py` 使用 `--choice-readout node_mlp`；默认输出到原 readout 目录加 `_choice_node_mlp` 的独立目录。配置保存 choice 类型；旧 checkpoint 缺少此字段时仍使用 `shared`。旧基准保留，不能把同一结果目录中的不同 choice 类型静默混用。

`node_linear` 则直接使用同样的28个特征：

$$
\ell^c_t=W^c x_{t,1:28},\qquad W^c\in\mathbb R^{8\times28}.
$$

该层有224个权重，无隐藏层、无输出 bias，权重同样从零初始化，不读取位置或时间。使用 `--choice-readout node_linear`，结果保存到独立的 `_choice_node_linear` 目录。其余结构、loss 和拟合设置保持不变，所有参数仍联合优化。

### 注视与选择读出的分阶段搜索

新实验通过 `model.decision_readouts={"fixation": {...}, "choice": {...}}` 分别配置两套独立读出，代码位于 `scripts/descriptive/bayesian_dynamic_decision/readout_search/`，结果统一写入 `exploration/bayesian_dynamic_decision_readout_search/`。未设置此字段时，原有 `readout`、`choice_readout` 与旧 checkpoint 的结构保持可加载。

记 $z=[\mu_{1:14},\nu_{1:14}]\in\mathbb R^{28}$，$p=\operatorname{onehot}_{15}(s)$，$x=[z,p]$。所有注视候选输入 $x$、输出14个节点 logits；所有选择候选仅输入 $z$、输出8条路径 logits。选择不读取位置或时间；两者与 STOP 均不共享参数。STOP 始终保持独立28→16（tanh）→2和时间基线，即使注视或选择隐藏层宽度为32。观测核、无遗忘 belief、任务几何、联合 loss 和参数边界不变，所有观测与决策参数始终联合训练。

| 注视候选 | 结构 |
|---|---|
| E0 | 43→14线性，含输出 bias |
| E1 / E2 / E3 | 43→8 / 16 / 32（tanh）→14 |
| E4 | 43→16（SiLU）→14 |
| E5 | 43→14线性＋43→16（tanh）→14残差 |
| E6 | belief 28→16（tanh）→14＋位置15→14线性 |
| E7 | 43→14线性＋rank 4的 belief×位置交互 |
| E8 | 85→14的逐节点二次特征线性读出 |

| 选择候选 | 结构 |
|---|---|
| C0 / C1 | 28→8线性；C0无输出 bias，C1含输出 bias |
| C2 / C3 / C4 | 28→8 / 16 / 32（tanh）→8 |
| C5 | 28→16（SiLU）→8 |
| C6 | 28→8线性＋28→16（tanh）→8残差 |
| C7 | 70→8的逐节点二次特征线性读出 |
| C8 | 均值14→8（tanh）、熵14→8（tanh），拼接16→8 |
| C9 | 均值14→16（tanh）×熵14→16（sigmoid），16→8 |

除 C1 外，所有选择候选均无输出 bias；隐藏层保留 bias。E0–E8均含一个输出 bias，E5的残差输出、E6的位置支路及 E7的交互支路不另加 bias。E7的精确形式为

$$
\ell^e=Wx+b+U\big[(Vz)\odot(Sp)\big],\qquad
V\in\mathbb R^{4\times28},\ S\in\mathbb R^{4\times15},\ U\in\mathbb R^{14\times4}.
$$

$V,S,U$ 均无 bias；$U$ 从零初始化，$V,S$ 随机初始化，避免乘积支路所有因子同时为零而无法学习。E5/C6的非线性残差输出同样从零初始化，初始输出等于其线性支路。所有直接进入选择 logits 的线性输出层权重和 bias 从零初始化；隐藏层仍随机初始化，因此第一步隐藏层梯度可以为零，随后可随输出层更新而学习。

E8/C7按节点顺序拼接以下5维特征，得到70维；E8再在末尾拼接15维位置 one-hot，得到85维：

$$
q_j=[\mu_j,\nu_j,(\mu_j/6)^2,\nu_j^2,(\mu_j/6)\nu_j],\qquad
q=[q_1,\ldots,q_{14}].
$$

搜索固定数据与 session 划分，仅使用 TRAIN 训练、VALIDATION 的 fixation NLL/事件＋stopping-time NLL/trial＋choice NLL/trial 选优，搜索阶段不评估 TEST。先用 seed 1234 运行 E0+C0、E1–E8+C0、E0+C1–C9，共18组，每组最多500 epoch、patience 100。按验证分数分别从非基准 E1–E8 与 C1–C9 取前2个候选，交叉4组，仍用500 epoch、patience 100。之后将 E0+C0 基准和两个入围组合分别用2345、3456、4567三个新 seed 从随机初始化联合训练，共9次，每次最多1500 epoch、patience 100；结构确定后才执行最终 TEST 评估。该 TEST 曾在历史实验中查看，最终比较为探索性结果，不能视为未受查看影响的确认性检验。

单次训练入口为 `readout_search/train.py --config CONFIG --output OUTPUT --device cuda`；默认从同名 `.resume.pt` 恢复最后一次训练状态，包括模型、Adam、NumPy/PyTorch随机状态及验证选优记录，继续增加 epoch 上限无需重新开始。普通 joblib 保存验证选出的最佳模型；`--fresh` 明确从初始化重训。搜索配置、日志和结果均保存在新实验目录，不覆盖原 linear 或独立 choice 基准。

完整调度为 `readout_search/run.py --stage all --workers 3 --device cuda`；`--stage screen/cross/replicate/finalize` 可分阶段执行。`protocol.json` 记录数据指纹、session划分与搜索预算，`selection.json` 仅按验证分数记录交叉与最终入围结构。`readout_search/analyze.py` 读取这些记录和已有候选 joblib，输出 `summary.csv`、初筛验证分数与三类准确率图、18＋4个候选的学习曲线，以及已有最终 TEST 指标的逐seed/汇总CSV和图；不会主动计算 TEST。新seed的误差线为seed间样本标准差（`ddof=1`），并非置信区间；seed 1234在独立 discovery 列展示，保留其500 epoch预算。没有最终入围结果时仍可绘制当前初筛。

可选 `--cpu-workers 15` 在GPU池之外添加单线程CPU拟合，默认关闭；新seed任务按seed后架构排列，在3个GPU worker与足够CPU worker时，同一seed的三种架构使用同一设备。`all/finalize` 在汇总后调用 `readout_search/simulate.py`，对三种冻结架构×三个新seed模型各进行5次完整数据模拟，默认12个CPU worker、最多30次注视；与测试指标的汇总和结构选择分开保存。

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

### 参数量与信息准则诊断

搜索分析增加 information_criteria_by_seed.csv、information_criteria_summary.csv 和参数量—预测表现图。参数量按所有可学习标量统计，包括3个观测参数、注视读出、独立STOP网络、全部时间基线参数和choice读出；固定混淆矩阵、prior、几何buffer及逐trial的belief不计入。当前Xixi c0.0625中，E0_C0有1361个参数，E3_C7有2951个，E3_C6有3207个。

令训练集有 \(n\) 条完整trial。完整条件行为对数似然为

$$
\ell_{\mathrm{train}}=
\sum_i\left[
\sum_{t<T_i}\log P(f_{i,t+1}\mid b_{it},s_{it},\mathrm{continue})
+\sum_{t<T_i}\log(1-h_{it})+\log h_{iT_i}
+\log P(c_i\mid b_{iT_i})
\right].
$$

因此直接相加已保存的训练集fixation NLL、完整stopping-time NLL和choice NLL即可恢复 \(-\ell_{\mathrm{train}}\)。不加入正则，不用fixation归一化，也不使用验证集或测试集来计算信息准则。样本单位假设为条件独立的trial序列，\(n\) 使用训练trial数，不能把同一trial内的state当成独立样本。

$$
\mathrm{AIC}^{*}=-2\ell_{\mathrm{train}}+2k_{\mathrm{nom}},
\qquad
\mathrm{BIC}^{*}=-2\ell_{\mathrm{train}}+k_{\mathrm{nom}}\log n.
$$

文件中分别命名为 aic_checkpoint_nominal 和 bic_checkpoint_nominal。星号表示描述性参考：现有训练目标有注视加权、正则和验证早停，并非未加权完整似然的MLE；softmax平移、one-hot与bias冗余、神经网络奇异性也使标量数量不等于可辨识或有效自由度。因此这些值不作为严格AIC/BIC、Bayes factor或模型后验概率。条件与限制参见[R官方AIC文档](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/AIC.html)及[Watanabe, 2013](https://jmlr.org/papers/v14/watanabe13a.html)。

每个seed和训练预算分别比较；多seed仅汇总均值与seed间SD，不将seed当作新增trial或后验抽样。Pareto标记表示同seed、同预算的已保存模型中，不存在参数量和验证选择分数均不更高、且至少一项更低的其他模型。原有验证选模标准保持不变，预测表现和模拟分布仍单独报告。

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

机制分析还保存每个实际 state 的证据轨迹，含中心观察后的 $t=0$ 与终点 $t=T$，不含 padding。对路径 $p$，定义 $\mu_{t,p}=\sum_{j\in p}\sum_v v b_{t,j}(v)$，相对证据为 $E_{t,p}=\mu_{t,p}-\max_{q\ne p}\mu_{t,q}$；它是价值优势，不是正确概率或 DDM 累积器。信息获取量为 $I_t=(H_0-H_t)/(14\log6)$，其中 $H_t=-\sum_{j,v}b_{t,j}(v)\log b_{t,j}(v)$；单步增量为 $I_t-I_{t-1}$，在 $t=0$ 未定义。STOP log-odds 精确拆为时间项 $g_t$ 与 belief 项 $u_t=a_{\mathrm{stop}}(b_t)-a_{\mathrm{continue}}(b_t)$。

机制比较统一分为 `mechanism_comparison/observable/all/` 和 `mechanism_comparison/model_based/all/`。两部分对齐相同合法 trial，只保存全部配对有效 trial 的 all 结果，包含训练数据，属于描述性比较。

模型侧保存逐 state 的 `trajectories.csv`、按 t 和 t−T 汇总的 `trajectory_summary.csv`、同时间点停止/继续比较的 `stop_diagnostics.csv`、运行口径 `metadata.csv` 及 joblib 合集。保留四张图：`1_belief_dynamics.png`（累计与单步熵变化）、`2_relative_path_value.png`（所选路径相对后验价值）、`3_stop_decomposition.png`（时间项与 belief 项）、`4_conditional_stop_diagnostics.png`（同一 t 下停止组与继续组的 belief 均值及 AUC）。条件诊断排除两类历史中 t≥max_fixations 的状态，AUC 不跨时间点合并。默认 session bootstrap 1000 次、seed 1234；图中显示有效 trial 数，n<20 不显示估计，AUC 要求两组分别达到此人数。真实 belief 也由模型推断，所选路径仅作事后对齐；汇总曲线不等于个体 DDM 累积。完整定义、目录与清理范围见[机制比较](mechanism_comparison.md)。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/compare_readouts.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/compute.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot.py
```

完整入口依次执行拟合、单模型绘图、随机模拟和机制分析。`--smoke-test` 只做小规模拟合且不保存结果；多个数据集可通过 `--datasets` 和 `--max-workers` 并行拟合。综合绘图跳过尚未拟合的设置和数据集。

完整入口还运行不依赖 belief 的客观行为比较，只保存全部有效 trial 的描述性结果。主图精简为停止、搜索、选择三张，保留完整注视次数分布、完整路径奖励条件下的停止率、奖励引导的下钻/换侧、真实收益差与最优选择率，以及全程左右注视—选择耦合。定义、共同支持标准化、上限删失和运行命令见[可观察行为比较](observable_behavior_metrics.md)；输出在 `mechanism_comparison/observable/all/`。这些计算不修改或重拟合模型。
