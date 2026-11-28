# 固定感知能力下的最优行为试验

本试验学习任务回报，不学习猴子的注视、停止或选择标签。与现有行为拟合分开保存，不修改其参数、结果或图。

## 数据与固定参数

三个条件：Xixi5 No mask、Xixi BHV c=1、c=0.25。使用
`bayesian_dynamic_decision_choice_confirmation_standard/xixi/{no_mask,mask}/path_entropy/fit.joblib`
中的已选中观测参数、先验和记忆保持率。每个条件的来源、SHA256、参数值和TRAIN/VALIDATION trial编号记录在新结果的`config.json`。

只从原TRAIN抽取任务的14个节点奖励，三个条件每次各256条任务，独立有放回抽样；原VALIDATION选策略。TEST不运行。原行为标签不进入训练损失、策略输入或停止条件。

初始中心观察不计为一次节点注视，与已有任务状态0约定一致。最大节点注视次数30。

## 随机观测与belief

原始观测核`K_c(o|v,s)`固定，包含当前注视节点和周边节点的信息。每次环境对14个节点独立采样一个六分类观测。环境可以读取真实奖励生成观测，agent只能读取采样观测更新的belief。

\[
b^-_{t,j}(v)=r_c b_{t-1,j}(v)+(1-r_c)b_{0,j}(v),\qquad
b_{t,j}(v)=\frac{K_c(o_{t,j}|v,s_t)b^-_{t,j}(v)}{\sum_{v'}K_c(o_{t,j}|v',s_t)b^-_{t,j}(v')}.
\]

这里保留了已拟合的遗忘限制。因此是固定感知/记忆假设下的策略优化，不是无记忆限制的理论最优，也不是对当前感知参数正确性的验证。
与旧行为拟合的平均posterior更新不同，这里条件化于实际采样的观测；不可直接用旧模型的teacher-forced准确率衡量改进。

## 决策结构

输入103维：84个节点belief概率（线性缩放为`6*b-1`）、15个上一位置one-hot、3个条件one-hot、1个已使用预算`t/30`。
预算特征只使用已经产生的注视次数，不读取猴子的最终长度。

共享编码器：`103→64(tanh)→32(tanh)`。
三个输出分别为注视14维线性读出、STOP一维线性读出和训练辅助价值一维线性读出。
actor–critic共9264个参数，其中价值输出33个参数只服务训练；环境全为冻结buffer。

\[
\pi_{\rm fix}(j|b,c)=\operatorname{softmax}(f(b,c))_j,
\quad h(b,c)=\sigma(g(b,c)),
\]
\[
P(\text{look }j)=(1-h)\pi_{\rm fix}(j),\qquad P(\text{stop})=h.
\]

终点使用已有共享节点树递推精确计算
\[
q_p(b)=P(R_p=\max_kR_k\mid b),\qquad \hat p=\arg\max_pq_p(b).
\]
使用`PathComparison`的`weak_probability`，不使用并列均分概率，也不对这些概率再归一化。实际奖励并列最优时任意一条都给正确奖励。路径选择无可学习参数。

随机策略用于训练和主要评估。另评估STOP概率≥0.5且注视取argmax的确定性策略；感知噪声仍随机。30次时若仍希望继续，则强制选择并记录截断。强制动作不进入策略梯度。

## 预算目标与训练

只从TRAIN计算三个条件的平均注视次数，作为条件级资源预算：
No mask为2.78592、c1为5.92005、c0.25为6.52746。它们不是逐trial停止标签。

\[
\max_\theta\frac13\sum_cP_\theta(\text{optimal}\mid c),\qquad
E_\theta[T\mid c]\leq B_c.
\]

使用PPO和非负拉格朗日乘子，每个条件一个可调整系数：

\[
\lambda_c\leftarrow\max\{0,\lambda_c+10^{-4}(\bar T_{\mathrm{generated,TRAIN},c}-B_c)\}.
\]

每批策略回报为`correct - lambda_c*T`，乘子更新只使用生成的TRAIN episode长度。
不使用VALIDATION真实长度调整乘子，不使用猴子注视、STOP或choice作为监督。
初始乘子均为0.01，之后随预算偏差调整；这不是固定成本的训练目标。

每次PPO更新先采集三个条件各256个完整episode，再进行4轮minibatch更新。
采用无折扣回报、minibatch1024、Adam学习率0.0003、PPO clip0.2、梯度clip0.5、价值损失0.5×MSE。
熵探索系数从0.002线性减至第400次更新时为0。一次PPO更新不等于原监督拟合的一个epoch。

每25次用固定种子5401/5402验证。预先设定选模规则：三个条件的模拟平均次数都在各自TRAIN预算±10%内时，
选最高的条件等权平均正确率；若无候选达标，则选最大相对偏差最小者并报告未达标。
训练约束是次数上限，双侧选模范围则用于满足平均次数接近猴子的要求。
每10次原子保存权重、优化器、随机流与乘子，支持原状态续训。

选中后用种子6401/6402/6403重新模拟相同VALIDATION任务，报告最优选择率、平均注视次数、奖励regret和截断率。
这是同一任务的新噪声重复，不是独立TEST。真实VALIDATION平均次数只用于报告和绘图。

这是近似约束策略优化，不提供全局最优或每次更新都满足预算的保证。
参考：[PPO](https://arxiv.org/abs/1707.06347)、[约束策略优化框架](https://arxiv.org/abs/1705.10528)。

## 运行与保留结果

后验choice预算版入口为`optimal/budget.py`；任务读取、训练批次和评估共用函数在`optimal/common.py`。
默认输出为`exploration/bayesian_dynamic_decision_optimal_policy/xixi_three_conditions/monkey_mean_budget/`。

```bash
# 分析已保存的预算策略；不更新checkpoint或运行TEST
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/budget.py --device cuda --analyze-only
# 从第1000次的完整训练状态继续到1100次
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/budget.py --device cuda --updates 1100 --resume
# 新实验从随机权重开始，必须使用新目录
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/budget.py --device cuda --updates 1000 --output /tmp/uncertainty_budget_new
```

`selected.pt`保存选中策略、冻结环境和选中乘子；`progress.pt`保存最新权重、优化器、随机流、乘子及最佳权重。
`config.json`记录来源参数、SHA256及划分；`history.json`记录训练；`results.json`和`comparison.csv`仅记录预算策略与真实数据。
`evaluation/`保存随机及确定性策略的模拟序列与终点belief，`figs/`保存学习过程、均值比较和次数分布三组图。

现有预算结果由前期策略权重初始化，预算阶段累计训练1000次，选中第900次。
前期版本已删除；现有checkpoint独立保存全部续训和分析状态，不再加载初始化文件。
新目录从随机权重训练，不承诺复现这一历史初始化的训练轨迹。此次清理未改变保留权重、随机状态或模拟结果。

## 当前验证结果（2026-11-26）

| 条件 | VALIDATION任务数 | 猴子TRAIN预算 | 猴子VALIDATION均值 | 模型平均次数 | 最优选择率 | 选中乘子 |
|---|---:|---:|---:|---:|---:|---:|
| No mask | 448 | 2.786 | 2.754 | 3.057 | 67.49% | 0.12409 |
| c=1 | 702 | 5.920 | 6.083 | 6.075 | 62.77% | 0.07905 |
| c=0.25 | 718 | 6.527 | 6.712 | 6.242 | 60.17% | 0.06995 |

每个任务三seed，共5604个评估episode。三条件与TRAIN预算偏差分别为+9.74%、+2.62%、−4.37%，
均在预设±10%范围内，截断率均为0。这只说明平均预算相近，不代表次数的完整分布与猴子一致。


## 原均值−熵读出的自主agent（2026-11-26）

新增`optimal/mean_entropy.py`，独立schema为
`bayesian-dynamic-decision-optimal-mean-entropy-budget-v1`，输出到同级`mean_entropy_budget/`。
原预算版及行为拟合均保持不变。试验仍使用Xixi No mask/c1/c0.25、相同TRAIN/VALIDATION划分、
相同冻结观测核、先验、记忆保持率和随机观测更新；不是在猴子真实注视序列上重标标签。

行为读出复用`PathEntropyChoiceModel`和`ConfirmationStop`，全部从头初始化、跨三个条件共享：

\[
x_t=[(\mu_{t,1:14}-3.5)/2.5,H_{t,1:14},\mathrm{onehot}_{15}(s_t)],\qquad
\pi_{\mathrm{fix},t}=\operatorname{softmax}(Wx_t+b).
\]

\[
C_{N,t}=\sum_j\pi_{\mathrm{fix},t,j}(1-H_{t,j}),\qquad
C_{P,t}=1-\min_p H^{\mathrm{path}}_{t,p},
\]
\[
h_t=\sigma\left(b_{\mathrm{stop}}+\eta_N(C_{N,t}-.5)+\eta_P(C_{P,t}-.5)\right).
\]

\[
S_{t,p}=\frac{(\mu^{\mathrm{path}}_{t,p}-10.5)/7.5-\lambda_H H^{\mathrm{path}}_{t,p}}{\tau},
\qquad \pi_{\mathrm{choice},t}=\operatorname{softmax}(S_t).
\]

注视616参数、STOP3参数、choice2参数，共621个可学习行为参数，全部float64。
STOP两个系数及choice熵惩罚、温度均为正。节点熵除以log6、路径熵除以log16。
注视与STOP均无隐藏层、时间或条件编号输入；缓存路径最大确定性只用于避免PPO更新中重复卷积。
策略加权节点确定性仍随当前注视权重重新计算，梯度不detach。

训练辅助critic为48→32(tanh)→1，1601参数，与行为读出不共享参数。
它读取43个状态特征、路径确定性、三个条件one-hot及t/30，只估计回报，不能改变动作概率。
训练总参数2222；冻结环境无可学习参数。

每次完整rollout由模型自主生成注视和停止，终点choice取argmax(S)。真实奖励只在环境与损失中使用。
PPO继续优化`correct - lambda_c*T`，注视和STOP没有猴子行为监督。
额外用这批生成的TRAIN终点belief优化两个choice参数：

\[
L_{\mathrm{choice}}=-\frac1M\sum_i\log\sum_{p\in\mathcal P_i^*}
\pi_{\mathrm{choice},i,p},
\]

其中\(\mathcal P_i^*\)是所有真实并列最优路径。此损失不传入观测、注视或STOP；不是使用猴子的实际choice标签。
choice采用Adam lr0.001，每批4次更新、clip5；PPO沿用lr0.0003、4轮、clip0.2、梯度clip0.5。
每个优化器只裁剪自己更新的参数，避免另一个头残留的梯度影响续训。

首轮1000次PPO更新，三条件各256任务。预算、对偶步长、选模规则、验证频率及模拟seed沿用后验预算版。
每10次保存完整进度，每25次验证并保存最佳模型；保存两个优化器及随机流，支持中断恢复。
首轮不继承任何猴子决策权重，也不继承旧预算版的MLP权重；只读取冻结感知参数及原划分。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/mean_entropy.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/mean_entropy.py --device cuda --updates 1000
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/mean_entropy.py --device cuda --updates 1000 --resume
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/mean_entropy.py --device cuda --analyze-only
```

训练完成后保存三seed自主模拟、最优率/次数/奖励损失/截断率、三个预算分析图和旧预算版比较图。
`confidence`在新模拟中是所选路径的均值−熵softmax概率，旧预算版则是包含并列的最优后验概率，不能直接当作同一校准指标。
两个版本同时改变了注视、STOP和choice结构，且初始化/训练历史不同；比较属于整套agent表现，不是仅choice的因果消融。
若没有验证候选进入预定义预算范围，必须报告未达标；不修改预算容差或利用TEST选择模型。


### 原读出agent首轮结果

已完成1000次PPO更新，训练约116秒；在预定义预算范围内选中第575次。
终点choice参数为熵惩罚0.229887、温度0.130455；STOP为bias=-2.112260、
策略加权节点确定性系数6.705803、路径最大确定性系数0.828683。

以下为相同VALIDATION任务、三次新噪声seed（共5604个episode）的随机注视/STOP策略，choice均取argmax：

| 条件 | TRAIN预算 | 原预算agent最优率 | 原读出agent最优率 | 原读出平均次数 | 相对预算偏差 |
|---|---:|---:|---:|---:|---:|
| No mask | 2.786 | 67.49% | 61.38% | 2.508 | -9.97% |
| c=1 | 5.920 | 62.77% | 56.27% | 6.425 | +8.53% |
| c=0.25 | 6.527 | 60.17% | 54.78% | 6.902 | +5.73% |

三条件截断率均0；模型达到预定义平均预算范围，但未提高最优选择率。
末轮1000次的No mask平均次数约2.28，超出预算带下边界，因此不能按末轮较高的mask正确率替换第575次模型。
确定性注视/STOP在c1/c0.25可达到74.93%/77.16%，但平均使用15.08/17.02次，严重超预算，不是相同资源下的改善。
此前预算agent使用过历史预训练且采用不同读出，本轮从头初始化；不将整套结果差异解释为choice单项的因果效应。

已完成263项测试、GPU smoke test、原预算策略固定seed逐字节模拟回归，以及保留文件SHA256核对。
第1000次完整状态与第575次选中权重均保存；独立analyze-only可重新生成图及模拟，不改变训练权重。


### 首轮差距诊断（2026-11-26）

只读诊断入口`optimal/diagnose_mean_entropy.py`，结果位于`mean_entropy_budget/diagnostics/`；
不修改任何训练权重或选中checkpoint，不运行TEST。

在相同模拟终点belief上替换choice规则（均值−熵固定使用已选中的lambda_H=0.229887）：

| 注视/STOP来源 | choice规则 | No mask | c1 | c0.25 |
|---|---|---:|---:|---:|
| 原预算agent | 最优后验 | 67.49% | 62.77% | 60.17% |
| 原预算agent | 均值−熵 | 67.41% | 65.67% | 63.60% |
| 原读出agent（575） | 最优后验 | 59.08% | 52.80% | 50.93% |
| 原读出agent（575） | 均值−熵 | 61.38% | 56.27% | 54.78% |

因此本轮差距主要在注视/STOP产生的终点信息，而不是均值−熵choice本身。
该交换不能继续区分注视和STOP各自贡献，也不能排除训练历史及观测次数差异。
额外在新生成的TRAIN终点上扫描共享熵惩罚[0,1]（步长0.005），按TRAIN最优率选择0.36；
固定VALIDATION终点上的最优率为60.34/56.60/55.06%，未显示仅重调choice即可修复。

选模审计：41个验证时点中只有575和600同时满足三个条件的双侧预算范围。
末轮1000在同一三seed VALIDATION任务上的最优率为59.38/61.59/58.87%，
平均次数为2.266/5.996/6.476。两个mask条件改善，但No mask比TRAIN目标少18.65%，故整套checkpoint被排除。
当前训练的非负乘子只惩罚超预算，选模却同时要求不低于0.9倍预算；训练目标与选模的双侧要求不完全一致。

另外，原行为模型No mask与mask的决策参数分开，本试验却将三个条件的决策参数全部共享；
这是除任务目标以外新增的参数约束。原结构的下一轮应先恢复No mask独立、两个mask条件共享，
并使训练预算约束与既定的双侧选模规则一致；不据本轮结果直接认定原读出结构能力不足。
这些是后续修正建议，本轮诊断未执行新的策略训练或改变模型。

### 分组读出与双侧平均预算修正（2026-11-26）

入口`optimal/mean_entropy_grouped.py`，另存`mean_entropy_grouped_band/`，
schema为`bayesian-dynamic-decision-optimal-mean-entropy-grouped-band-v1`。
保留首轮原读出agent与原预算MLP的权重、模拟和图片。

注视、STOP、choice公式保持上述原读出形式；No mask使用一套独立参数，c1和c0.25共享另一套。
每套621个行为参数，共1242个；每套另有1601个critic参数，训练总参数4444。
条件编号仅用于选择参数组，在组内不进入动作读出；时间仍只进入critic。
choice与PPO分别优化，监督目标仍只是真实最优路径与预算下的任务回报。

令TRAIN猴子平均次数为B_c，预先固定L_c=0.9B_c、U_c=1.1B_c，要求
\[
L_c\leq\mathbb E[N_c]\leq U_c.
\]
使用两个非负乘子，训练回报为
\[
R_i=\mathbf1[\text{选择真实最优路径}]-(\lambda^+_c-\lambda^-_c)N_i.
\]
与策略无关的拉格朗日常数省略。每批只根据生成的TRAIN平均次数更新：
\[
\lambda^+_c\leftarrow\max(0,\lambda^+_c+10^{-4}(\bar N_c-U_c)),
\qquad
\lambda^-_c\leftarrow\max(0,\lambda^-_c+10^{-4}(L_c-\bar N_c)).
\]
初始上界乘子0.01、下界乘子0。有效成本可为负，用于平均次数低于下界时鼓励增加观测；
不是逐trial长度监督，也不强制每个trial达到最小次数。上下界只约束条件平均值，最多30次不变。

从头拟合1000次PPO更新，三个条件各采样256条TRAIN任务，其余学习率、4轮更新、随机seed、
每25次验证、预算±10%选模规则、三seed最终验证模拟均不变。TEST不打开。
双侧约束的有限步优化不保证必然达标；若验证或最终新seed模拟超出预算带，照实记录，
不根据新seed结果重新选epoch。checkpoint保存两组读出、两个优化器、两个乘子和随机流，续训可复现。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/mean_entropy_grouped.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/mean_entropy_grouped.py --device cuda --updates 1000
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/mean_entropy_grouped.py --device cuda --updates 1000 --resume
```

#### 修正版1000次结果

训练完成，GPU训练循环约163秒。41个验证候选均未同时进入三个条件的预算带；
按照原先的回退规则选取最大相对预算偏差最小的第850次，而不是宣称获得达标最优模型。
该时点的选模seed最大预算偏差17.14%；新三seed结果如下：

| 条件 | 上一版共享读出最优率 | 分组＋双侧预算最优率 | 平均次数 | 相对TRAIN预算 |
|---|---:|---:|---:|---:|
| No mask | 61.38% | 65.18% | 3.188 | +14.44% |
| c1 | 56.27% | 61.02% | 6.393 | +7.98% |
| c0.25 | 54.78% | 58.77% | 6.923 | +6.07% |

截断率均0，TEST未打开。最优选择率提高3.79、4.75、3.99个百分点，但No mask超过预算上限，
不能将三条件整体认定为相同预算下的修复，也未超过旧MLP预算agent的67.49/62.77/60.17%。

末100批TRAIN生成的平均次数为3.280/6.472/6.962，No mask本身也高于其上界3.065，
因此未达标不只是换模拟seed造成的波动。No mask上界乘子仍在增加（末轮0.07640），
当前有限步PPO/对偶优化尚未把该条件压回预算带。其他两条件末100批TRAIN平均次数均在带内。
预算检查保存于`budget_audit.json`，结果中分别标记选模与新seed评估的budget_feasible=False。
本轮停在预定1000次，不放宽容差、不重选seed、不更换选模规则；下一步若继续优化，优先处理预算收敛。

训练与分析均正常退出，268项单元测试和GPU smoke通过；上下界乘子、两优化器、随机流恢复测试逐元素一致。
两份旧agent各条件的固定seed回放与已保存缓存逐元素一致，原文件SHA256不变。

### 14节点权重自主agent（2026-11-26）

入口`optimal/node_weights.py`，另存`node_weights_grouped_band/`，
schema为`bayesian-dynamic-decision-optimal-node-weights-grouped-band-v1`。

读取`bayesian_dynamic_decision_choice_confirmation_standard/xixi/{no_mask,mask}/node_weights/fit.joblib`
的观测核、先验和记忆保持率并冻结。No mask/c1/c0.25任务与划分不变，仍随机采样观测后Bayes更新。
不继承猴子模型的行为权重；No mask一套决策参数，c1/c0.25共用另一套，从头初始化。

choice复用`NodePathChoiceModel(weight_scope='node')`：
\[
S_{t,p}=\sum_{j\in p}\left[\alpha_j\frac{\mu_{t,j}-3.5}{2.5}-\lambda_jH^{\mathrm{node}}_{t,j}\right],
\qquad \pi_{t,p}=\operatorname{softmax}(S_t)_p.
\]
14个正价值权重与14个正节点熵惩罚共28参数，softplus约束；初始alpha=2.5、lambda=1。
不加入额外choice温度或路径bias。终点选择argmax；生成的TRAIN终点belief使用包含全部并列最优的choice CE训练。

注视43→14与两项确认STOP不变；STOP仍使用策略加权节点确定性与路径最大确定性。
每组647个行为参数，两组1294个；两个critic共3202个，训练总参数4496。
三条件各256 TRAIN任务、1000次PPO更新、双侧平均预算、两优化器、验证选模、三seed模拟均沿用分组均值−熵版本。
若无预算达标checkpoint，按原回退规则保留预算偏差最小的候选并明确标记未达标；不使用TEST。

这是同时更换choice结构和冻结感知来源的整套agent对比，不能将差异单独归因于choice或观测函数。
先前三份agent结果与所有猴子行为拟合均保留。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/node_weights.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/node_weights.py --device cuda --updates 1000
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/node_weights.py --device cuda --updates 1000 --resume
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimal/node_weights.py --device cuda --analyze-only
```

#### 节点权重agent首轮结果

1000次PPO更新完成，训练循环约163秒。41个验证时点中只有第850次同时满足三条件预算带，
按原规则选中该checkpoint（选模seed最大预算偏差9.77%）。相同VALIDATION任务的三次新seed模拟：

| 条件 | 前一版分组均值−熵 | 节点权重agent最优率 | 平均次数 | 相对TRAIN预算 |
|---|---:|---:|---:|---:|
| No mask | 65.18% | 60.79% | 3.097 | +11.18% |
| c1 | 61.02% | 52.94% | 6.360 | +7.43% |
| c0.25 | 58.77% | 53.90% | 6.979 | +6.92% |

三条件截断率0，TEST未打开。新seed下No mask略高于10%预算上限，因此记录
selection_budget_feasible=True、evaluation_budget_feasible=False；不换seed、不重选checkpoint。
本轮没有提高最优选择率，同时改变了感知来源和choice，不能单独据此否定节点权重结构。

保留第850次权重、第1000次完整优化状态、训练曲线、两种执行策略的模拟、四类结果图和冻结观测函数图。
280项单元测试、GPU smoke及新模型两优化器/双乘子/随机流恢复测试通过；
前三份agent三个条件的固定seed回放逐元素一致，97个受保护旧结果与源权重文件SHA256保持不变。
