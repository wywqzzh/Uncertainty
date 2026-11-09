# 最强路径证据与联合停止—选择

这是独立候选 `PathSatisficingModel`，保留非DDM基准、F8-8、A/B/C及路径最优置信阈值模型和结果。不包含额外扩散过程或时间项。

## 机制

节点belief与43→14线性注视读出保持不变。路径由三个节点组成，奖励为3–18。三个六分类belief卷积得到精确的16类路径奖励分布：

\[
D_{t,p}(r)=\sum_{a+b+c=r}b_{t,i}(a)b_{t,j}(b)b_{t,k}(c).
\]

路径之间共享节点，但这里仅计算各自的边缘奖励分布，没有把八条路径当成独立随机变量。

理想可接受概率为 \(P(R_p\ge A\mid b_t)\)。由于离散奖励的硬阈值对连续参数A不可微，本版明确使用固定宽度的软判断：

\[
q_{t,p}=\sum_{r=3}^{18}D_{t,p}(r)\sigma((r-A)/\delta),\qquad \delta=0.5.
\]

奖励PMF是精确的；q是软奖励标准的期望，不能称为硬事件的精确概率。A取3–18，由sigmoid参数化，初始10.5。δ不学习，不向概率Z添加高斯噪声。

路径证据直接取软可接受程度的对数优势：

\[
E_{t,p}=\log q_{t,p}-\log(1-q_{t,p}).
\]

计算q及1-q分别对sigmoid(margin)和sigmoid(-margin)积分，避免接近1时相减损失精度。不再计算路径接受概率a或候选路径权重pi。STOP和choice均不读取当前或上一注视位置；位置one-hot仅用于原43→14注视读出。

最大路径证据决定停止概率：

\[
h_t=\sigma\left(\frac{\max_p E_{t,p}-B}{\tau_s}\right).
\]

B是跨trial、路径及contrast共享的可学习边界，直接在对数优势空间拟合，不要求为正。初始B=log(4)，对应q=0.8。τ_s为softplus参数化的正STOP温度，初始1。使用真实max，不使用smooth max；STOP梯度传向最高证据路径，并列最大时由amax平均分配。

同一组路径证据决定停止后的条件选择概率：

\[
c_{t,p}=\operatorname{softmax}_p(E_{t,p}/\tau_c).
\]

\[
P(\mathrm{stop},p\mid H_t)=h_tc_{t,p},\qquad
P(\mathrm{continue}\mid H_t)=1-h_t.
\]

τ_c为独立的正choice温度，softplus参数化，初始1。继续和八个停止—选择事件严格归一化。不假设八条相关路径的奖励事件独立。这里的c是行为选择概率，不是路径成为全局最优的后验概率。

STOP logits为[0, (max(E)-B)/τ_s]，choice logits为E/τ_c，继承四项forward和现有模拟接口。随机模拟按h决定停止，停止后按c采样路径；确定性模拟在h≥0.5时停止并选argmax(E)。达到max_fixations仍沿用原接口的强制选择和截断标记。

历史信息由belief递归更新保留，不再额外累加q或E。该模型没有显式Brownian扩散过程，不称为DDM；软STOP也不等于确定性的首次越界规则。max只用于停止读出，choice损失通过softmax训练八个路径分数。

## 参数与loss

A、B、τ_s、τ_c共四个决策标量，在同一被试的所有trial、路径及contrast间共享。保持各contrast独立的gamma，其余感知参数、注视读出及可选遗忘率共享学习。此次简化的是决策机制，参数量与旧候选混合版本相同。

当八条路径的奖励都已经完全确定时，停止概率可以写成
\(\sigma((\max_p R_p-[A+\delta B])/(\delta\tau_s))\)。
因此A与B此时只通过组合起作用，不能把两者的点估计解释为已经分别识别出的心理参数；需同时报告这个有效奖励判据。

单条件无遗忘623、有遗忘624参数；五条件联合有遗忘628参数。没有独立STOP或choice神经网络。浮点精度float64。

总loss保持：

\[
\mathcal L=-\frac{\sum_{i,t<T_i}\log P(f_{i,t+1}\mid H_{i,t})}{M\bar T_{\rm TRAIN}}
-\frac1M\sum_i\left[\sum_{t<T_i}\log(1-h_{i,t})+\log h_{i,T_i}+\log c_{i,T_i,y_i}\right]
+0.01\operatorname{mean}(\gamma).
\]

终点STOP与choice项之和等于 \(-\log(h_Tc_{T,y})\)。保留完整停止时刻似然，不添加类别平衡、margin或时间规则。padding不计算路径读出或loss；零注视trial仍计算初始STOP与choice。

## 拟合与结果隔离

Xixi5、c1、c0.25、c0.125、c0.0625五条件联合拟合，沿用原seed1234及合法trial的70/15/15随机划分。全部参数从头初始化，不加载旧模型权重。batch128/条件、五条件等权、Adam学习率0.001、clip5，最多500轮，patience100，每5轮验证选epoch。默认允许belief遗忘，初始0.99，是否存在遗忘由拟合结果决定。

新schema为 `bayesian-dynamic-decision-path-satisficing-max-v1`，默认结果在 `exploration/bayesian_dynamic_decision_path_satisficing_max/xixi_bhv/forgetting/`。需要从头拟合，加载器拒绝旧候选混合schema，不允许重贴标签或沿用旧参数。旧v1的拟合、模拟、图和诊断保留在 `exploration/bayesian_dynamic_decision_path_satisficing/`，与新版结果分开记录。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_satisficing/fit.py --group xixi_bhv --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_satisficing/fit.py --group xixi_bhv --device cuda --max-epochs 500
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_satisficing/analyze.py --group xixi_bhv --device cuda --seeds 1234 1235 1236 --max-fixations 30
```

全VALIDATION审查直接概率公式、归一化和不同batch大小回放一致后才评估TEST。TEST不选epoch、奖励标准或任何其他参数。测试预测只评估并缓存一次；重画图和再次分析复用缓存。

在全部合法配对任务上进行三seed随机模拟；每任务每seed生成一条序列，最多30次注视，上限截断单独报告。三个模拟seed不是三次模型拟合。计数PMF/CDF保留截断质量，阴影为三个seed的最小至最大范围，不是置信区间。保持原始任务奖励及trial ID，生成注视、停止和最终路径；不生成连续眼动。

输出包括选中checkpoint、训练状态、日志、验证审查、TEST预测、q/路径证据/STOP/条件choice/联合停止—选择概率、三seed模拟、预测和次数指标CSV。4.1_path_evidence.png画八条路径的原始对数优势证据、实际所选路径、最高证据和共享边界，不把q或E误称为STOP概率。所有轨迹只画真实存在的state，实际选择只用于标色。参数训练图对应A、B、两种温度和belief参数。

## 新版Xixi五条件结果

已从头完成500轮，验证最佳为第500轮，达到上限而非自然早停。训练32.4分钟，拟合、检查、TEST、三seed模拟和画图共33.1分钟。五个条件的全VALIDATION概率及不同batch大小审查均通过，最大误差6.11e-16，随后才评估TEST。三seed合计66,684条合法配对模拟，生成24张PNG。16份输入与历史checkpoint的hash保持不变。

| 条件 | TEST注视top1 | 整体STOP top1 | 终点STOP top1 | choice top1 |
| --- | ---: | ---: | ---: | ---: |
| reference | 62.95% | 74.15% | 18.30% | 75.00% |
| 1 | 57.89% | 85.53% | 4.84% | 51.35% |
| 0.25 | 58.23% | 86.91% | 4.59% | 51.04% |
| 0.125 | 58.65% | 86.86% | 3.06% | 43.06% |
| 0.0625 | 60.97% | 86.91% | 2.14% | 44.92% |

五条件等权均值为59.74%、84.07%、6.58%、53.07%，预测NLL4.96190，其中注视1.06644、停止时刻2.59471、choice1.30075。相同500轮预算的旧候选混合版本为59.73%、84.15%、3.02%、52.66%，NLL5.17876。新版终点STOP提高3.56个百分点、choice提高0.42个百分点，整体没有明显提升；reference的改善不能代表四个mask条件均改善。旧F8-8训练预算不同，仅作为描述性参考，不能据此作预算匹配的最终模型选择。

模拟次数均值更接近真实，但分布仍过宽。c0.0625真实/模拟均值6.60/6.89、标准差2.27/6.54；三seed平均Wasserstein为2.93（旧版3.50）、截断2.56%（旧版5.37%）。过早停止及长尾依然明显，不能因均值相近就称为复现了真实次数分布。各条件完整统计保存在simulation_counts.csv，截断质量保留在30次上限。

最终A=4.27762、B=11.57802、τ_s=2.71411、τ_c=1.01312，确定奖励下有效标准A+0.5B=10.06663。q_near=0.95016、a_far=0.00416，gamma按reference/c1/c0.25/c0.125/c0.0625为0.22582、2.73874、4.01841、4.47884、4.63241。记忆保持率r=1：虽然本轮允许学习遗忘，最终没有拟合出遗忘。

pipeline_status.json和analysis_status.json均为complete；protection、验证审查、TEST缓存和模拟状态均保留。此结果不替换原有模型。

## 理论依据与边界

对奖励达到期望标准的概率进行评价，参考Hertz等（2018）的stochastic satisficing框架；其研究主要支持置信判断，不能据此认定本任务的选择必然遵从该机制。当前max证据停止和softmax选择是本项目采用的可检验读出规则，不据此声称已经得到严格最优的停止策略。

- Hertz et al. (2018), https://doi.org/10.1371/journal.pone.0195399
- Thomas et al. (2021), https://doi.org/10.7554/eLife.57012

本轮保留原有平均观测后验的belief近似，不能声称已经解决了单次感知噪声的问题。本模型不含Brownian扩散，因此不称为DDM。

## 历史：旧候选混合v1的500轮结果

以下均为已归档的pi×a模型。该轮达到500轮上限，验证最佳为第500轮，训练约30.3分钟。五个条件的VALIDATION审查均通过，最大概率误差4.44e-16，之后才评估TEST。已完成三seed共66,684条配对随机模拟及24张PNG。

| 条件 | TEST注视top1 | 整体STOP top1 | 终点STOP top1 | choice top1 |
| --- | ---: | ---: | ---: | ---: |
| reference | 62.80% | 74.45% | 9.38% | 68.53% |
| 1 | 57.80% | 85.71% | 2.42% | 52.35% |
| 0.25 | 58.21% | 86.91% | 1.67% | 50.21% |
| 0.125 | 58.89% | 86.82% | 1.25% | 45.42% |
| 0.0625 | 60.97% | 86.87% | 0.40% | 46.79% |

五条件等权均值为59.73%、84.15%、3.02%、52.66%，预测NLL5.17876。相比旧路径置信模型的60.04%、84.07%、5.02%、43.40%，四个mask条件的choice提高约10.8–18.5个百分点，reference下降14.7个百分点。相同500轮的验证choice为52.14%对44.28%，但新模型停止时刻NLL更差；其整体表现也不及原F8-8。不能仅根据choice提高而替换原模型。

模拟次数分布明显更差。c0.0625真实/模拟均值6.60/7.94，标准差2.27/7.59，三seed平均截断5.37%，次数Wasserstein3.50。五条件截断均值4.28–5.61%，所有截断质量保留在30次上限，不剔除或隐藏。原路径置信模型该条件标准差3.51、Wasserstein0.99，明显优于本轮。

最终A=3.08438、κ=0.99997530、τ=1.68594、η=0.23931，完全确定奖励下的有效奖励判据A+0.5logit(κ)=8.38876。q_near=0.97705、a_far=0、r=1；gamma按reference/c1/c0.25/c0.125/c0.0625为0.49214、2.86633、3.85524、4.25925、4.36482。

误差分解揭示候选混合读出的限制：c0.0625的50.13%终点至少有一条路径接受概率超过0.5，但总体STOP超过0.5的比例仅0.40%。候选路径最大权重平均只有0.143，单条路径的接受信号被其他候选路径稀释。该条件猴子选择非最优路径的trial中，新模型choice准确率31.93%，旧模型为0，说明选择机制确实改变；停止失败不能用于否定所有satisficing机制。

`diagnostics/error_decomposition.json`保存各条件的分解。4.1图显示模型实际使用的路径接受概率a、总体STOP概率h及0.5参照，不把接近1的软奖励概率q误当作STOP概率。所有轨迹只画真实存在的state，示例按T分位数固定选取，实际选择只用于标色。
