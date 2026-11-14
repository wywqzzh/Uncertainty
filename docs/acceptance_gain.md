# 路径可接受度与探索收益的简洁 STOP

独立候选 `AcceptanceGainModel`，与正式非DDM及两种F8-8 DDM并存。
本模块在CategoricalModel上独立实现路径奖励、可接受度与单步中心观测规划，
注视仍为43→14线性，不加入新的网络或显式时间项。
该模型没有 Brownian 扩散过程，不称为 DDM。

## 数学与参数

每条路径奖励的16类分布为 \(D_{t,p}(r)\)，\(r=3,\ldots,18\)。定义

\[
q_{t,p}=\sum_{r=3}^{18}D_{t,p}(r)\sigma((r-A)/0.5),\qquad
E_{t,p}=\log q_{t,p}-\log \bar q_{t,p},\quad
m_t=\max_p E_{t,p}.
\]

补概率 \(\bar q\) 单独积分，避免通过 \(1-q\) 相减丢失数值精度。
q 是软奖励标准的期望效用，不是互斥的八路径选择概率。
规划保持原先的 \(S(b)=\max_p q_p(b)\)，而不是 logit(q)：

\[
G_{t,j}=\sum_o P(o\mid b_t,j)\max_pq_p(b_t^{j,o})-\max_pq_p(b_t),
\qquad G_t=\sum_{j=1}^{14}\pi_{t,j}G_{t,j}.
\]

先按与真实更新相同的记忆保持率衰减 belief，再枚举14×6种中心观测。
观测概率只由当前 belief 与中心观测核预测；未观测真实奖励、真实未来注视、终点
长度与真实选择不进入规划。实际 belief 更新仍包含周边视觉。使用24个受影响路径槽
复用其余两节点卷积，无采样，无 \(6^{14}\) 枚举。对路径p中节点j，先卷积另外两点，
得到条件效用H，再用一次内积更新受影响路径：

\[
H_{p,j}(v)=E[u_A(v+R_{p\setminus j})],\qquad
q_p(b^{j,o})=q_p(\bar b)+\sum_v[b_j^{j,o}(v)-\bar b_j(v)]H_{p,j}(v).
\]

假想观测概率为 \(P(o)=\sum_v Q(o\mid v)\bar b_j(v)\)，后验为
\(Q(o\mid v)\bar b_j(v)/P(o)\)。不含j的路径复用 \(q_p(\bar b)\)。
无遗忘时G非负；有遗忘时G包含记忆损失，允许为负，不裁剪。
原实际belief仍对条件后验取平均；规划保留各假想后验，先计算max后再平均。


新 STOP 与 choice：

\[
z_t=b+\alpha m_t-\beta G_t,\quad h_t=\sigma(z_t),\quad
c_{t,p}=\operatorname{softmax}(E_t/\tau_c)_p,
\]

\[
P(\mathrm{continue}_t)=1-h_t,\qquad
P(\mathrm{stop}_t,p)=h_tc_{t,p}.
\]

两类动作联合概率严格归一化。STOP 的可接受度项为 \(\alpha m\)，探索项为
\(-\beta G\)，偏置为 b；不额外学习 STOP 温度。A 约束在3–18，
\(\alpha=\exp(a)\)、\(\beta=\exp(g)\)，b 不限符号，choice温度以softplus保证正。
正系数控制方向，不能保证状态随注视次数单调。规划使用最高效用而 choice 仍有
行为噪声；单步中心近似也不是 Bellman 最优解，因此不声称严格最优停止。

初始化 A=10.5、b=0.1、α=1、β=100、τ_c=1。对数参数化使正系数按相对尺度学习，
没有按TEST结果挑选初始化。五条件有遗忘共629参数。α趋近0退化为仅收益读出，
β趋近0退化为仅可接受度读出。

## 拟合与验证

Xixi5/reference、c1、c0.25、c0.125、c0.0625 从头联合拟合。沿用相同合法trial
随机70/15/15划分、seed1234、batch128/条件、五条件等权梯度、Adam lr0.001、
clip5、最多500epoch、patience100、每5轮验证。所有观测、注视与决策参数联合优化。
loss 保持：

\[
L=\frac{\mathrm{CE}_{fix}}{M\bar T_{train}}+
\frac1M\sum_i\left[-\sum_{t<T_i}\log(1-h_{it})-\log h_{iT_i}
-\log c_{iT_i,y_i}\right]+0.01\operatorname{mean}(\gamma).
\]

padding不入loss，零注视trial只训练STOP与choice。VALIDATION预测NLL选epoch；
五条件独立NumPy概率枚举、batch一致性及联合归一化审查均通过后才评估TEST。
新schema为 `bayesian-dynamic-decision-acceptance-gain-v1`，不接受旧checkpoint改标签。

结果目录：

```text
exploration/bayesian_dynamic_decision_acceptance_gain/xixi_bhv/forgetting/
  joint_seed-1234.joblib
  training_state.pt
  fit.log
  validation_audit.json
  data/<dataset>/test_prediction.joblib
  data/<dataset>/test_decision_details.joblib
  data/<dataset>/simulation/
  test_metrics.csv
  simulation_counts.csv
  figs/<dataset>/
  figs/summary/
```

随机模拟在相同全部合法任务上按seeds1234/1235/1236生成，batch256、max_fixations30。
模拟次数分布包含截断trial，另报截断率。相同任务包含TRAIN，仅作为行为描述性复现。
三seed是同一参数下的模拟重复，不是独立拟合。

分析包含四项预测准确率、完整停止时刻NLL及模拟次数的均值/SD/尾部/Wasserstein/截断率。STOP分解
图为风险集内均值，停止后不补点；每个时点人群可能不同，不能把均值轨迹当作单trial
积累或神经记录。各trial图仅画0至T的真实历史回放，没有平滑或终点强制越界。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --group xixi_bhv --device cuda --max-epochs 500
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/analyze.py --group xixi_bhv --device cuda --seeds 1234 1235 1236 --max-fixations 30
```

## 本轮100轮检查

按用户后续要求，在第100轮停止（`stop_reason=requested`），保留第100轮验证最优
参数和完整Adam训练状态；实际训练635.6秒。计划上限500轮没有跑满，不能称自然收敛。
TEST保持关闭，未生成本轮模拟。用 `analyze.py --validation-only --device cuda`
复现验证图，输出在本轮目录的 `validation/`，不会评估TEST或模拟。

五条件全VALIDATION的独立NumPy概率、batch一致性和归一化检查通过。

| 五条件等权验证指标 | 第100轮 |
| --- | ---: |
| 注视top1 | 56.88% |
| 整体STOP top1 | 84.01% |
| 终点STOP top1 | 0.00% |
| choice top1 | 52.68% |
| 停止时刻NLL/trial | 2.52913 |
| 总预测NLL | 5.02330 |

新模型五个条件的终点STOP均为0%；3,334个验证trial共有23,374个有效状态，所有状态
均预测continue。因此84.01%正好是五条件各自continue比例的等权均值；合并所有状态
的准确率为85.74%，同样完全来自continue类。终点STOP概率均值按reference、c1、
c0.25、c0.125、c0.0625为25.00%、23.20%、22.01%、21.18%、20.89%，全体最大43.27%。

第100轮参数 A=6.55608、b=-1.76449、α=0.144797、β=68.1041、τ_c=0.835347、r=1。
训练压低了可接受度权重，并学到负偏置。验证图中可接受度项为正、收益项随观测减弱，
但合成STOP logit始终小于0；较晚状态的真实停止概率明显上升，而预测趋于平台。
这明确说明该三参数组合在本次100轮联合训练下未解决终点停止；一次初始化和未收敛
检查不能证明可接受度或探索收益原则本身无效，不据此替换旧模型。

`validation/metrics.csv`保存每条件指标、全预测continue的基线及终点概率范围；
`validation/figs/summary/4.1_stop_components.png`显示三项均值及经验/预测停止概率；
`validation/figs/summary/1.1_training.png`保存训练轨迹。仅供验证诊断，不是TEST结果。

## 第100轮 STOP 失败诊断

入口 `acceptance_gain/diagnose.py`，所有探针只用TRAIN估计，在VALIDATION检查。
冻结观测参数、belief更新、注视网络、A与choice，不续训原模型，不覆盖checkpoint，
不评估TEST，不生成新模拟。探针不是新增生产模型，不保存其模型checkpoint。
输入与结果在本轮 `diagnosis/`，包括完整状态特征、拟合系数、各条件指标和诊断图。

### 系数没优化到位不是主要原因

固定每个state的m和G后，STOP为带两项正系数的逻辑回归，完整停止时刻NLL对三个
系数为凸函数。按原五条件等权、每trial似然权重求解，TRAIN投影梯度最大4.09e-10。
原模型验证NLL2.52913，最优三系数2.52086；两者终点STOP仍均为0%。
最优b=-1.26223、α=0.04535、β=86.2136。

取消系数符号约束得到同一解。每条件各自独立重估三个系数，五个条件的验证终点
STOP也全部0%，因此方向限制和跨contrast共享系数都不是此次退化的主要原因。
用max_j(G_j)替代策略加权G也未改善，最优收益系数降到0，验证NLL2.66698。

### m和单步G保留的后期停止信息不足

完成至少3次注视的VALIDATION状态中，五条件平均单变量AUC为：m=0.595，
-G=0.631。它们并非完全没信息，但停止与继续状态重叠明显；初始几个state的变化
不能代表后期终点可区分。c0.0625风险集的预测hazard在约4次注视后接近平台，
真实hazard仍继续升高，见 `diagnosis/conditional_hazard.csv`。

固定同一belief，三个系数之外只加入当前14节点归一化熵的均值：

\[
h=\sigma(b+\alpha m-\beta G-\eta\bar H),\qquad
\bar H=\frac1{14}\sum_jH(b_j)/\log6,\quad\eta\ge0.
\]

验证停止NLL从2.52086降至2.18410，AUC从0.74974升至0.83742，终点识别率从0%
升至14.73%，continue误报率2.33%。这是只增加一个状态指标和一个系数的冻结探针，
不是完整联合拟合或已验证的最终模型。它说明当前STOP读出未充分利用原belief中的
停止相关信息，不表示单靠一个熵项就能恢复基准表现。

为区分信息压缩和线性形式限制，另用固定结构的梯度提升树做非线性探针：
200轮、每树最多7叶、每叶至少100状态、L2=1、seed1234，不用验证集早停。
仅m/G时验证NLL2.35842、AUC0.78636、终点识别率8.49%；再加入平均熵后为
1.94474、0.87212、20.58%。这支持优先检查缺失状态信息；不证明任意非线性m/G
函数都不可能有效。非线性探针只作诊断，不用作生产读出或选模。

### A同时承担choice塑形和停止标准，存在可量化冲突

对全部TRAIN精确分解A的局部梯度，四个mask条件中STOP梯度均为负（希望提高A），
choice梯度均为正（希望降低A）。五条件等权梯度分别-0.03099、+0.05942，合计
+0.02843，当前更新方向仍是降低A。fixation与gamma正则不直接依赖A。
梯度是对实际奖励单位A求导，已去除sigmoid参数化的链式缩放。

当前A=6.556使模型在未观测、均匀prior下，每条路径的q就已有0.89375。因此A不能
直接解释为独立估计的猴子停止标准。不是数值下溢、logit不可微或q被强制裁剪：
补概率单独积分，m仍保留变化；问题是语义共享和状态区分力。

在复制模型上将A固定为10.5，其他belief/注视不变，再只在TRAIN重拟合三个STOP
系数，验证NLL改善至2.39994、AUC0.78215，终点仍0%；A=12时NLL2.45955。
说明共享A会影响STOP信息，但单独抬高A不足以解决。该对照没有重新联合学习belief，
不能当作独立A模型的完整拟合结果。

### 类别不均衡放大表象，不能靠重加权单独修好

原loss是正确的完整停止时刻似然，continue项不可作为多余样本删除。无信息时，

\[
L(h)=-\bar T\log(1-h)-\log h,\qquad h^*=\frac1{1+\bar T}.
\]

本轮TRAIN对应常数hazard约0.14989，本来就低于0.5。当前模型的终点平均概率22.23%
高于continue平均13.87%，验证NLL2.529也优于常数模型2.833；所以“top1全部continue”
不能解释为模型完全没有学到停止信号。

将同一冻结m/G读出改为两类各0.5的loss，验证终点识别率达84.52%，但continue
准确率只50.18%，完整停止时刻NLL恶化至4.07079。这是误报代价，不是机制改善。
本节终点/continue率为合并trial/状态口径；NLL始终为五条件等权每trial口径。

结论仅限本轮100轮参数及这些受控探针：不能靠补训练三个STOP系数解决；首要应
检查STOP状态表示，保留额外的信息完成度，而不是先加大网络或改类别权重。
完整joint优化仍可能改变belief，不将冻结探针当作整个模型族的性能上界。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/diagnose.py --device cuda --threshold-controls
```

`1_stop_diagnosis.png`三图依次为c0.0625风险集hazard、等权验证停止NLL、合并验证
终点识别率与continue误报率。`readout_metrics.csv`、`readout_parameters.json`、
`signals.csv`、`threshold_gradients.csv`、`threshold_controls.json`、
`separate_condition_refits.csv`与`nonlinear_probes.csv`保留数值依据。

## English summary

This isolated candidate implements a STOP rule with three interpretable scalars: a free intercept, a positive coefficient on the highest
path acceptance log odds, and a negative coefficient on policy-averaged one-step
exploration gain. Belief, fixation, planning, choice and loss remain unchanged.
There is no additional decision network or time input. All parameters are fitted
jointly from scratch, using unchanged trial splits and validation-only selection.
An independent NumPy audit precedes TEST. This is a compact behavioral readout,
not a diffusion process or an exact optimal-stopping policy.
At the user's request, this run stopped at epoch 100 and kept TEST closed.
Every one of 23,374 validation states was classified as continue; terminal STOP
accuracy was zero in all five conditions. The apparent 84.01% macro STOP accuracy
equals the continue-only baseline. The STOP readout did not recover terminal stopping behavior at epoch 100. This early check is not a claim
of convergence or evidence that all acceptance/value-of-information models fail.

## 当前保留范围与实现

只保留非DDM、两种F8-8 DDM及本候选。本模块不依赖其他模型：路径卷积和规划在
`acceptance_gain.py`，配置与数据在CLI的`common.py`，独立NumPy审查与模拟在`analyze.py`，
所有候选自身图在`plot.py`。checkpoint schema、state_dict键、参数顺序和预测/loss保持不变。
此前跨候选对比表和失效引用已清理；本候选100轮参数、Adam状态、验证预测及诊断保留。
