# 路径可接受度与探索收益的简洁 STOP

独立候选 `AcceptanceGainModel`，与正式非DDM及两种F8-8 DDM并存。
本模块在CategoricalModel上独立实现路径奖励、可接受度与单步中心观测规划，
注视仍为43→14线性，不加入新的网络。默认无进程项；新增可选的已完成注视次数项，
仅增加一个系数，原无进程版本及其结果保留。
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

## 可选进程项（2026-11-14）

在原读出上仅加入当前已完成的注视次数，不改变可接受度、单步收益、choice或loss：

\[
z_t=b+\alpha m_t-\beta G_t+\kappa t,
\qquad \kappa=\operatorname{softplus}(k)>0.
\]

中心观察后为t=0，第t次节点注视完成后为t；它不是真实秒数，也不读取最终trial长度。
训练批量回放与闭环模拟使用同一计数，padding不参与读出或loss。
进程参数初值0.1，不从旧模型或冻结诊断系数热启动；五条件有遗忘模型共630参数。
禁用时不注册新参数张量，旧schema、state dict和数值输出不变。

开启后的schema为`bayesian-dynamic-decision-acceptance-gain-progress-v1`，结果独立保存在
`exploration/bayesian_dynamic_decision_acceptance_gain_progress/xixi_bhv/forgetting/`。
本轮先从头训练100轮、patience100、每5轮验证；其他配置及trial划分沿用原五条件联合拟合。
验证选epoch，独立NumPy审查后只生成VALIDATION诊断，本轮不打开TEST、不生成正式模拟。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --group xixi_bhv --device cuda --progress-weight 0.1 --max-epochs 100
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/analyze.py --group xixi_bhv --device cuda --output exploration/bayesian_dynamic_decision_acceptance_gain_progress --validation-only --compare-with exploration/bayesian_dynamic_decision_acceptance_gain/xixi_bhv/forgetting/joint_seed-1234.joblib
```

The optional progress term adds one positive coefficient multiplying the number of
completed fixations. It is available during both replay and simulation, never uses
the future stopping time, and does not change fixation, choice or the stopping-time
likelihood. The new configuration is fitted from scratch and has a separate schema
and output directory. The original no-progress checkpoint remains loadable unchanged.

本轮结果：100轮达到预设上限，验证最佳为100，训练362.0秒；不是自然早停。
kappa=0.287106，A=7.07207，b=-2.70130，alpha=0.128509，beta=52.1989，r=1。
五条件等权VALIDATION对比如下，两组均为100轮结果：

| 指标 | 原模型 | 加进程项 |
|---|---:|---:|
| 注视top1 | 56.88% | 57.29% |
| 整体STOP top1 | 84.01% | 84.43% |
| 终点STOP top1 | 0% | 15.46% |
| 路径选择top1 | 52.68% | 52.11% |
| 停止时刻NLL/trial | 2.52913 | 2.22766 |
| 总预测NLL | 5.02330 | 4.74622 |

终点识别按reference、c1、c0.25、c0.125、c0.0625依次为0%、15.67%、21.87%、18.36%、21.42%。
进程项改善了停止似然，但并未恢复较高的终点识别率；reference仍全部预测continue。
随训练choice改善，终点识别由中期约28%回落；选模仍使用总验证NLL，不选择终点准确率最高的轮次。
本结果只来自单一seed的100轮联合拟合，不据此替换基准。TEST保持关闭。
验证预测、STOP贡献及原模型对比图位于新目录`validation/figs/`。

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
The default configuration has no additional decision network or time input. All parameters are fitted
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


## 缺失信息定位：局部确认与回访（2026-11-14）

这是事后探索性诊断，不是新增正式模型。固定第100轮无进程候选的belief、注视和
观测参数，只用TRAIN优化STOP读出，VALIDATION比较；没有类别加权、时间输入、
终点长度或真实选择作为特征。五条件仍等权，所有候选共享相同划分。
原非DDM的VALIDATION回放停止NLL与保存结果差异不超过4.5e-16。

### 信息在belief中，主要在压缩读出时丢失

在相同当前belief上，重新训练共享28→16(tanh)→1的二分类logit诊断网络，
等价于原28→16→2的STOP概率表达能力。固定seed1234，标准化仅用TRAIN，
全批Adam lr=.01固定1500步，不用VALIDATION选步数。c0.0625终点识别恢复52.88%，
原独立拟合基准50.87%；只用14个节点熵的同宽网络为51.94%。
全五条件STOP NLL分别为1.60978和1.64412，原保存基准为1.60819。
因此，当前belief并非无法支持停止预测；不需要时间、重新估计观测参数或改类别权重，
便可恢复大部分旧网络表现。独立基准与共享诊断的训练方式不同，不把小差异解读为改进。

在原基准belief上也重估m/G读出，c0.0625终点仍为0%；放开符号约束并不能解决。
同一非线性树读出只用m/G时终点4.55%，使用14个熵为57.43%。这区分了
“同样两个标量缺少非线性”和“标量压缩遗漏信息”。所有探针及TRAIN/VALIDATION
指标保留，不能只把最好的探索性探针当作确认性模型比较。

### 一个有直接作用的缺失统计量

令每个节点归一化熵为H_j，局部确认信号可写为

\[
C_t=1-\min_j H_j(b_t),\qquad
z_t=b+\alpha m_t-\beta G_t+\eta C_t.
\]

这是确认程度的统计代理：至少一个节点的belief很集中；不等于整条路径已经确认，
更不等于这条路径是最优。相对于原读出只多一个系数。冻结诊断中直接用H_min，
TRAIN优化得到z=3.761996+0.044965m−23.843778G−28.748319H_min；
等价C形式的截距为−24.986322，eta=28.748319。alpha、beta、eta方向均符合预期。
它没有时间、位置one-hot、新网络或真实未来输入。此处只检验读出，未联合重拟合。

c0.0625 VALIDATION，阈值固定0.5：

| 冻结读出 | 终点STOP识别 | continue误报STOP | 停止时刻NLL/trial |
|---|---:|---:|---:|
| 重估m/G | 0.00% | 0.00% | 2.64362 |
| m/G＋平均节点熵 | 3.08% | 0.48% | 2.34581 |
| m/G＋已完成注视次数 | 25.84% | 4.06% | 2.27630 |
| m/G＋最低节点熵 | 48.46% | 4.24% | 2.01383 |
| 当前belief＋28→16→2 | 52.88% | 3.86% | 1.76562 |
| 原保存非DDM基准 | 50.87% | 3.17% | 1.72178 |

最低熵探针五条件终点依次为61.83%、68.95%、62.12%、52.57%、48.46%。
c0.0625与m/G相比，按trial配对bootstrap2000次的NLL变化区间为[−.7290,−.5206]；
这不包含特征筛选和参数估计的不确定性，仅作探索性效果量描述。
原进程项完整重拟合的21.42%与这里冻结读出的25.84%不是同一次实验。

### 这个信号与结束前回访有关，不能直接命名为决策信心

回访定义为当前刚看的节点在更早的有效注视序列中出现过，只读当前前缀。
c0.0625的747个终点中59.30%为回访，5020个继续状态仅4.36%。终点中58.90%
为回访节点1/2；节点1/2不是中心节点0。四个mask条件都有相近模式。
旧基准正确识别的终点中90.53%属于回访状态；对回访终点召回77.65%，
对非回访终点仅11.84%。这是分层关联，不能单凭该比例证明神经网络的因果依赖。

最低熵在继续和终点中的中位数为.249和.136。相同注视次数内仍有区分力：
c0.0625在t≥3、每层n≥100的各时间层平均AUC为.6746；m和−G为.6461和.6471。
该AUC为时间层不加权描述均值，不能与不分层总体AUC直接比较。
因此它不只是把显式时间换个名字；同时也不能排除它包含经验进程信息。

支持的结论：缺少局部确认/回访状态的独立读出，m与G不足以概括现有belief中
与STOP有关的信息。尚未证明猴子的内部停止规则就是最低熵，也未证明回访
是信心确认而非结束前动作准备。最低熵项是下一轮最小验证候选，不是最终机制定论。
尚未联合训练或闭环模拟；不能据此宣称注视次数分布已经改善。生产模型和TEST未改。

入口：`acceptance_gain/diagnose_representation.py`、`diagnose_confirmation.py`。
输出：原候选`diagnosis/representation/`，含所有探针、系数、回放核验、按时间与回访
分层统计、bootstrap和`1_confirmation_diagnosis.png/pdf`。补充指标搜索脚本保存在
该输出目录以记录探索过程；诊断中不存在对正式拟合的替换。


## 局部确认项联合拟合（2026-11-14）

在原无进程模型中新增可选`confirmation_weight`，只增加一个参数：

\[
C_t=1-\min_{j=1}^{14}H(b_{t,j}),\qquad
z_t=b+\alpha m_t-\beta G_t+\eta C_t,\quad \eta=\exp(e)>0.
\]

直接对归一化节点熵取min；没有新阈值、位置输入、显式时间、新网络或观测采样。
`amin`几乎处处可微，梯度传入最低熵节点，平局时在并列节点间分配梯度。
原belief、43→14注视、choice、完整停止时刻NLL及五条件等权训练保持不变。
关闭时参数不进入state dict，原无进程和进程checkpoint仍按原schema加载。
新schema为`bayesian-dynamic-decision-acceptance-gain-confirmation-v1`。
CLI的确认与进程参数互斥，本轮仅检验确认项。五条件有遗忘模型630参数，
r初值.99，eta初值1，其余初值同原候选；不加载冻结诊断或旧拟合的系数。

本轮Xixi五条件从头训练100epoch、patience100、每5轮VALIDATION选模，seed1234，
其余训练配置及trial划分不变。保存于
`exploration/bayesian_dynamic_decision_acceptance_gain_confirmation/xixi_bhv/forgetting/`。
训练中同时保存最优参数和可恢复的Adam状态，100轮预算不等于自然收敛。
原无进程及进程结果受hash清单保护，不覆盖。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --confirmation-weight 1 --device cuda --max-epochs 100
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/analyze.py --output exploration/bayesian_dynamic_decision_acceptance_gain_confirmation --device cuda --validation-only --compare-with exploration/bayesian_dynamic_decision_acceptance_gain/xixi_bhv/forgetting/joint_seed-1234.joblib
```

验证读出另用NumPy独立枚举核对，包括确认信号和全部STOP分项；绘图标签区分确认与进程。
`validation_simulation.py`可用原候选、进程、确认三个checkpoint在同一VALIDATION任务上
分别运行seed1234/1235/1236的闭环随机模拟，max_fixations30，不读取真实后续动作。
三seed是同一任务的重复，图中阴影为seed范围；不当作独立trial误差区间。
这些模拟只作验证诊断，不修改checkpoint或重选epoch，不评估TEST。

### 100轮结果

训练完成100轮，最佳100，GPU拟合364.91秒；这是预算上限，不是自然早停。
eta学到5.59891，q_near=.66089，a_far=.27209，r=1，A=8.99132。
下表为五个条件VALIDATION指标的等权均值；三版本均从头训练100轮：

| 指标 | 原可接受度＋收益 | 加进程 | 加局部确认 |
|---|---:|---:|---:|
| 注视top1 | 56.88% | 57.29% | 54.00% |
| 整体STOP top1 | 84.01% | 84.43% | 86.64% |
| 终点STOP top1 | 0.00% | 15.46% | 31.56% |
| choice top1 | 52.68% | 52.11% | 44.99% |
| 停止时刻NLL/trial | 2.52913 | 2.22766 | 2.04532 |
| 总预测NLL | 5.02330 | 4.74622 | 4.84249 |

总预测NLL为注视事件平均NLL＋停止时刻NLL/trial＋choice NLL/trial，不含gamma正则。
确认项五条件终点召回依次59.82%、33.76%、22.98%、21.14%、20.08%。
重点c0.0625未超过进程版21.42%，也没有复现冻结读出诊断的48.46%。
冻结诊断固定belief，仅优化读出；本轮同时更新belief、注视和选择，不能混为同一结果。
确认项提高了STOP表现，但降低注视与choice表现，总预测NLL仍差于进程版。
当前证据不足以说明局部确认项已解决问题，也不能据此替换保留基准。

三个版本在同一3334个合法VALIDATION任务上分别做三seed随机模拟，max_fixations30。
reference真实平均次数2.754，确认版2.641，次数Wasserstein为.468，优于进程版1.586。
四个mask条件的确认版Wasserstein为1.056、1.077、.969、1.047；进程版为
.978、1.082、.909、.944，因此mask条件总体没有进一步改善。
c0.0625真实平均6.720、确认模拟5.681，标准差分别2.384、2.835，仍偏早停止。
确认版全部模拟无截断。阴影表示三个seed之间的范围，不是均值置信区间。

30项相关测试通过，五条件NumPy独立审查最大概率误差1.16e-14；旧原版及进程版
checkpoint、训练状态和验证指标的hash未变。TEST未读取或评估。
完整汇总在`validation/comparison_summary.csv`、`simulation_counts.csv`，
图在`validation/figs/summary/1.4_three_readouts_validation.png`及
`3.1_validation_fixation_counts.png`，运行状态在`experiment_status.json`。

### 连续续训至1000轮（2026-11-14）

用户先要求继续到总计500轮，在本轮完成时再要求追加500轮。
两次均从最后训练状态恢复模型、Adam及NumPy/Torch/CUDA随机状态，未重置优化器、
未更改模型、loss、学习率、划分或选模标准。保留patience100、每5轮验证。
第100和500轮checkpoint、Adam状态分别保存在`history/epoch_100/`和
`history/epoch_500/`；前者还保留当时完整验证及模拟分析。
训练达到1000轮上限，未触发自然早停；最佳验证参数为第995轮。
累计拟合3670.72秒，100→500续训1458.97秒，500→1000续训1846.85秒。

五条件等权VALIDATION结果，1000轮列使用选中的第995轮参数：

| 指标 | 100轮 | 500轮 | 1000轮 |
|---|---:|---:|---:|
| 注视top1 | 54.00% | 59.47% | 59.81% |
| 整体STOP top1 | 86.64% | 88.28% | 88.45% |
| 终点STOP top1 | 31.56% | 46.59% | 50.34% |
| choice top1 | 44.99% | 50.04% | 51.10% |
| 停止时刻NLL/trial | 2.04532 | 1.81061 | 1.79730 |
| 总预测NLL | 4.84249 | 4.27799 | 4.22454 |

c0.0625终点召回为20.08%→33.07%→37.75%，注视为56.75%→60.66%→60.94%，
choice为31.86%→37.48%→38.96%。继续训练有收益，但500轮之后损失改善明显放慢，
终点top1在相邻轮次有波动；不以最高终点准确率重新选epoch。
当前q_near=.83421，a_far=.12607，r=1，A=5.45476，eta=17.92935，
STOP的b=-13.63630、alpha=.07955、beta=21.62371。r到上界是拟合结果，并非固定无遗忘。

用第995轮参数在相同3334个VALIDATION任务上重新做三seed随机闭环模拟。
五条件均无截断。注视次数Wasserstein（每条件三seed均值）如下：

| 条件 | 100轮 | 1000轮 | 真实平均次数 | 1000轮模拟平均次数 |
|---|---:|---:|---:|---:|
| reference | .46801 | .19420 | 2.754 | 2.624 |
| c1 | 1.05556 | .39316 | 6.083 | 5.725 |
| c0.25 | 1.07707 | .31941 | 6.712 | 6.442 |
| c0.125 | .96848 | .16875 | 6.533 | 6.390 |
| c0.0625 | 1.04685 | .26104 | 6.720 | 6.472 |

五条件平均Wasserstein从.92319降到.26731；c0.0625标准差真实2.384、模拟2.331，
不再像100轮时模拟标准差2.835那么宽，但平均停止仍略早。未对500轮单独模拟。
旧原候选及进程版仍只有100轮；跨版本图显式标明轮数，不能把不同训练预算的差异
全部归因于机制。主要续训结论来自同一确认模型的100/500/1000轮对比。

五条件NumPy审查最大概率误差8.44e-15，TEST始终未打开。
`validation/comparison_summary.csv`记录各阶段，`continuation_metrics.csv`分条件记录；
`continuation_counts.csv`及`continuation_distribution.csv`保存100/1000轮模拟对比。
`1.3_validation_comparison.png`对比100/1000轮预测，`3.2_continuation_fixation_counts.png`
直接对比两阶段模拟分布，`1.1_training.png`保留完整1000轮训练轨迹。
原候选及进程版受保护文件hash不变；当前checkpoint和模拟更新为第995轮参数。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --confirmation-weight 1 --device cuda --resume --max-epochs 1000 --patience 100 --validation-interval 5
```
