# F8-8 八路径扩散决策模型 / Eight-path diffusion race

DDM保留997参数F8-8及增加一个记忆参数的998参数版本；正式1339参数非DDM基准单独保留。
`adaptive_race.py`实现该固定结构，`race.py`为公共吸收扩散求解器，
`race_simulation.py`为区间采样。原文件名及序列化路径保留，直接加载已有结果。

## 机制 / Mechanism

保留实际BHV几何、14节点六类categorical belief、中心初始观察及无遗忘更新。
t=0表示中心观察之后，t为已完成注视次数。每个决策区间长度1，不表示真实一秒；
区间内belief固定，扩散证据及先前噪声跨区间保留。

输入为14个节点均值和14个归一化熵。驱动网络28→8(tanh)→8(tanh)→8，
每层有bias；隐藏单元不强制代表路径均值或不确定性：

\[
z_t=[\mu_{t,1:14},H_{t,1:14}/\log6],\qquad
s_t=W_3\tanh(W_2\tanh(W_1z_t+b_1)+b_2)+b_3.
\]

共享历史扣除系数及漂移为：

\[
\rho=\sigma(\rho_{raw}),\qquad
v_t=s_t-\rho s_{t-1},\qquad s_{-1}=0.
\]

八条证据从0开始，Brownian噪声独立、扩散尺度固定1、无泄漏：

\[
dE_p=v_{t,p}\,du+dW_p(u),\quad 0\le u\le1,\qquad
B=\operatorname{softplus}(\beta)>0.
\]

B跨所有trial、路径及区间共享。首个越界路径同时决定STOP和choice。
整个区间存活才生成下一注视；注视仍为43→14线性读出。
没有边界网络或独立STOP/choice分类器。q_near使用平滑有界坐标联合学习，
a_far和log_gamma沿原投影更新，全部float64。
参数量为观测3＋注视616＋驱动376＋边界1＋rho1＝997。

## 概率及loss / Likelihood

训练不采样潜在轨迹，而是递推未越界的条件距离分布。Q为存活概率、f为首次越界密度：

\[
h_t=1-\prod_pQ_{tp}(1),\qquad
\pi_{tp}=\int_0^1f_{tp}(u)\prod_{q\ne p}Q_{tq}(u)\,du,\qquad
c_{tp}=\frac{\pi_{tp}}{\sum_q\pi_{tq}}.
\]

连续精确情况下获胜积分之和等于h；数值归一化保证continue与八种停止选择构成概率分布。
真实注视T次并选择y的trial及总loss为：

\[
P_i=\prod_{t<T_i}(1-h_{it})\,h_{iT_i}c_{iT_i,y_i},\qquad
L=\frac{CE_{fix}}{M\bar T_{train}}-\frac1M\sum_i\log P_i+0.01\gamma.
\]

全部参数联合优化，沿真实注视历史更新belief，padding不进loss；零注视trial仅训练停止及选择。
验证分数为注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial，不含正则，TEST不选epoch。

## 数值与模拟 / Numerics and simulation

当前拟合与回放使用193点0–40距离网格、48点获胜时间积分。
全VALIDATION用769点0–80、96点积分检查：最大STOP概率差0.004786，choice差0.002691，
遗漏尾比例7.96e-13，符合既定0.005及1e-6阈值。必要时只在首次评估本轮TEST前加密一次，
不改变权重或重选epoch；检查仍失败则阻止TEST。

模拟反演解析首次越界CDF，取八条路径最早越界时间；存活证据从同一吸收核采样。
不以STOP概率0.5阈值代替随机首次越界。最多30次注视，未自主停止的trial标记截断，
并选择距离边界最近路径。只输入真实奖励设置，不读取真实动作、终点或choice。
轨迹图连线展示区间端点，不代表完整Brownian轨迹。

## 保留结果 / Retained results

Xixi_mask_bhv-c0.0625_dedup，seed1234，合法trial按3486/747/748随机划分。
Adam lr0.001、batch128、clip5、patience100，每5轮验证。
最初600轮选中595轮，再从该最佳参数重置Adam和批次随机数续训，上限1595轮；
1420轮触发patience，最终参数为1320轮。源路径及hash作为历史元数据保留，加载不依赖源文件。

| 相同748个TEST trial | 正式非DDM基准 | F8-8 |
|---|---:|---:|
| 参数量 | 1339 | 997 |
| 注视top1 | 63.12% | 63.34% |
| 整体STOP/continue top1 | 90.91% | 91.49% |
| 终点STOP top1 | 53.74% | 58.96% |
| choice top1 | 57.89% | 56.02% |
| 预测NLL | 3.76889 | 3.79478 |

验证NLL3.92411，描述性AIC65296.98、BIC71435.02。
checkpoint经正则化及验证选模，并非MLE；信息准则只作描述参考。
目前只有一个条件和一个训练seed，TEST已有探索性历史报告。

全4981个合法配对任务自主随机模拟，含TRAIN任务，不能代替独立TEST评估：

| 分布 | 次数均值 | 标准差 | P(T≥10) | Wasserstein |
|---|---:|---:|---:|---:|
| 真实 | 6.60189 | 2.27305 | 9.90% | 0 |
| F8-8 seed1234 | 6.56374 | 2.31104 | 11.18% | 0.10681 |
| F8-8 seed1235 | 6.57579 | 2.30789 | 10.56% | 0.10400 |
| F8-8 seed1236 | 6.58302 | 2.27805 | 10.86% | 0.07629 |

三seed均无截断，平均Wasserstein0.09570。

## 文件与运行 / Files and commands

结果唯一根目录：`exploration/bayesian_dynamic_decision_race/`。
`history/data/<dataset>/`包含checkpoint、training_state.pt、回放预测、指标、输入provenance和
simulation下三个seed的生成数据及潜在状态；`figs/<dataset>/`为11张分析图，
`figs/summary/1_training_history.png`为学习曲线。保留正式非DDM基准对照。

schema沿用`bayesian-dynamic-decision-race-simplification-v1`，加载器只接受
`config.model.race_variant=F8-8`；该元数据不是结构选择开关。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/analyze.py --device cuda --finalize
```

已有结果默认跳过，新拟合指定独立`--output`。`--resume`恢复未完成训练的完整Adam/RNG状态，
`--continue-from`读取最佳参数并重置Adam，要求新输出目录。直接从头训练1595轮与上述两阶段
优化轨迹不同。分析脚本复用已保存的预测及模拟，重画不重训。

## Belief遗忘实验 / Belief-forgetting experiment

原997参数F8-8及正式非DDM结果保留。实验只增加一个共享、可微的记忆保持率r：

\[
b^-_{t,j}(k)=r\,b_{t-1,j}(k)+(1-r)\pi(k),\qquad \pi(k)=1/6,
\qquad b_t=\mathcal U(b^-_t,\mathrm{fixation}_t).
\]

U是原来的观测核及枚举后验更新，包含周边视觉。全部节点先衰减再接收新信息；
初始先验在数学上不变，padding状态不更新。遗忘算子近似内部记忆损失，
不表示真实奖励变化。r初始0.99，每次Adam更新后投影到[0,1]；r=1逐值恢复无遗忘模型。
不加入节点特异遗忘率、显式记忆采样或DDM证据泄漏。

若没有任何新观测，n次衰减后的记忆为
\(b^{(n)}=r^n b^{(0)}+(1-r^n)\pi\)。对0<r<1，可换算速率
\(\lambda=-\log r\)及半衰期\(\log(1/2)/\log r\)。单位是注视次数，非秒。
遗忘后的同一belief同时供注视与DDM分数网络使用，历史扣除、固定边界、噪声和loss不变。
参数量为998，观测及全部决策参数仍联合学习。

同一Xixi_mask_bhv-c0.0625_dedup、seed1234、3486/747/748 trial划分；从头最多600轮，
再从验证最佳参数重置Adam及批次随机数追加最多1000轮，patience100。
使用相同193点空间网格和48点时间积分。验证NLL选择epoch，通过数值检查后才评估TEST；
TEST不决定遗忘初值、训练时长或阈值。模拟使用相同合法任务、max30和seed1234/1235/1236。
这是单条件、单训练seed的探索性对照，不能由一次拟合证明猴子一定存在或不存在遗忘。

结果另存`exploration/bayesian_dynamic_decision_race_forgetting/`；`initial/`为初始拟合，
`history/data/`为续训结果及三seed模拟，`figs/`为与原997参数DDM的对比。
独立schema为`bayesian-dynamic-decision-forgetting-race-v1`，禁止将原模型checkpoint改标签使用。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/fit.py --device cuda --forgetting --output exploration/bayesian_dynamic_decision_race_forgetting/initial --max-epochs 600
```

接着用`--continue-from`读取initial中的最佳checkpoint，`--output`指定上述实验根目录，
`--max-epochs`指定初始最佳epoch加1000。续训使用保存的遗忘配置，不再传`--forgetting`。
结束后运行同目录`analyze.py --output exploration/bayesian_dynamic_decision_race_forgetting --device cuda --finalize`。
分析同时保存记忆保持率训练轨迹和无新观测时的理论衰减曲线。

### 实验结果 / Experiment results

初始600轮最佳590，随后从590轮最佳参数重置Adam，续训835轮，在编号1425轮
触发patience100；最终最佳为1325轮。初始及续训实际共1435次epoch更新，
记录的epoch编号在续训时从最佳轮数继续。整个流程约50.5分钟。

本轮初始最佳为590，因此实际续训命令为：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/fit.py --device cuda --output exploration/bayesian_dynamic_decision_race_forgetting --continue-from exploration/bayesian_dynamic_decision_race_forgetting/initial/history/data/Xixi_mask_bhv-c0.0625_dedup/Xixi_mask_bhv-c0.0625_dedup_seed-1234.joblib --max-epochs 1590
```

训练及epoch选择使用193点0–40、48点积分。完整VALIDATION检查发现最大STOP
误差0.007180、choice误差0.004132。按既有规则，在首次TEST前仅加密一次到
385点0–40、96点积分，不改变参数、增加优化步骤或重新选epoch；对769点0–80
参考网格的差异低于1.4e-15，尾比例1.26e-11。选模验证NLL3.78442，
加密回放验证NLL3.78465。之后只评估一次TEST。

| 指标 | 原F8-8 | 加入belief遗忘 |
|---|---:|---:|
| 参数量 | 997 | 998 |
| TEST注视top1 | 63.34% | 63.61% |
| TEST整体STOP top1 | 91.49% | 92.49% |
| TEST终点STOP top1 | 58.96% | 61.10% |
| TEST choice top1 | 56.02% | 54.95% |
| TEST停止时刻NLL/trial | 1.63867 | 1.51673 |
| TEST完整预测NLL | 3.79478 | 3.68655 |
| 描述性AIC | 65296.98 | 64386.57 |
| 描述性BIC | 71435.02 | 70530.77 |

r=0.90089184，对无新观测的记忆偏离先验量，对应半衰期6.641次注视。
联合拟合同时得到q_near=0.99947728、a_far=0、gamma=4.73226、rho=0.62064、B=5.35460。
这表示一组联合参数的行为拟合，不把r单独解释为已确定的猴子生理遗忘速率。
终点准确率差为+2.139个百分点，配对trial bootstrap95%区间[-0.401,+4.545]个百分点，
包含0且不含训练seed不确定性；不能声称稳定显著提升。AIC/BIC仍为非MLE描述参考。

| 注视次数分布 | 均值 | 标准差 | P(T≥10) | Wasserstein |
|---|---:|---:|---:|---:|
| 真实 | 6.60189 | 2.27305 | 9.90% | 0 |
| 原F8-8三seed平均 | 6.57418 | 2.29899 | 10.87% | 0.09570 |
| 遗忘seed1234 | 6.71773 | 2.43705 | 12.51% | 0.13110 |
| 遗忘seed1235 | 6.64565 | 2.39695 | 11.62% | 0.12126 |
| 遗忘seed1236 | 6.65589 | 2.38117 | 11.60% | 0.12267 |

新模型三seed平均Wasserstein0.12501、均值6.67309、标准差2.40505，均无截断。
尾部略重，Wasserstein变差；平均总变差距离0.03794相比原0.04203略好，
Jensen–Shannon距离也略低，因此不概括为所有分布指标均退步。
次数边缘分布没有明确的整体改善。保留原997参数DDM作为已有结果，不自动替换。

`3.2_revisit_by_lag.png`按每个继续状态的所有已访问节点计机会数，
lag为当前注视与该节点最近一次访问的序号差；分子为下一目标恰好返回该节点的次数。
只画至少50次机会的点，阴影为三模拟seed范围，不是数据置信区间。
该图不使用模型定义的uncertainty；lag仍与搜索历史共变，不据此证明遗忘因果。
13张数据集图、三seed模拟及对比表均已生成；102项测试、GPU小批量及绘图检查通过，
447个原DDM与正式基准结果文件的hash全部不变。

## 多数据集拟合 / Additional datasets

两种保留DDM使用相同的固定结构和loss，扩展到十份正式基准数据。
默认批量运行其余九份：Xixi BHV的c0.125、c0.25、c1，Yaya MVB四个contrast，
Xixi5和Yaya20。共18次独立拟合，已有Xixi c0.0625保持不变。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/run.py --device cuda --max-workers 3
```

拟合和分析CLI均支持`--dataset`，不通过修改模块全局变量切换数据。
每份数据继承对应正式基准的配置及seed1234的70/15/15 trial划分，只使用合法trial，
Yaya mask限制reveal_radius=2.4。全部模型参数从头初始化，不读取基准的拟合参数。
第一阶段最多600轮，第二阶段从验证最佳参数重置Adam和批次随机数追加最多1000轮；
两阶段patience100，每5轮验证，超参数、初值与已有DDM一致。
初始阶段不评估TEST；最终验证选模后先检查数值，允许按既定规则加密一次，
通过后才评估TEST，再进行三个seed的完整闭环模拟。

两模型沿用各自结果根目录，新增结果按dataset隔离：

```text
initial/history/data/<dataset>/       初始阶段参数和训练状态
history/data/<dataset>/               最终参数、训练状态、预测、数值检查、比较表
history/data/<dataset>/simulation/    三seed生成数据及扩散潜在状态
figs/<dataset>/                       预测、参数、学习曲线和行为比较
```

无遗忘结果与正式非DDM比较；遗忘结果同时比较非DDM及无遗忘DDM。
高精度数值检查逐个运行，避免与并行训练争用显存。拟合中断用保存的完整状态恢复，
自然结束后已有结果跳过。TEST评估完成的结果不再参与训练。

`exploration/bayesian_dynamic_decision_race/batch/`保存运行配置、每次拟合/分析日志、
状态及既有结果hash保护清单；summary汇总十份数据的三个模型预测与次数分布。
三seed模拟共享合法trial和任务设置，max_fixations=30；基准已有模拟为seed1234，
DDM阴影为三个模拟seed范围，不是独立测试集置信区间。
AIC/BIC使用未加权TRAIN联合负对数似然和trial数；checkpoint经正则化及验证选择，
因此只能作描述性参考，不作为严格模型证据。原Xixi结果及正式基准文件不覆盖。

## 按注视次数分组的所选路径证据 / Chosen evidence by fixation count

`race/adaptive/evidence_by_length.py`比较两种DDM的真实与模拟序列。
每两个相邻注视次数为一类：0–1、2–3、4–5……，同样次数不拆分，组内人数不必相等。
真实与模拟、两种DDM使用相同的固定界限；模拟按其自身生成次数分组。
每个trial自始至终读取最终所选路径y的证据，不使用每步最大证据替代。

真实行为没有直接记录扩散证据。真实侧计算给定真实注视历史、停止区间T和所选路径y
的回顾性后验均值，模拟侧使用保存的获胜路径采样轨迹。
设a=B−E，m为存活前向分布，终点反向消息为：

\[
\psi_T(a)=\int_0^1 f(a,v_{T,y},u)\prod_{q\ne y}Q_{Tq}(u)\,du,
\qquad
\psi_j(a)=\int K_{v_{j,y}}(a,a')\psi_{j+1}(a')\,da'.
\]

K为与现有吸收扩散过滤器一致的转移核。各完整区间端点的后验均值为：

\[
\widehat E_{j,y}=B-
\frac{\int a\,m_{j,y}(a)\psi_j(a)\,da}
     {\int m_{j,y}(a)\psi_j(a)\,da},\qquad j=1,\ldots,T.
\]

证据从0开始，最终命中值为B。终点时间用获胜时间条件密度的均值T+E[u|T,y]；
模拟保留实际采样的首次越界时间。插值只连接区间端点，不代表恢复了完整Brownian轨迹。
该后验显式使用真实T和y，只用于回顾性图示，不进入训练、策略输入或预测准确率。
**终点触及B由条件定义保证，不能用来独立证明存在DDM机制。**

每份数据提供两张2×2图：行是无遗忘/有遗忘，列是真实/模拟，每条线对应一个两次数组。
原始时间版只平均该时点仍在运行的trial；保留至少10个且不少于本组5%的样本点，
因此后段样本组成会变化。进度版把每条序列映射至0–100%，所有时点使用固定组内人群。
三次模拟按生成trial合并；不是把三条组均值不加权平均。截断trial剔除并另存数量。
空组只记录数量0，不画曲线；进度图保留非空小样本组并标注n，不将其视为稳定估计。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/evidence_by_length.py --subset validation --max-workers 4
```

尚未进行最终TEST评估的数据只生成VALIDATION版本。使用相同合法验证任务，
三seed CPU模拟；不分析或评估新拟合的TEST。两模型均完成TEST及三seed模拟后，
遗忘模型的分析流程自动生成all版本，直接读取已有完整模拟数据，不重复模拟。
all也可显式执行`--subset all`；只有两模型均TEST finalized的数据才会运行。
文件在`exploration/bayesian_dynamic_decision_race/batch/evidence_by_length/<subset>/<dataset>/`，
包括原始时间及进度PNG/PDF、每组样本量/截断数、均值与逐时点分母CSV、
所选路径逐trial端点缓存和checkpoint hash。不修改原参数、回放、模拟或既有图片。

## Contrast条件的事件对齐 / Event-aligned contrast comparison

`race/adaptive/evidence_by_contrast.py`只读取已完成TEST评估及三seed模拟的条件，
两种DDM分别作图，参考数据Xixi5/Yaya20不当作第五个contrast。
每张图上两行为真实行为的推断证据及模拟的采样证据，两列为探索开始对齐和STOP对齐。
主图使用全部合法任务，另按0–1、2–3、4–5……次注视分组；组图仅纳入至少20个真实trial的条件，
至少两个条件有支持才画图。该选择只用于展示，不改变数据筛选、拟合或参数。

实线跟踪最终选中的固定路径y，不随时间替换为当前领先者；虚线为另外七条路径的均值。
证据除以每个数据集自己的拟合边界B，图例和conditions.csv同时报告原始B。
时间轴分别为t和t-t_stop，单位均为模型决策区间，不是毫秒或秒；不做时间长度归一化。
真实侧终止区间内的时间仍为条件均值，模拟侧为实际采样的首次越界时间。

真实侧新增八路径平滑。设终止区间的起始距离分布为\(m_p(a)\)，\(S_p(a,u)\)为存活概率，
\(f_p(a,u)\)为首次越界密度，定义：

\[
Q_p(u)=\int m_p(a)S_p(a,u)\,da,\qquad
F_y(u)=\int m_y(a)f_y(a,u)\,da.
\]

获胜时间密度正比于\(F_y(u)\prod_{q\ne y}Q_q(u)\)。非获胜路径p的终端反向消息为：

\[
\psi_{T,p}(a)=\int_0^1 S_p(a,u)F_y(u)
\prod_{q\notin\{y,p\}}Q_q(u)\,du,\qquad p\ne y.
\]

获胜路径沿用原来的首次越界消息。对所有路径用同一吸收转移核反向传播，
端点后验为\(m_p(a)\psi_p(a)\)归一化。终止时未选择路径的均值由吸收核的一阶矩计算，
不把它们强制设到边界，也不使用无约束高斯终点。距离一阶矩的解析式为：

\[
\int_0^\infty bK_v(a,b,u)\,db
=(a-vu)\Phi\!\left(\frac{a-vu}{\sqrt u}\right)
+(a+vu)e^{2va}\Phi\!\left(-\frac{a+vu}{\sqrt u}\right).
\]

此分析显式条件化真实T及choice，属于回顾性模型推断，不是神经活动记录或前向预测；
STOP端点的获胜证据等于B由模型保证，不能当作独立验证。
连线仅插值区间端点，不表示恢复了区间内连续Brownian轨迹。

模拟三seed按样本合并，SEM按相同trial_uid聚类。令A_i为同一任务各seed有效证据之和、
N_i为有效seed数，mu=sum A_i/sum N_i，K为当时有样本的任务数：

\[
\operatorname{SEM}(\mu)=
\frac{\sqrt{\frac{K}{K-1}\sum_i(A_i-\mu N_i)^2}}{\sum_iN_i}.
\]

真实侧每任务只有一次后验均值，此式退化为普通SEM。阴影只表示任务间均值精度，
不包含后验潜在轨迹或参数不确定性。截断trial剔除并计数；两个对齐轴均不外推，
每个时点下方报告任务数，曲线至少需要10个且不少于该曲线峰值任务数5%的样本。

输出在`exploration/bayesian_dynamic_decision_race/batch/evidence_by_contrast/`，
包含每只猴子、每种模型的PNG/PDF、按长度分组图、逐时点均值/SEM/样本数CSV、
原始边界及输入hash。独立缓存八路径后验，原有参数、回放、模拟与图不变。
后续遗忘模型完成完整分析时自动补充对应条件及比较图；未完成条件记录在dataset_status.csv。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/evidence_by_contrast.py --max-workers 4
```

画法参考Churchland、Kiani和Shadlen（2008）Fig.2（doi:10.1038/nn.2123）
与Bollimunta等（2012）Fig.1D（doi:10.1523/JNEUROSCI.5752-11.2012）。

## 跨contrast联合拟合 / Joint fitting across contrasts

`joint_race.py`新增`JointContrastRace`及`ContrastBeliefFilter`，不替换独立拟合模型。
每只猴子的五个条件共同拟合一次：Xixi使用Xixi5和BHV四个contrast，
Yaya使用Yaya20和MVB四个contrast。无contrast标注的数据作为独立reference条件，
排在c1、c0.25、c0.125、c0.0625之前，不与c1合并。两只猴子之间不共享参数。

| 参数 | 五个条件之间 |
|---|---|
| 注视43→14、路径分数28→8→8→8 | 共享全部权重与bias |
| 边界B、历史扣除rho、固定扩散尺度1 | 共享 |
| 中心精度q_near、远端比例a_far | 共享；前两者联合学习 |
| 记忆保持率r（仅遗忘版） | 共享并联合学习 |
| 观测衰减gamma | 每个条件独立学习，共五个，包括reference |

条件c下的观测核正确分类概率为：

\[
q(d,c)=\frac16+\left(q_{\rm near}-\frac16\right)
\left[a_{\rm far}+(1-a_{\rm far})(1-d/d_{\max})^{\gamma_c}\right].
\]

因此中心点q(0,c)=q_near相同，contrast只通过周边信息的衰减改变belief。
gamma不强制单调，是否符合contrast排序由数据检验；网络不额外接收contrast标签。
共享q_near和a_far是一项待验证的机制假设，不是从当前独立结果得到的事实。
参数总数分别为1001和1002（原997/998中的一个gamma换成五个），没有五份决策网络。

五个条件等权：令M_c为本次条件batch大小、Tbar_train,c为该条件TRAIN平均注视次数，
沿用原完整首次停止时刻及获胜路径似然P_i：

\[
L=\frac15\sum_c\left[
\frac{CE_{{\rm fix},c}}{M_c\bar T_{{\rm train},c}}
-\frac1{M_c}\sum_{i\in c}\log P_i+0.01\gamma_c\right].
\]

每次Adam更新取各条件128个trial，依次反传五份loss/5，最后统一裁剪梯度并更新一次。
这样不用同时保留五个扩散计算图。一个epoch执行ceil(max_c N_train,c/128)次更新；
较小条件用完一轮后重新洗牌继续，最后一批也补满，不按样本量改变条件权重。
训练平均长度只由TRAIN计算。验证分数是五个条件各自
“注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial”的算术平均，不包含gamma正则。

每个条件继承对应正式基准的配置、合法trial、Yaya r=2.4筛选及seed1234的原有划分。
所有权重从头初始化，不加载独立拟合的参数。默认Adam0.001、最多1500轮、patience100、
每5轮验证、clip5。这里一次更新包含五个条件，epoch不能直接等同于独立拟合的计算量。
`--resume`恢复当前训练状态及Adam/RNG，不把best参数和最后一轮optimizer混用；
已评估TEST的checkpoint禁止续训。TEST不参与训练或选择gamma。

新CLI和schema独立，默认目录为：

```text
exploration/bayesian_dynamic_decision_race_joint/
  figs/
    reference/                       # Xixi5 / Yaya20，同类图合并四组结果
    c1/  c0.25/  c0.125/  c0.0625/    # 同contrast的两只猴子×两种记忆设置
    summary/                         # 跨contrast综合图及共享网络参数
  xixi_bhv/no_forgetting/              # 或forgetting；Yaya为yaya_mvb
    joint_seed-1234.joblib             # 唯一联合checkpoint，包含五组split/验证指标
    training_state.pt                 # 最后一轮模型、Adam和随机数状态
    data/<dataset>/                   # TEST预测和三seed模拟
    test_metrics.csv
    simulation_counts.csv
    information_criteria.csv
```

schema为`bayesian-dynamic-decision-joint-contrast-race-v1`。条件索引与数据集名一同保存，
不通过文件排序猜测gamma对应关系。回放/模拟时构造共享参数的单条件快照并选取对应gamma，
快照不重新优化、不写成独立拟合结果。旧加载器拒绝该schema。

```bash
# 小规模正确性检查：五条件各TRAIN/VALIDATION八个trial，两轮；不写正式结果
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/fit.py --group xixi_bhv --device cpu --smoke-test
# 完整联合拟合；遗忘版增加--forgetting；Yaya使用--group yaya_mvb
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/fit.py --group xixi_bhv --device cuda
# 拟合结束后显式进入最终评估及模拟
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/analyze.py --group xixi_bhv --device cuda --finalize
# 两种变体均已完成上述检查、TEST和三seed模拟后，补全分析图；CPU按条件并行
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/report.py --group xixi_bhv --max-workers 5
# 两只猴子已有完整分析后，只读取缓存重画合并图，不重新评估或模拟
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/report.py --max-workers 3
```

分析先在五份完整VALIDATION上完成193/48对769/96数值检查；任何条件失败则统一加密
一次到385/96，不改权重和选中epoch。只有所有条件均通过才评估任何条件的TEST。
保留各条件指标，并报告其等权均值；AIC/BIC只计一次共享参数，用五条件未加权TRAIN
联合NLL及trial总数计算，仍属于非MLE checkpoint的描述性指标。
模拟仍使用相同合法任务、max_fixations=30和三个seed，保留完整首次越界过程。
已有独立拟合结果、正式非DDM结果、原始/预处理数据及正在运行的独立任务不覆盖。

`report.py`不拟合、不重新选择epoch，也不重新生成模拟。整个联合结果目录的分析只比较joint无遗忘/有遗忘两种模型及真实行为，
包括全部预测、参数、客观行为、证据轨迹、跨contrast综合图、统计表与分析缓存；
不是仅对某张准确率图生效。不加载非joint DDM或非DDM拟合结果。各条件包含同TEST准确率比较、选择混淆矩阵、按长度的
终点STOP、权重、重访和模拟证据示例。预测及终点STOP的CSV只保存对应joint模型，
不保留旧的外部模型配对比较JSON；拟合时继承基准的配置和trial划分不受此分析范围影响。
客观机制沿用现有奖励引导搜索、条件停止和选择统计，使用配对合法trial及seed1234；
次数分布和扩散证据比较使用三个模拟seed。同类图合并Xixi、Yaya和两种记忆设置：
`figs/reference/`及`figs/c1/`、`c0.25/`、`c0.125/`、`c0.0625/`按条件配对，每目录13张PNG、1份PDF。
普通图列为Xixi/Yaya、行为无遗忘/有遗忘；每个大panel保留原诊断的小panel及样本量。
1.3准确率比较、1.5按长度终点STOP改为每行一只猴子，同panel直接比较joint两种记忆设置。
`figs/summary/`包含11张PNG、3份PDF：准确率、训练历史、观测函数、共享权重、遗忘参数、
次数分布及两类contrast证据轨迹。共享网络参数只画一次，不在五个条件目录重复。
编号1.x为预测、2.x为参数、3.x为行为、4.x为证据。文件名不再按猴子或记忆设置拆分。
`figs/summary/4.1_contrast_evidence.png`合并闭环模拟与真实序列条件后验，
四行依次为模拟无遗忘、模拟有遗忘、真实历史后验无遗忘、真实历史后验有遗忘；
四列为Xixi所选/其余路径、Yaya所选/其余路径。不再单独输出4.2。主图固定同一组完成trial，从开始对齐，
停止后保持终值。4.2为时间平均漂移及均值95%CI，4.3为逐trial漂移分布。
原对齐诊断仍使用共同≥50%支持窗口；新主图展示固定人群的完整进程。

`race/joint/combined.py`从已保存的checkpoint、预测、模拟、CSV和行为缓存重画，不调用拟合、
预测评估或后验采样。全部图片在临时目录生成成功后才发布，随后清除旧的分散PNG/PDF。
图片清理仅限联合结果的`figs/`；独立DDM、正式非DDM及所有拟合参数、预测和模拟数据不改。
输出清单、完整分析范围、四个joint输入模型目录、条件配对、checkpoint哈希和显示窗口
在`batch/combined_figures.json`。训练队列的历史保护清单仅用于防止旧结果被改动，不作为分析输入。
`report.py`不指定`--group`时直接调用此流程；指定猴子时先补齐分析，双方完成后自动合并。
Combined figures pair monkeys by contrast, with memory variants in separate panels. Shared parameter
figures appear only in summary. Checkpoints, simulations and analysis tables retain their paths and values.
真实侧扩散曲线是给定真实T和choice的后验均值，不是神经记录；终点到达B由条件设定产生。
绘图完成标记让后续队列复用已经完成的分析，保留仍在运行的另一只猴子的训练。

### 联合模型的contrast轨迹 / Joint contrast trajectories

`race/joint/evidence.py`使用已有参数和三seed模拟，不重拟合或重新生成行为。
主图4.1合并闭环模拟与给定真实注视历史、停止区间T及选择路径的后验推断。
四行依次为模拟无遗忘/有遗忘、真实历史后验无遗忘/有遗忘，四列为Xixi所选/其余、Yaya所选/其余路径；
颜色和标记共同表示contrast，每panel最多五条线。reference是不同的任务条件，独立标灰。
不再输出联合contrast图的0–1、2–3等次数分层副本；单数据集的长度分析仍保留。

旧方法把真实trial的停止时间分布压成一个平均时间，再连接区间端点。这会让大量trial
集中在半整数附近退出onset平均。新版保留停止时间的后验分布：使用拟合求解器的时间
积分点、空间网格和存活转移，前向过滤/后向采样每trial的64组端点及停止时间，固定seed2026。
区间内计算未提前越界的Brownian bridge条件均值；获胜路径的末段使用首次越界bridge。
模拟侧直接使用保存的端点、获胜路径及首次越界时刻，同样计算区间内bridge均值。
没有移动平均或时间拉伸。原onset/STOP诊断不外推；新主图使用明确的停止后保持约定，
不是假设停止后继续积累。

若a=B-E_start、b=B-E_end，K0为零漂移吸收转移核，持续时间L，则内点u的距离均值为
积分z*K0(a,z,u)*K0(z,b,L-u)/K0(a,b,L)；b=0的末段把第二个K0替换成首次越界密度f0。
在端点及持续时间给定后，区间内固定漂移抵消。代码使用该积分的解析结果，并用数值积分测试。
后验采样另与原后向平滑器的端点/停止时间均值交叉验证。两半采样的最大均值差记录在缓存中。

旧onset/STOP诊断图已删除，历史CSV与缓存保留。
阴影是按任务聚类的±1 SEM：同一任务的三seed先合并，不能当成三倍独立样本。
后验采样只用于积分，不被计作额外trial；阴影不包含参数或全部潜在轨迹的不确定性。
时间单位仍为模型决策区间，不是秒。STOP端点到达1来自首次越界条件，不能独立验证机制。

主图改用固定完成trial集合的停止过程：

\[
\bar E_{c,p}(t)=\frac{1}{N_c}\sum_{i\in c}\frac{E_{i,p}(\min(t,\tau_i))}{B}.
\]

所选路径在停止后保持B，其余路径保持停止时的值。所有时点使用同一完成trial集合；
模拟截断不当作越界，不补到阈值，剔除并报告。三seed的完成重复汇总，以原任务聚类
计算SEM；支持量不随时间递减。显示范围覆盖每只猴子两变体/两来源所有完成trial的终点，
不按曲线分离程度挑窗口。该图表示群体进程，斜率不是DDM的漂移率。

4.2直接汇总每trial在决策期间的漂移：

\[
\bar v_i=\frac{\sum_{t<T_i}v_{i,t}+u_i v_{i,T_i}}{T_i+u_i},
\qquad v_{i,t}=s_{i,t}-\rho s_{i,t-1}.
\]

零次注视trial只使用初始区间漂移。真实历史先对每个后验末段时长计算比值再平均，
不能先把u换成均值。所选/其余路径分别汇总；真实历史与模拟用空心圆/实心方块。
误差线为1000次任务聚类bootstrap的95%区间；不含参数不确定性，不把三seed或64个后验
样本当作独立trial。漂移用于同一模型内contrast比较；条件间的真实任务奖励/眼动历史也可能
不同，因此不是contrast的单独因果效应。禁止用B/平均停止时间替代漂移率。

新缓存为`data/<dataset>/stopped_evidence.joblib`，包含轨迹表、逐trial漂移、样本量、截断
数量和采样半分误差。综合输出为`comparison/stopped_evidence.csv`、`drift_speed.csv`及方法JSON。
这些分析不覆盖原bridge缓存、参数、训练状态、预测或模拟。只重算新增统计：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/evidence.py --stopped-process --max-workers 10
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/report.py --max-workers 3
```

方法参考[Churchland等，2008](https://doi.org/10.1038/nn.2123)的onset/反应对齐，
[Hanks等，2011](https://doi.org/10.1523/JNEUROSCI.5613-10.2011)对终止trial流失的处理，
以及[Hanks等，2014](https://doi.org/10.7554/eLife.02260)的早期存活比例窗口。
这里借鉴对齐与控制流失的方法；当前曲线是模型推断，不等同于这些论文的神经放电率。
各contrast由周边视觉观测核影响belief，不能预设其证据斜率像固定运动相干性任务一样严格排序。

The joint figures use first-passage bridge conditional means, integrating over posterior stopping
 times rather than ending each observed trajectory at its mean stopping time. Saved simulation
endpoints and decisions remain unchanged. The main onset plots now keep a fixed completed-trial cohort and hold all path endpoints after
STOP. They show population progress, not instantaneous drift. A separate plot reports each trial's
time-averaged drift, including its partial terminal interval, with task-bootstrap 95% CIs. The original
survivor-conditioned onset/STOP plots remain as diagnostics (>=50% support). STOP alignment is
retrospective, and boundary convergence is imposed. Shading is task-clustered
SEM, not posterior-path or parameter uncertainty. No smoothing filter or forced contrast ordering.

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/evidence.py --group xixi_bhv --max-workers 5
```

缓存为各`data/<dataset>/bridge_evidence.joblib`，综合表和方法配置为
`<group>/comparison/bridge_evidence.{csv,json}`。checkpoint hash变化时才重算缓存；
采样数或seed改变也重算。独立拟合的历史对齐图及数据不修改。

### 等待当前批次后自动运行 / Dependent batch

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/run.py --device cuda --max-workers 3
```

此队列只在独立DDM批次全部成功结束且进程锁释放后启动；仅训练结束但分析仍在运行时继续等待。
旧批次失败或退出但状态未完成时，队列报错并保持新拟合未启动。不会重启或改写旧批次。
旧结果原位保留，并在启动前记录hash清单，联合流程结束后再核对。
依次排入Xixi无遗忘、有遗忘、Yaya无遗忘、有遗忘四个任务，最多三个GPU训练并行。
各任务从头拟合，默认上限1500、patience100；所有训练完成后顺序执行数值检查、TEST、
三seed模拟和画图。新队列状态、日志及旧结果清单保存在联合结果根目录`batch/`下。

联合综合图4.3显示逐trial平均漂移分布：真实历史后验均值与seed1234模拟一一配对，截断任务两侧同时排除。点为均值，粗线25–75%、细线5–95%分位范围，非均值置信区间；小提琴显示跨trial分布，不显示区间内Brownian噪声。4.2为三seed任务聚类bootstrap均值95%CI。计数与统计保存在batch/drift_distribution_*.csv。

当前joint证据可视化仅保留：summary/4.1_contrast_evidence、4.2_drift_speed、4.3_drift_distribution；各contrast目录4.1_evidence_trajectories、4.2_chosen_evidence_by_time。删除进度归一化及旧onset/STOP综合诊断图，保留原拟合、模拟与分析缓存。

用户新增c0.0625的4.2_chosen_evidence_by_time_exact_stopped对照版本：按精确T分组（宽度1），固定组内trial，停止后所选证据保持B，E/B归一化，区间使用吸收bridge条件均值。真实历史对64次停止时间后验采样积分；模拟三seed按任务聚类计算均值SEM（仅保存在统计中）、截断剔除，组别按各自T确定。每组画到T+1.5，包含停止后平台，所有小样本组保留并标n。新版阴影改为逐trial条件均值的10–90%分位数，模拟按三seed完成重复汇总，n=1不画带；不是均值CI或完整扩散噪声。保存逐trial轨迹缓存以便直接重画。原4.2保留便于对照，不改参数和模拟。入口race/joint/length_stopped.py，新增独立缓存exact_length_stopped.joblib。

### A/B/C候选实验

新增独立候选模块 `race_candidates.py` 与 `race/candidates/` CLI；现有结果保留。
A同时改为注视99→14、DDM84→8→8→8；B为注视43→32→16→14、DDM28→8→8→8→8，隐藏tanh；
C以4条离散随机观测历史训练、32条验证，straight-through Gumbel-Softmax温度0.5，
反向近似有偏。所有候选沿用Xixi五条件joint无遗忘设置，从头初始化。
概率按已发生的继续/注视做因果历史加权，不先平均belief；独立schema及输出目录，
TEST前检查采样数与网格。三候选已完成Xixi五条件的1500轮拟合、数值检查、
TEST评估及三seed模拟，最佳epoch分别为1470、1480、1485。
A/B另完成与joint同口径的完整可视化，各76张PNG、9份PDF；C保留基础分析图，
尚未生成感知历史边际化后的完整证据后验图。全部旧结果保持不变。
详见 [race_candidates.md](race_candidates.md)。
