# F8-8 八路径扩散决策模型 / Eight-path diffusion race

唯一保留的DDM为997参数F8-8；正式1339参数非DDM基准单独保留。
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
