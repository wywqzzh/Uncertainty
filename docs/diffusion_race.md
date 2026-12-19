# 跨contrast联合F8-8八路径扩散决策模型

只保留每猴五条件联合拟合的有遗忘结果；正式非DDM基准单独保留。
2026-11-25已删除无遗忘DDM的入口、专属测试、checkpoint、预测、模拟和统计数据。
既有两种记忆设置的对比图片及slides暂时保留为静态历史材料；下述绘图入口只读取有遗忘结果。
[扩散模型](../src/uncertainty/models/diffusion.py)提供 F8-8 竞争与条件共享，[求解器](../src/uncertainty/models/first_passage.py)计算首次越界，[模拟模块](../src/uncertainty/simulation/diffusion.py)负责区间采样和状态读写。
[联合训练](../src/uncertainty/training/diffusion.py)与[证据分析](../analysis/evidence/)共用同一套模型。

### 模拟状态

当前状态由八个数值数组和版本号组成。新模拟与对应的行为表放在同一目录。对于原有的 30 份归档，`state_path` 按原文件相对路径定位 `data/simulation/diffusion/` 下的 `adaptive_state_seed-*.npz`。这些副本额外保存源文件的 SHA-256。分析过程使用 `allow_pickle=False`，无需安装老版本模型。

迁移工作区时需一同复制该目录。若仅有原始归档，可在能读取原件的对应历史环境中运行以下一次性导出。仅用于本项目可信的模拟文件，已有输出不会被覆盖。

```python
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np

archive = Path("exploration/bayesian_dynamic_decision_race_joint")
for source in archive.rglob("adaptive_state_seed-*.joblib"):
    arrays = vars(joblib.load(source))
    assert all(isinstance(a, np.ndarray) and not a.dtype.hasobject for a in arrays.values())
    target = Path("data/simulation/diffusion") / source.relative_to(archive).with_suffix(".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        np.savez_compressed(stream, **arrays, schema=1, source_sha256=sha256(source.read_bytes()).hexdigest())
    with np.load(target, allow_pickle=False) as saved:
        for key, original in arrays.items():
            a = saved[key]
            assert a.shape == original.shape and a.dtype == original.dtype
            assert a.tobytes() == original.tobytes()
```

## 机制 / Mechanism

保留实际BHV几何、14节点六类categorical belief及中心初始观察；联合拟合包含可学习的记忆保持率r。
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
五条件共享驱动和注视参数，只有gamma按条件区分，总参数1002（含共享记忆保持率r）。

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

训练默认193点0–40距离网格、48点获胜时间积分；完整VALIDATION以769点0–80、96点积分核查。
最大STOP/choice概率差须低于.005、尾部比例低于1e-6；必要时在首次TEST前统一加密一次，
不改变权重或重选epoch；仍失败则阻止TEST。各保留checkpoint记录实际网格和核查结果。

模拟反演解析首次越界CDF，取八条路径最早越界时间；存活证据从同一吸收核采样。
不以STOP概率0.5阈值代替随机首次越界。最多30次注视，未自主停止的trial标记截断，
并选择距离边界最近路径。只输入真实奖励设置，不读取真实动作、终点或choice。
轨迹图连线展示区间端点，不代表完整Brownian轨迹。


## 跨contrast联合拟合 / Joint fitting across contrasts

联合拟合与逐条件回放共用 `models/diffusion.py` 的 `DiffusionRace` 和 `models/belief.py` 的 `Belief`。当前只保留联合拟合，逐条件结果及拟合入口已删除。
每只猴子的五个条件共同拟合一次：Xixi使用Xixi5和BHV四个contrast，
Yaya使用Yaya20和MVB四个contrast。无contrast标注的数据作为独立reference条件，
排在c1、c0.25、c0.125、c0.0625之前，不与c1合并。两只猴子之间不共享参数。

| 参数 | 五个条件之间 |
|---|---|
| 注视43→14、路径分数28→8→8→8 | 共享全部权重与bias |
| 边界B、历史扣除rho、固定扩散尺度1 | 共享 |
| 中心精度q_near、远端比例a_far | 共享；前两者联合学习 |
| 记忆保持率r | 共享并联合学习 |
| 观测衰减gamma | 每个条件独立学习，共五个，包括reference |

条件c下的观测核正确分类概率为：

\[
q(d,c)=\frac16+\left(q_{\rm near}-\frac16\right)
\left[a_{\rm far}+(1-a_{\rm far})(1-d/d_{\max})^{\gamma_c}\right].
\]

因此中心点q(0,c)=q_near相同，contrast只通过周边信息的衰减改变belief。
gamma不强制单调，是否符合contrast排序由数据检验；网络不额外接收contrast标签。
共享q_near和a_far是一项机制假设，不由参数共享本身证明。
参数总数为1002，没有五份决策网络。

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

每个条件使用与正式基准相同的任务配置、合法 trial 和 Yaya r=2.4 筛选。由处理后数据按 seed 1234 重建划分，核对训练及验证 ID 摘要，初始化无需读取非 DDM 权重文件。
所有权重从头初始化，不加载其他模型参数。默认Adam0.001、最多1500轮、patience100、
每5轮验证、clip5。这里一次更新包含五个条件，epoch不能直接等同于独立拟合的计算量。
`--resume`恢复当前训练状态及Adam/RNG，不把best参数和最后一轮optimizer混用；
已评估TEST的checkpoint禁止续训。TEST不参与训练或选择gamma。

新实验写入 `data/fits/diffusion/`。旧拟合和图保留以下只读归档结构。

```text
exploration/bayesian_dynamic_decision_race_joint/
  figs/
    reference/                       # Xixi5 / Yaya20；旧两变体图片暂存
    c1/  c0.25/  c0.125/  c0.0625/    # 新生成图只含同contrast的两只猴子
    summary/                         # 跨contrast综合图及共享网络参数
  xixi_bhv/forgetting/                 # Yaya为yaya_mvb/forgetting
    joint_seed-1234.joblib             # 唯一联合checkpoint，包含五组split/验证指标
    training_state.pt                 # 最后一轮模型、Adam和随机数状态
    data/<dataset>/                   # TEST预测和三seed模拟
    test_metrics.csv
    simulation_counts.csv
    information_criteria.csv
```

schema为`bayesian-dynamic-decision-joint-contrast-race-v1`。条件索引与数据集名一同保存，
不通过文件排序猜测gamma对应关系。回放/模拟时构造共享参数的单条件快照并选取对应gamma，
快照不重新优化、不写成独立拟合结果。

```bash
# 小规模正确性检查：五条件各TRAIN/VALIDATION八个trial，两轮；不写正式结果
PYTHONPATH=src:. python -m scripts.legacy.diffusion.fit --group xixi_bhv --device cpu --smoke-test
# 完整有遗忘联合拟合；Yaya使用--group yaya_mvb
PYTHONPATH=src:. python -m scripts.legacy.diffusion.fit --group xixi_bhv --device cuda
# 仅在获准评估 TEST 后使用。验证回放请用 scripts/verify.py --model-id 2 --replay
PYTHONPATH=src:. python -m analysis.evidence.analyze --group xixi_bhv --output data/fits/diffusion --device cuda --finalize
# 下列报告命令默认指向历史归档。处理新实验时指定 --output data/fits/diffusion
PYTHONPATH=src:. python -m analysis.evidence.report --group xixi_bhv --max-workers 5
# 两只猴子已有完整分析后，只读取缓存重画合并图，不重新评估或模拟
PYTHONPATH=src:. python -m analysis.evidence.report --max-workers 3
```

分析先在五份完整VALIDATION上完成193/48对769/96数值检查；任何条件失败则统一加密
一次到385/96，不改权重和选中epoch。只有所有条件均通过才评估任何条件的TEST。
保留各条件指标，并报告其等权均值；AIC/BIC只计一次共享参数，用五条件未加权TRAIN
联合NLL及trial总数计算，仍属于非MLE checkpoint的描述性指标。
模拟仍使用相同合法任务、max_fixations=30和三个seed，保留完整首次越界过程。
正式非DDM结果及原始/预处理数据不覆盖。

`report.py`不拟合、不重新选择epoch，也不重新生成模拟。当前分析只比较joint有遗忘模型及真实行为，
包括全部预测、参数、客观行为、证据轨迹、跨contrast综合图、统计表与分析缓存；
不是仅对某张准确率图生效。不加载非joint DDM或非DDM拟合结果。各条件包含同TEST准确率比较、选择混淆矩阵、按长度的
终点STOP、权重、重访和模拟证据示例。预测及终点STOP的CSV只保存对应joint模型，
不保留旧的外部模型配对比较JSON；拟合时使用的共享配置和 trial 划分不受此分析范围影响。
客观机制沿用现有奖励引导搜索、条件停止和选择统计，使用配对合法trial及seed1234；
次数分布和扩散证据比较使用三个模拟seed。新生成的同类图合并Xixi、Yaya：
`figs/reference/`及`figs/c1/`、`c0.25/`、`c0.125/`、`c0.0625/`按条件配对，每目录13张PNG、1份PDF。
普通图列为Xixi/Yaya；每个大panel保留原诊断的小panel及样本量。
1.3准确率比较、1.5按长度终点STOP改为每行一只猴子，只显示有遗忘joint结果。
`figs/summary/`包含11张PNG、3份PDF：准确率、训练历史、观测函数、共享权重、遗忘参数、
次数分布及两类contrast证据轨迹。共享网络参数只画一次，不在五个条件目录重复。
编号1.x为预测、2.x为参数、3.x为行为、4.x为证据。文件名不再按猴子或记忆设置拆分。
`figs/summary/4.1_contrast_evidence.png`合并闭环模拟与真实序列条件后验，
两行依次为模拟、真实历史后验；
四列为Xixi所选/其余路径、Yaya所选/其余路径。不再单独输出4.2。主图固定同一组完成trial，从开始对齐，
停止后保持终值。4.2为时间平均漂移及均值95%CI，4.3为逐trial漂移分布。
原对齐诊断仍使用共同≥50%支持窗口；新主图展示固定人群的完整进程。

`analysis/evidence/combined.py`从已保存的checkpoint、预测、模拟、CSV和行为缓存重画，不调用拟合、
预测评估或后验采样。全部图片在临时目录生成成功后才发布，随后清除旧的分散PNG/PDF。
图片清理仅限联合结果的`figs/`；正式非DDM及所有保留的拟合参数、预测和模拟数据不改。
输出清单、完整分析范围、两个joint输入模型目录、条件配对、checkpoint哈希和显示窗口
在`batch/combined_figures.json`。训练入口保护正式非DDM结果，不依赖已删除的逐条件DDM批次。
`report.py`不指定`--group`时直接调用此流程；指定猴子时先补齐分析，双方完成后自动合并。
Combined figures pair monkeys by contrast, using the retained forgetting variant. Shared parameter
figures appear only in summary. Checkpoints, simulations and analysis tables retain their paths and values.
真实侧扩散曲线是给定真实T和choice的后验均值，不是神经记录；终点到达B由条件设定产生。
绘图完成标记让后续队列复用已经完成的分析，保留仍在运行的另一只猴子的训练。

### 联合模型的contrast轨迹 / Joint contrast trajectories

`analysis/evidence/evidence.py`使用已有参数和三seed模拟，不重拟合或重新生成行为。
主图4.1合并闭环模拟与给定真实注视历史、停止区间T及选择路径的后验推断。
两行依次为模拟、真实历史后验，四列为Xixi所选/其余、Yaya所选/其余路径；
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
PYTHONPATH=src:. python -m analysis.evidence.evidence --stopped-process --max-workers 10
PYTHONPATH=src:. python -m analysis.evidence.report --max-workers 3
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
PYTHONPATH=src:. python -m analysis.evidence.evidence --group xixi_bhv --max-workers 5
```

缓存为各`data/<dataset>/bridge_evidence.joblib`，综合表和方法配置为
`<group>/comparison/bridge_evidence.{csv,json}`。checkpoint hash变化时才重算缓存；
采样数或seed改变也重算；不改已有联合拟合参数与模拟。

### 完整运行

```bash
PYTHONPATH=src:. python -m analysis.evidence.pipeline --device cuda --max-workers 3
```

直接排入Xixi、Yaya两项有遗忘联合拟合，可用两个训练进程并行。
已有完成结果自动复用；不等待或启动逐条件DDM拟合。参数默认1500轮、patience100，
默认到验证为止。经明确授权并指定 `--finalize-test` 后，才执行数值核查及后续 TEST、三 seed 模拟和画图。正式非DDM参数与图片受hash保护。
状态和日志位于联合结果的batch/目录。

联合综合图4.3显示逐trial平均漂移分布：真实历史后验均值与seed1234模拟一一配对，截断任务两侧同时排除。点为均值，粗线25–75%、细线5–95%分位范围，非均值置信区间；小提琴显示跨trial分布，不显示区间内Brownian噪声。4.2为三seed任务聚类bootstrap均值95%CI。计数与统计保存在batch/drift_distribution_*.csv。

当前joint证据可视化仅保留：summary/4.1_contrast_evidence、4.2_drift_speed、4.3_drift_distribution；各contrast目录4.1_evidence_trajectories、4.2_chosen_evidence_by_time。删除进度归一化及旧onset/STOP综合诊断图，保留原拟合、模拟与分析缓存。

用户新增c0.0625的4.2_chosen_evidence_by_time_exact_stopped对照版本：按精确T分组（宽度1），固定组内trial，停止后所选证据保持B，E/B归一化，区间使用吸收bridge条件均值。真实历史对64次停止时间后验采样积分；模拟三seed按任务聚类计算均值SEM（仅保存在统计中）、截断剔除，组别按各自T确定。每组画到T+1.5，包含停止后平台，所有小样本组保留并标n。新版阴影改为逐trial条件均值的10–90%分位数，模拟按三seed完成重复汇总，n=1不画带；不是均值CI或完整扩散噪声。保存逐trial轨迹缓存以便直接重画。原4.2保留便于对照，不改参数和模拟。入口analysis/evidence/length_stopped.py，新增独立缓存exact_length_stopped.joblib。
