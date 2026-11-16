# AGENTS.md

本仓库在 `src/uncertainty/bayesian_dynamic_decision/` 维护贝叶斯动态决策模型，仅保留非DDM基准、F8-8无遗忘/有遗忘和可接受度＋探索收益候选，以简洁、可复现和数值正确为准。

## 基准模型设置

- 无遗忘节点 categorical belief，14个节点、每点6类价值，先中心观察再递归更新。
- 注视：14个节点均值＋14个归一化熵＋15维上一位置one-hot，43→14线性。
- STOP：前28个节点特征，独立28→16（tanh）→2；隐藏层有bias、输出层无bias，不读取时间或位置。
- 选择：终点28个节点统计，28→8线性，无输出bias，权重从零初始化。
- 全部观测、注视、STOP、选择参数联合训练，总参数1339，张量为float64。
- loss为注视CE/(batch大小×TRAIN平均注视次数)＋完整停止时刻NLL/trial＋choice CE/trial＋0.01gamma。没有类别加权、时间项或margin。

主线只实现上述模型。当前基准数据为Xixi_mask_bhv四份、Yaya_mask_mvb四份、Xixi5_dedup与Yaya20_dedup，共十份；Xixi5不是Xixi15。新结构从头拟合，禁止把旧checkpoint改标签后沿用。清理保留结果时保持参数、回放输出、loss与指标数值一致。

另保留唯一的八路径DDM F8-8：`adaptive_race.py`中的`AdaptiveBoundaryRace`，997参数。
28个节点均值/归一化熵→8(tanh)→8(tanh)→8产生分数s，漂移为
`s_t-rho*s_(t-1)`，初始前一分数为0，rho共享且联合学习。
只有一个跨trial、路径和区间共享的可学习固定边界`softplus(beta)`；没有边界网络
或独立STOP/choice分类器。八条Brownian扩散尺度固定1、无泄漏，首次越界同时
决定STOP和路径。注视43→14线性，q_near平滑有界联合学习，全部float64。
每次注视决策区间长度1，不表示真实一秒；belief在区间内固定。
`race.py`保留公共吸收扩散求解器，`race_simulation.py`保留区间采样与结果结构。
CLI为`race/adaptive/fit.py`、`analyze.py`和批量入口`run.py`，没有结构搜索脚本。
保留原schema `bayesian-dynamic-decision-race-simplification-v1`及序列化路径，
加载器只接受F8-8。唯一DDM结果在`exploration/bayesian_dynamic_decision_race/`，
`history/data/`存参数、训练状态、回放、指标与三seed模拟，`figs/`存图。

保留续训后第1320轮最佳参数，1420轮触发patience100。最初600轮后从第595轮
最佳参数重置Adam续训，上限1595轮，seed1234、划分及loss不变，TEST不选epoch。
训练与当前回放为193点0–40、48点积分；全VALIDATION以769点0–80、96点积分
检查，通过后才评估TEST。TEST注视63.34%、整体STOP91.49%、终点STOP58.96%、
choice56.02%；三seed模拟次数Wasserstein为0.076–0.107、平均0.09570，无截断。
描述性AIC65296.98、BIC71435.02，checkpoint非MLE；只验证一个条件及一个训练seed。
该唯一DDM不替换正式非DDM基准；清理保持参数、训练状态、loss、回放及模拟数值一致。
详见`docs/diffusion_race.md`。

新增跨contrast联合DDM，入口为`race/joint/fit.py`和`analyze.py`，独立schema
`bayesian-dynamic-decision-joint-contrast-race-v1`，默认输出
`exploration/bayesian_dynamic_decision_race_joint/<group>/<no_forgetting|forgetting>/`。
每只猴子单独拟合五个条件：Xixi BHV四个contrast＋Xixi5，Yaya MVB四个contrast＋Yaya20。
无contrast标注的数据单独命名reference，排在第一位，有自己的gamma，不与c1合并。
共享q_near、a_far、注视网络、F8-8分数网络、边界、rho及可选记忆保持率r，
只有五个gamma按条件独立学习，不强制单调。参数1001/1002，从头初始化。
每次Adam更新等权汇总五个条件各128个TRAIN trial的梯度，各用自己的TRAIN平均
注视次数归一化注视loss，gamma正则为0.01*mean(gamma)。小条件用完后重新洗牌，
一个epoch的步数为ceil(最大条件TRAIN trial数/128)，不拼接数据后按数据量加权。
沿用各条件基准trial划分；验证选模为五条件预测NLL的等权均值。只在五个条件全部
通过数值检查后才打开TEST，允许在此前统一加密一次，固定原参数及选中epoch。
条件快照仅用于回放和模拟，不作为独立拟合checkpoint保存；原独立拟合结果保留。
CPU `--smoke-test`只用TRAIN/VALIDATION各8个trial，不保存正式结果、不评估TEST。
`race/joint/run.py`等待独立批次`batch/status.json=complete`且进程锁释放后启动，
先保存旧结果hash清单，再运行两只猴子×有无遗忘共四个联合拟合，GPU最多三个并行。
当前独立批次必须完成拟合、数值检查、TEST、模拟和画图；失败则不启动后续拟合。
新联合拟合默认最多1500epoch、patience100，全部训练结束后逐个评估及模拟，旧结果保留原位。
用户可要求先分析已经完成的猴子：先用`joint/analyze.py --finalize`完成两变体各五条件
数值检查、TEST和三seed模拟，再用`joint/report.py --group xixi_bhv --max-workers 5`
生成全部诊断、客观行为及证据对齐图。两只猴子完成后，`joint/report.py --max-workers 3`
或`joint/combined.py --max-workers 3`只读取已有分析，合并同类图。
联合`figs/reference/`、`c1/`、`c0.25/`、`c0.125/`、`c0.0625/`按contrast配对Xixi/Yaya，
每图列区分猴子、行区分无遗忘/有遗忘（大panel内部保留原诊断）。`figs/summary/`为综合图，
跨contrast共享的权重及遗忘参数只在这里画一次。共77张PNG、9份PDF，不保留拆分副本。
文件名以1.x预测、2.x参数、3.x行为、4.x证据编号，猴子和变体写在panel标题中。
整个`bayesian_dynamic_decision_race_joint/`的分析仅包含joint无遗忘/有遗忘与真实行为，
范围覆盖全部预测、参数、客观行为、证据轨迹、跨contrast综合图及配套统计和缓存，
不加载或展示非joint DDM、非DDM结果；此规则不限于某张比较图。1.3准确率、
1.5按长度终点STOP为每行一只猴子，同panel比较两变体；配套CSV不含外部模型，
旧外部模型paired_terminal_comparison.json删除。拟合仍沿用基准配置和划分。
checkpoint、模拟、CSV和缓存保持原位。后续队列复用完成标记，不重开TEST或改动另一猴子训练。

联合contrast综合图由`race/joint/evidence.py`生成，`report.py`自动调用。主图4.1合并模拟与真实历史条件后验，四行依次为模拟无遗忘、模拟有遗忘、
真实历史后验无遗忘、真实历史后验有遗忘；四列为Xixi所选/其余及Yaya所选/其余路径。
主图从开始对齐，固定同一组完成trial，停止后保持所有路径的终值；所选保持在B，
其余保持停止时的证据。这是群体进程，不把均值斜率解释为漂移率，不重新拉伸时间。
截断模拟不补到B，剔除并报告数量；三seed以任务聚类。4.2直接比较每trial的
时间平均漂移integral(v)/tau，计入末段时长，对后验tau先算比值再积分，任务bootstrap95%CI。
删除其他joint综合证据图；每个条件只保留4.1示例轨迹与4.2按注视次数分组的原始时间轨迹。
采用吸收Brownian bridge内点条件均值，真实侧对后验首次越界时间积分（64次分层采样），
不能再把停止时间压成均值后插值。reference单独标色。
保留完整CSV、每时点支持量及采样误差，三seed按任务聚类SEM。时间不是秒；后验条件包含
真实T和choice、端点到B为条件设定。联合图不再按次数输出大批contrast分层副本。
新增stopped_evidence.joblib及stopped_evidence.csv、drift_speed.csv；原bridge缓存与CSV不改。
只新增分析缓存，不改参数/模拟/旧独立结果；详见`docs/diffusion_race.md`。

用户授权新增单一belief遗忘实验：`ForgettingBeliefFilter`在每次观测前执行
`b_minus = r*b + (1-r)*prior`，r初始0.99、跨节点/trial共享、联合学习并投影到[0,1]。
r=1精确恢复原模型；初始先验不含记忆，padding不衰减已保存状态。
DDM网络、历史扣除、固定边界及loss不变，参数998；原997参数DDM和正式基准保留。
`fit.py --forgetting`只能从头拟合并指定独立输出，schema为
`bayesian-dynamic-decision-forgetting-race-v1`。结果在
`exploration/bayesian_dynamic_decision_race_forgetting/`，同一Xixi c0.0625、seed1234及划分，
先最多600轮，再从验证最佳参数重置Adam追加最多1000轮，patience100。
只有验证选定参数并通过数值检查后才评估TEST，之后在相同合法任务上进行三seed模拟。
遗忘目前以注视次数计时，不解释为真实秒数；扩散证据E本身不加泄漏。
遗忘实验已完成：初始600轮最佳590，续训835轮后在编号1425触发patience100，最佳1325。
r=0.90089、无新观测半衰期6.64次注视，q_near=0.99948、rho=0.62064。
验证选模使用193/48网格，预TEST检查STOP最大误差0.00718未通过，按预定规则加密
为385点0–40、96点积分，参数及选中epoch不变，通过后才评估TEST。
TEST注视63.61%、整体STOP92.49%、终点STOP61.10%、choice54.95%，预测NLL3.68655。
三seed次数Wasserstein平均0.12501、无截断，尾部略重；相比原模型有收益及退步，
终点提升的配对trial bootstrap区间含0，不自动替换原997参数结果。

两种DDM已支持十份基准数据。`fit.py`和`analyze.py`用`--dataset`选择数据集；
`race/adaptive/run.py --device cuda --max-workers 3`默认拟合其余九份，共18次独立拟合。
每次从头最多600轮，再从验证最佳参数重置Adam追加最多1000轮，patience100，
继承相应正式基准的配置和trial划分，不加载其参数。初始阶段不读取TEST。
两模型分别保存在原结果根目录，`initial/history/data/<dataset>/`为初始阶段，
`history/data/<dataset>/`为最终参数、训练状态、评估、数值检查及三seed模拟，
`figs/<dataset>/`为图片。状态和训练曲线按数据集保存，避免并行覆盖；
`bayesian_dynamic_decision_race/batch/`保存调度日志、保护清单和三模型汇总。
数值检查沿用193/48对769/96，必要时TEST前加密一次；检查失败不评估TEST。
已有Xixi c0.0625及正式非DDM结果受hash清单保护，不重拟合或重画。

`race/adaptive/evidence_by_length.py`按固定宽度2分组：0–1、2–3、4–5……，
真实和模拟、两种DDM共用同一组界限，按各自次数分组。默认只分析已完成拟合的VALIDATION，
CPU计算，不提前分析或评估新模型TEST。真实侧为给定真实T和所选路径的扩散后验均值，
由存活前向分布和首次越界获胜的反向消息计算；这是回顾性平滑，不是前向预测或神经记录。
模拟侧取最终获胜路径的采样证据；三seed合并，截断trial剔除并单独计数。
原始时间版按仍在运行trial求均值，另保留0–100%进度对齐版固定平均人群。
终点到达B来自停止条件，不能作为DDM机制的独立证据；插值只连接区间端点。
结果在`bayesian_dynamic_decision_race/batch/evidence_by_length/<subset>/<dataset>/`，
包括PNG/PDF、均值/样本数CSV及逐trial轨迹。两模型TEST和模拟完成后，
遗忘模型的`analyze.py`自动补全all版本，使用已有全任务模拟，不改任何参数、loss或选模。

`race/adaptive/evidence_by_contrast.py`比较已完成TEST和三seed模拟的contrast条件。
按探索开始和STOP两种时间对齐，实线为最终所选路径，虚线为其余七条路径的均值；
真实侧为给定真实停止区间和choice的八路径后验均值，模拟侧直接读取采样证据。
以E/B归一化并在图例及CSV报告原边界；STOP端点到边界属于条件设定，不能独立验证模型。
阴影为按任务聚类的±1 SEM，三seed不作为独立任务；不包含潜在轨迹及参数不确定性。
保留各时点样本数、不外推，另按每两次注视分组，至少两个contrast各有20个真实trial才画组图。
不重拟合、不重新生成模拟、不改已有结果。图与CSV在`batch/evidence_by_contrast/`，
Yaya等尚未完成的条件跳过；后续遗忘模型完成分析时自动补充该数据及已缓存条件的比较图。

任务几何已纠正为实际BHV布局（末端边水平/垂直），预处理、模型与模拟共用 `make_geometry(scale, layout="bhv")`。历史tilted拟合不适用于真实任务，须从头重拟合并另存，不覆盖历史文件。节点编号与路径顺序不变。

## 开发原则

1. 恪守KISS，避免不必要的抽象、防御和兼容层。
2. 以当前代码和可验证数值为依据；数学、边界、loss或任务定义变更必须同步文档与数值测试。
3. 未明确要求时不使用多agent。GPU并行指独立数据集拟合，不指agent并行。
4. 模型放在src主线包；CLI、配置、文件读写放在scripts。

## 目录与运行

```text
src/uncertainty/task/                   几何与trial验证
src/uncertainty/bayesian_dynamic_decision/
  belief.py                            观测核与belief更新
  data.py                              TrialBatch到torch转换
  model.py                             三套固定读出及联合loss
  checkpoint.py                        唯一schema及参数加载
  simulation.py                        闭环模拟
scripts/data/                          原始数据处理与眼动质控
scripts/descriptive/bayesian_dynamic_decision/
  run.py                               完整拟合、绘图、模拟和机制分析
  fit.py                               单seed拟合，可按数据集并行
  plot.py                              每份数据的预测与参数诊断
  summary.py                           Xixi BHV、Yaya BHV、Yaya MVB三组综合图
  simulate.py                          全部合法配对trial的模拟
  mechanism/                           客观与模型内部机制分析
```

使用conda BayesianBrain环境：

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda --max-workers 3 --split-method trial --yaya-reveal-radius 2.4
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

当前正式设置为seed1234、合法trial汇集后随机70/15/15划分、Yaya mask仅reveal_radius=2.4；运行时显式传入 `--split-method trial --yaya-reveal-radius 2.4`。CLI保留session划分作为其他评价方式。batch128、Adam lr0.001、最多1500epoch、patience100、梯度裁剪5。验证分数为注视NLL/事件＋停止时刻NLL/trial＋选择NLL/trial；测试不参与选模。已有结果默认跳过，--overwrite才覆盖。

正式数据根目录为 `data/bayesian_dynamic_decision/`，图片根目录为 `figures/bayesian_dynamic_decision/`。当前十份新基准使用实际BHV几何，GPU最多三个数据集并行拟合。完整流程后每份14张图，`summary/dataset_status.csv`记录状态。旧活动模型结果在本轮全部验证完成后删除；既有bak受保护，不参加汇总。

checkpoint为 `<dataset>/<dataset>_seed-1234.joblib`，训练历史保存在其中；随机模拟位于 `<dataset>/simulation/stochastic_maxfix-30_seed-1234.joblib`，两类机制指标在 `observable/` 和 `model_based/`。综合表与图在各根目录的 `summary/`；`provenance/run.json`保存配置及输入hash。综合图分为Xixi BHV、Yaya BHV、Yaya MVB三组，各批次独立统计；每类预测热图合为三行一张。两组Yaya的参考条件共享同一个Yaya20结果。默认拟合列表仍为十份，补充Yaya BHV四份通过`--datasets`指定。文件名前缀1.x为预测、2.x为参数、3.x为客观机制、4.x为模型内部机制。schema为 `bayesian-dynamic-decision-node-choice-mlp-stop-v1`。

## 数据与保护范围

1. 外部有效fixation为1..14；中心为几何索引0，不进入有效fixation序列。
2. node_values长度14，chosen_path为长度3的合法路径，不改变路径顺序或真实BHV几何。
3. trial长度不同；padding必须mask，零注视trial只训练STOP与choice。
4. 仅使用choice_valid=True的trial拟合；模拟与机制分析使用同一批合法任务，机制只保留all口径。
5. 文件操作用pathlib.Path；随机过程暴露seed。
6. `data/raw/`、`data/processed/`不随模型清理修改；bak/保留并由Git忽略。不提交缓存、临时文件或拟合输出。
7. 模型不写本地路径。交付前运行相关测试、检查CLI和文档，并说明未能完成的验证。

联合综合图4.3显示逐trial平均漂移分布：真实历史后验均值与seed1234模拟一一配对，截断任务两侧同时排除。点为均值，粗线25–75%、细线5–95%分位范围，非均值置信区间；小提琴显示跨trial分布，不显示区间内Brownian噪声。4.2为三seed任务聚类bootstrap均值95%CI。计数与统计保存在batch/drift_distribution_*.csv。

当前joint证据可视化仅保留：summary/4.1_contrast_evidence、4.2_drift_speed、4.3_drift_distribution；各contrast目录4.1_evidence_trajectories、4.2_chosen_evidence_by_time。删除进度归一化及旧onset/STOP综合诊断图，保留原拟合、模拟与分析缓存。

用户新增c0.0625的4.2_chosen_evidence_by_time_exact_stopped对照版本：按精确T分组（宽度1），固定组内trial，停止后所选证据保持B，E/B归一化，区间使用吸收bridge条件均值。真实历史对64次停止时间后验采样积分；模拟三seed按任务聚类计算均值SEM（仅保存在统计中）、截断剔除，组别按各自T确定。每组画到T+1.5，包含停止后平台，所有小样本组保留并标n。新版阴影改为逐trial条件均值的10–90%分位数，模拟按三seed完成重复汇总，n=1不画带；不是均值CI或完整扩散噪声。保存逐trial轨迹缓存以便直接重画。原4.2保留便于对照，不改参数和模拟。入口race/joint/length_stopped.py，新增独立缓存exact_length_stopped.joblib。

可接受度＋探索收益模型仅保留共享可学习delta、局部确认的版本。
`AcceptanceGainModel`保持43→14线性注视，节点belief含联合学习的遗忘率r；精确卷积
得到3..18路径奖励分布，q=E[sigmoid((R-A)/delta)]，a=logit(q)，choice=softmax(a/tau_c)。
delta=.05+softplus(raw_delta)，A=3+15*sigmoid(raw_A)，默认跨五条件共享。
STOP为sigmoid(b_c+alpha*max(a)-beta*G+eta*(C-.5))，C=1-min节点归一化熵。
alpha、beta、eta为正；无时间项、确认差值、独立STOP网络或Brownian扩散，不称DDM。
G用belief预测14×6假想中心观测，先遗忘，只更新假想中心，再max后求期望；
真实观察仍包含周边信息。q及其补数分别求和以避免消减误差，全部float64。
五条件有遗忘631参数；只gamma按条件区分，其余参数共享。loss、原trial划分和
五条件等权优化保持不变。保留checkpoint schema
bayesian-dynamic-decision-acceptance-gain-refinement-v1及state键，不重写旧参数。
唯一简化基准在exploration/bayesian_dynamic_decision_acceptance_gain/xixi_bhv/forgetting/，
包含500轮最佳参数、Adam/RNG、validation回放和三seed配对验证模拟。
验证注视59.82%、整体STOP88.90%、终点57.35%、choice52.17%、NLL4.20096；
A4.01424、delta.85902、r.99948，模拟次数W均值.28897。TEST尚未打开。
旧固定delta、进程项、确认差值、旧条件A以及相关探针、脚本、图、说明已删除。
Non-DDM及F8-8无遗忘/遗忘独立和joint结果、论文分析、原始/processed数据不变。

2026-11-15用户授权新对照：在上述模型上按五条件学习A_c，同时学习共享delta，
只多4参数，共635参数；当前可接受度和假想收益均使用同一条件A_c。
CLI acceptance_gain/fit.py --condition-threshold --max-epochs 1000，从头seed1234，
原划分、batch128/条件、lr.001、patience100、validation每5轮，GPU联合优化。
另存exploration/bayesian_dynamic_decision_acceptance_gain_condition_threshold/。
保留共享A结果不覆盖；验证选epoch，独立NumPy检查后做三seed配对验证模拟与画图。
TEST不用于本轮比较。500轮共享A对1000轮条件A不是等训练预算的因果机制比较。
完整公式和命令见docs/acceptance_gain.md。

新增独立纯GRU预测基线：src/uncertainty/gru_decision/，CLI位于
scripts/descriptive/gru_decision/，结果独立在exploration/gru_decision/。
104维输入为实际奖励84维one-hot、当前位置15维、条件5维；双层256 GRU，
层间dropout .1，三个256→128 GELU→14/2/8读出，共774552参数、float32。
不包含belief/观测核/扩散，完整奖励可见，属于信息充分的预测基线而非感知匹配模型。
严格单向；中心输入预测第一眼，t时刻只读到f_t；长度仅mask/定位终点，不能输入网络。
沿用冻结trial划分，五条件等权、128/条件、三个训练seed但固定同一数据划分。
loss沿用注视归一化＋完整停止时刻NLL＋choice CE，无类别权重或gamma正则。
默认只用TRAIN/VALIDATION，TEST须显式启用且训练结束；run先冻结验证选模再开TEST。
保留每轮Adam/RNG和最佳参数，resume从当前训练状态恢复，不重置优化器。
模拟先判断STOP再判断30次上限，记录截断，只用自身历史。CPU smoke不保存拟合结果。
不得改动或监控已由用户移交的其他运行。详见docs/gru_decision.md。

条件A＋共享delta对照已完成1000轮，最佳995，耗时3699.9秒。验证NLL4.16586，
注视59.97%、整体STOP88.41%、终点STOP56.21%、choice53.35%；五条件NumPy审查通过，
误差1.41e-14，TEST未打开。三seed验证模拟W均值.26473、TV.09973，无截断。
共享A旧结果W.28897、TV.09923，终点57.35%；因此新结果并非全面提升，不自动替换。
等500轮条件A的NLL4.19634、choice52.74%，相对共享A的4.20096/52.17%仅小幅收益。
五个A=5.71271/3.81009/3.63319/3.12881/3.32499，delta=.83590，r=.99975。
所有图和比较在独立condition_threshold根；保留共享A原参数/训练状态/回放/模拟不变。

2026-11-16清理后，简化模型仅保留原可接受度choice和均值−路径熵choice两种规则。
原共享A（631参数）、条件A（635参数）及各自结果保留；mean_entropy采用条件A、
共享delta，共636参数，choice=softmax((mu-lambda_H*H_path)/tau_c)，H_path为16类路径
奖励分布的归一化熵。STOP保留a/G/最小节点熵确认项，43→14注视与belief不改。
全模型从头联合训练1000轮、patience1000、原seed/split、每5轮验证，最佳995。
验证注视60.03%、整体STOP89.16%、终点57.16%、choice59.18%、NLL3.99848；
三seed次数W=.23429、TV=.08810，无截断。TEST未打开。未遮罩A接近18，不直接作为
心理期望奖励的证据；单训练seed、多次验证探索，不宣称最终泛化提升。
结果在exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy/；
comparison仅保留原条件A、均值−路径熵的图和已有GRU验证参考。CLI为fit.py
--choice-mode mean_entropy --condition-threshold；analyze.py --validation-only、
validation_simulation.py及choice_report.py负责审查、模拟和绘图。
删除其他简化模型候选、冻结belief诊断与专用试验脚本。保留旧schema和参数键；
清理不得改变保留checkpoint、Adam/RNG、回放及模拟。Non-DDM、F8-8、GRU、论文内容、
raw/processed及bak不属于本轮清理范围。数学与运行方式见docs/acceptance_gain.md。
本轮清理验证：42项相关测试通过，2638份保留文件hash不变；三份checkpoint各五条件
的回放完全一致，256个GPU模拟trial的注视、停止和choice与原缓存完全一致。
