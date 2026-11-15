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

用户授权新增简洁的可接受度＋探索收益STOP候选：`acceptance_gain.py`中的
`AcceptanceGainModel`，在CategoricalModel上独立实现，保持43→14注视。三个节点belief
卷积为16类路径奖励分布，q=E[sigmoid((R-A)/0.5)]，choice为softmax(logit(q)/tau_c)。
G枚举14×6种由当前belief和中心观测核预测的假想观测，先max路径效用再平均，再按
当前注视策略平均节点收益。规划先遗忘、只更新假想中心；真实更新仍含周边视觉。
不采样、不读真实未来或隐藏奖励作规划，全部float64，STOP梯度回到注视与观测参数。
STOP改为`sigmoid(b + alpha*max(logit(q)) - beta*G)`，b不限符号，alpha/beta以exp
保证正；没有独立STOP温度、时间项、STOP网络或Brownian扩散，不称DDM。
原cost/temperature两参数替换为三个STOP参数，五条件有遗忘629参数，从头初始化。
初值A=10.5、b=0.1、alpha=1、beta=100、choice temperature=1，loss及划分不变。
独立schema为`bayesian-dynamic-decision-acceptance-gain-v1`，CLI为`acceptance_gain/`，
结果另存`exploration/bayesian_dynamic_decision_acceptance_gain/`，其余三个保留模型及独立/joint结果不变。
本轮Xixi五条件联合最多500轮、patience100，VALIDATION独立NumPy审查全部通过后
才评估TEST，之后三seed合法配对模拟和画图。详见`docs/acceptance_gain.md`。
本轮按用户新要求在100轮停止，最佳100、实际635.6秒，保存参数与Adam状态；不是自然早停。
五条件验证终点STOP均0%，23,374个状态全部预测continue，整体84.01%为条件等权的
continue比例。终点STOP概率全体最大0.43270。VALIDATION数值检查通过，TEST未打开、
未生成模拟，保留输入及旧checkpoint的hash未变。验证图在本轮`validation/figs/`，
`analyze.py --validation-only`可重画，不执行TEST或模拟；当前候选不替换旧模型。
STOP诊断入口`acceptance_gain/diagnose.py`，仅TRAIN拟合冻结读出、VALIDATION检查。
固定100轮belief后最优三系数仍终点0%，分条件重估和取消符号约束也未解决；
加入整体平均节点熵的四系数探针，验证停止NLL2.52086→2.18410、终点14.73%。
两类均衡探针虽终点84.52%，但continue误报49.82%，不作机制改进。
A存在STOP/choice反向梯度；固定A10.5改善NLL但终点仍0%。非线性m/G探针只达
8.49%终点识别，加入平均熵20.58%，均非生产模型。全部诊断在本轮`diagnosis/`，
不改变参数、TEST或模拟；数学、权重口径与结果详见`docs/acceptance_gain.md`。

当前清理范围仅保留原编号1、2、3、11四类。相关代码、拟合、模拟、图和说明统一遵循此范围；
已移除其他候选的模型、CLI、结果及比较引用。`acceptance_gain.py`独立包含路径奖励与规划，
其CLI不依赖已移除模型目录。第11套参数、训练状态和验证输出保持原值，清理不重新拟合或评估TEST。
基准数据、原始/processed数据、数据处理及基于保留模型的论文图和分析继续保留。

2026-11-14用户授权在可接受度＋探索收益候选上增加可选进程项`+kappa*t`。
`t`是当前已完成的注视次数（中心观察后为0），不是最终trial长度或秒数；
训练、回放、NumPy审查和模拟均显式传入，padding不进入loss。kappa以softplus保证正，
初值0.1，只有这一个新增参数，五条件有遗忘共630参数。原无进程项版本及结果保留。
使用`acceptance_gain/fit.py --progress-weight 0.1 --max-epochs 100`从头拟合Xixi五条件；
其余配置、划分、loss不变。独立schema为`bayesian-dynamic-decision-acceptance-gain-progress-v1`，
独立结果根为`exploration/bayesian_dynamic_decision_acceptance_gain_progress/`。
本轮先看100轮VALIDATION趋势，运行`analyze.py --validation-only`，不打开TEST。


新增局部确认项候选：AcceptanceGainModel可选confirmation_weight，STOP加
eta*(1-min_j H_j)，eta=exp(log_confirmation_weight)>0，仅多一个参数；无时间、新网络、
额外阈值或采样。关闭时旧checkpoint数值及schema保持不变；新schema为
bayesian-dynamic-decision-acceptance-gain-confirmation-v1。CLI --confirmation-weight 1
与--progress-weight互斥。Xixi五条件从头联合100epoch，原配置、划分和loss不变，
630参数；独立保存exploration/bayesian_dynamic_decision_acceptance_gain_confirmation/。
全VALIDATION独立NumPy审查及三seed配对VALIDATION模拟后再报告，TEST暂不评估。
诊断发现最低熵与结束前回访关联，不将其直接等同于心理信心或已证明的停止机制。
本轮100轮完成，最佳100，尚未自然收敛；五条件等权VALIDATION注视54.00%、整体STOP
86.64%、终点STOP31.56%、choice44.99%，总预测NLL4.84249，仍差于进程版4.74622。
c0.0625终点20.08%，未超过进程版21.42%；确认项不能替换现有基准。
全验证NumPy检查及30项测试通过，三seed验证任务模拟完成；原结果hash不变、TEST未打开。
随后用户要求连续续训至500轮，再追加500轮；均恢复最后模型、Adam及随机状态。
已完成1000轮，最佳995，patience未触发。100/500轮快照保存在该结果的history/下。
五条件等权验证注视59.81%、整体STOP88.45%、终点STOP50.34%、choice51.10%，
预测NLL4.22454；c0.0625终点37.75%。五条件三seed验证模拟次数Wasserstein平均.26731，
c0.0625为.26104、模拟均值6.472对真实6.720，无截断。NumPy审查通过，TEST仍未打开。
这仅是确认项同一模型续训；旧原候选及进程版仍为100轮，不能视为等预算机制比较。
