# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

## 最优行为预算试验（2026-11-26）

最优行为试验保留猴子平均预算版，入口`optimal/budget.py`，共用数据与评估在`optimal/common.py`，
模块`optimal_policy.py`。结果位于`exploration/bayesian_dynamic_decision_optimal_policy/xixi_three_conditions/monkey_mean_budget/`。
Xixi No mask/c1/c0.25等权训练；固定归一化path_entropy模型的观测与记忆参数。
随机采样观测后Bayes更新，PPO学习注视与STOP，choice取包含并列最优的后验概率argmax。
只用TRAIN均值2.78592/5.92005/6.52746作条件级观测预算，非负对偶系数随预算偏差更新。
max30；不读取逐trial注视/STOP/choice作为监督，不用真实长度强制终止，TEST不打开。
预算阶段1000次更新，选中900次；三seed平均次数3.057/6.075/6.242，最优选择率67.49/62.77/60.17%。
TRAIN目标±10%为预定义选模范围，不保证完整次数分布相同。
固定成本版的入口、专属分支、结果、图和对照数据已删除，不恢复兼容入口。
保留预算权重、优化器、随机流、模拟与指标不变；checkpoint独立支持分析与续训。
现有结果历史上使用前期策略初始化，新目录训练从随机权重开始，详见`docs/optimal_policy.md`。

新增原读出自主agent，入口`optimal/mean_entropy.py`，同级另存`mean_entropy_budget/`。
复用PathEntropyChoiceModel/ConfirmationStop，注视43→14、STOP两项确定性、choice均值−熵；
621个可学习行为参数，另1601个训练critic参数，critic不参与动作读出。
固定原感知与记忆，仍采用随机观测；三个条件等权、从头初始化、1000次PPO更新。
所有注视/STOP由agent生成，无猴子行为监督；choice在生成的TRAIN终点belief上监督真实最优路径（含并列）。
PPO与choice两个Adam、每批各4轮；预算/验证选模规则不变，TEST不打开。
新schema bayesian-dynamic-decision-optimal-mean-entropy-budget-v1，不覆盖任何旧结果。
已完成1000次，按预算规则选中575次；三seed最优率61.38/56.27/54.78%，平均次数2.508/6.425/6.902。
均在TRAIN目标±10%内，截断0；不优于原预算agent。确定性mask次数严重超预算，不作为达标结果。

新增修正版入口`optimal/mean_entropy_grouped.py`，另存`mean_entropy_grouped_band/`。
保留原读出公式，No mask独立621参数、c1/c0.25共享621参数，两套critic共3202参数。
TRAIN平均预算改为双侧[0.9B,1.1B]，非负上下界乘子分别更新，有效观测成本为二者之差。
只根据生成的TRAIN平均次数更新约束，不读取逐trial猴子序列；冻结感知/记忆，TEST不打开。
从头1000次PPO更新，原验证选模与三seed评估规则不变。新schema以grouped-band-v1结尾。
保留两份旧agent结果，支持保存两乘子、两个优化器及随机流后的精确恢复。
已完成1000次；无候选同时满足三条件预算，按最小预算偏差选850次。
三seed最优率65.18/61.02/58.77%，平均次数3.188/6.393/6.923；No mask超预算14.44%，整体未达标。
不能将该结果当作同预算全面改善；其他两条件达标，截断0，TEST未打开。

新增`optimal/node_weights.py`：14节点价值/熵权重choice，使用对应node_weights猴子模型的冻结感知与记忆。
No mask独立、c1/c0.25共享，注视43→14和两项确认STOP不变；两组1294行为参数＋3202 critic参数。
从头1000次PPO更新，沿用双侧TRAIN预算和三seed验证；另存`node_weights_grouped_band/`，不覆盖前三份agent结果。
这次同时改变choice结构和感知来源，不能解释为单一模块的消融；不使用TEST。
节点版已完成1000次，选中850次；三seed最优率60.79/52.94/53.90%，平均次数3.097/6.360/6.979，截断0。
选模seed达标，新seed下No mask偏差+11.18%略超上限；本轮未提升，旧三份agent结果均保留。

## 当前保留范围（2026-11-25）

1. 正式非DDM基准：`data/bayesian_dynamic_decision/`及`figures/bayesian_dynamic_decision/`，14份拟合。
2. 跨contrast联合F8-8有遗忘：`exploration/bayesian_dynamic_decision_race_joint/*/forgetting/`，2份。
3. 原始belief后验概率＋两项确定性STOP：`exploration/bayesian_dynamic_decision_posterior_confirmation/`，2份。
4. 三种归一化choice＋共同两项确认STOP，原观测核：`exploration/bayesian_dynamic_decision_choice_confirmation_standard/`。

第4项含路径均值−熵、六个深度权重、14个节点权重，共12份完整500轮拟合；
所有保留模型共6种设置、30份拟合。一阶转移行为基线另保留，不计入上述模型数。
旧编号3（未归一化去接受度）和5（注视揭示观测）的模型、4份拟合、模拟、图和专属文档已清理。
引用旧模型的双模型trial诊断也已删除；不恢复旧入口，不为旧checkpoint保留兼容分支。
节点均值(mu-3.5)/2.5，路径均值(mu_path-10.5)/7.5；
注视与choice使用归一化价值，熵和两项确认STOP公式不变。
两猴mask/No mask分开；mask内共享q_near/a_far，仅gamma条件专属。详见docs/choice_observation.md。
旧非归一化的无STOP/有STOP六种设置及24份拟合、专属脚本、图表和分支已清理；不可恢复。
choice_observation.py只运行归一化有STOP原观测核，默认输出第4项目录；无--observation/--with-stop/--normalize-values开关。
保留配置normalize_values=True仅作识别，不允许False或缺失STOP；类路径、schema和state键不改。
三个归一化模型不含kappa，mask内共享q_near/a_far/记忆/读出，No mask独立；gamma惩罚0。
两猴共12组，已各完成500轮、最多3个GPU进程；其余18份保留拟合不变。
独立schema `bayesian-dynamic-decision-normalized-standard-choice-confirmation-stop-v1`；
30个条件的验证、90次三seed配对模拟和184张PNG均完成，无截断，TEST未打开。
低contrast观测曲线仍高度重合，不据此认定观测机制已验证。
本轮删除三种归一化模型的kappa分支、12份拟合/模拟/图及跨版本比较表，不保留兼容入口。
共享的choice/STOP继续服务归一化模型。全部保留模型不含注视揭示或kappa分支。
不恢复已删除的非归一化或无STOP入口。保留结果的schema、state键和数值保持原值。
无遗忘DDM的模型入口、专属测试、拟合/模拟/统计数据已删除，历史对比图和slides暂存。
六种早期Xixi低contrast对照已全部清理：标准观测/仅注视点两项STOP对照，以及仅注视点下
路径均值−熵、六权重、路径偏置、节点权重四项无STOP对照；不可恢复其入口。
六权重与节点权重的共用模型类继续服务第4项，不能随早期实验删除。

一阶转移行为基线、论文图和基于保留模型的slides继续保留；用户明确要求本次不处理一阶转移。
其他模型、候选搜索、诊断探针和对照续训已清理，不能恢复旧分支或让入口依赖已删除结果。
联合DDM共用的AdaptiveBoundaryRace、扩散求解器及证据分析仍保留；不能按历史文件名误删。
不再提供逐条件DDM拟合/加载入口。保留checkpoint类路径、schema与state键不改。

## 模型与数据约定

模型位于`src/uncertainty/bayesian_dynamic_decision/`；CLI、配置及文件读写在scripts。
实际BHV几何：末端边水平/垂直，预处理、模型、模拟共用make_geometry(scale, layout="bhv")。
外部有效fixation为1..14，中心为几何索引0，不进入有效fixation序列。
node_values长度14，chosen_path为任务定义的长度3合法路径，不改编号及路径顺序。
仅用choice_valid=True的trial拟合；模拟与机制分析使用同一批合法配对任务。
trial长度不同，padding必须mask；零次注视只训练STOP和choice。

正式十份数据为Xixi BHV四contrast、Yaya MVB四contrast、Xixi5与Yaya20；Xixi5不是Xixi15。
Yaya BHV四份是补充批次，不替换MVB。No mask/reference是第五个独立条件，不与c1合并。
seed1234，合法trial汇集后随机70/15/15划分，Yaya mask仅reveal_radius=2.4。
训练不读取真实未来注视、最终长度或选择；lengths只用于mask和定位终点。
TEST不选epoch或调整机制；原始及processed数据、bak不随模型清理修改。

## 正式非DDM基准

无遗忘14×6 categorical belief；先中心观察，再按真实历史更新。
注视43→14线性：14均值、14归一化节点熵、15上一位置one-hot。
STOP独立28→16(tanh)→2，隐藏有bias、输出无bias，不读时间/位置。
choice终点28→8线性，无输出bias、零权重初始化。共1339参数、float64，全部联合优化。
loss=注视CE/(batch大小×TRAIN平均次数)+完整停止时刻NLL/trial+choice CE/trial+.01gamma。
无类别权重、时间项或margin。Adam lr.001、batch128、clip5、最多1500轮、patience100。
验证分数为注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial；已有结果默认跳过。
数据含checkpoint、训练历史、随机模拟、observable及model_based，图片每份14张及summary。
随机模拟seed1234、max_fixations30；只输入奖励设置，闭环生成注视、STOP和choice。

## 联合F8-8

保留JointContrastRace及ContrastBeliefFilter，schema bayesian-dynamic-decision-joint-contrast-race-v1。
每猴五条件共享q_near、a_far、注视43→14、分数28→8(tanh)→8(tanh)→8、边界及rho；
只有五gamma按条件不同，另共享可学习记忆保持率r。参数1002，float64。
v_t=s_t-rho*s_(t-1)，初始前分数0；扩散尺度固定1、无泄漏，跨路径/区间共享可学习固定正边界。
首次越界同时决定STOP与路径；区间长度1不代表真实一秒。
每次Adam更新五条件各128 TRAIN等权，较小条件用完重洗牌，epoch更新数依最大TRAIN量计算。
训练从头初始化，只继承正式基准配置和划分；默认1500轮、patience100、每5轮验证。
loss沿用完整停止时刻与choice似然，gamma正则.01mean(gamma)；验证NLL等权选epoch。

模型与模拟类路径不改。单条件视图只用于回放/模拟，不是独立拟合模型，不保存成独立checkpoint。
公共脚本race/common.py、analysis.py、evidence.py服务联合模型及论文，保留必要数学测试。
193/48训练网格对769/96完整VALIDATION核查，必要时TEST前统一加密一次，不改参数或选中epoch；
只有全部条件通过才打开TEST。拟合后max30、三seed配对模拟。
入口race/joint/fit.py、analyze.py、report.py及run.py；run直接调度两猴的有遗忘联合拟合。

联合分析只读取joint有遗忘模型及真实行为，不加载已删除独立DDM或非DDM结果。
新生成的每个contrast目录比较两猴；现有含两记忆设置图片为历史材料，暂不删除。共享参数与跨contrast图在figs/summary/。
保留summary/4.1_contrast_evidence、4.2_drift_speed、4.3_drift_distribution；
各contrast仅4.1_evidence_trajectories和4.2_chosen_evidence_by_time，另有c0.0625精确长度对照。
真实侧证据为给定真实T与choice的回顾性后验，终点到B来自条件设定，不是独立机制证据。
停止后是否保留终值以各图定义为准；不能把插值或对齐后的均值斜率当作漂移率。
误差/分位范围、支持量及三seed任务聚类口径见docs/diffusion_race.md，不改已有缓存数值。

## 开发与验证

KISS；避免不必要抽象、防御与兼容层。路径用pathlib，随机过程暴露seed。
清理前后保留模型的权重、回放、loss、模拟和指标必须数值一致，不重拟合或重新打开TEST。
数学、loss或任务定义变更同步文档与数值测试。交付运行相关测试、CLI帮助与smoke-test。
不提交缓存、临时文件或拟合输出；不自动提交现有工作区。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/joint/fit.py --group xixi_bhv --device cpu --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

## 归一化choice与两项确认STOP

新增Xixi四mask独立拟合：choice_observation.py的`--partition individual --run-all --monkey xixi`，
只运行c1/c0.25/c0.125/c0.0625×三choice，共12组，逐组500轮、最多三个GPU进程。
每份独立学习全部观测、记忆与读出，625/629/651参数；原划分、loss、seed及schema不变。
另存`exploration/bayesian_dynamic_decision_choice_confirmation_individual/`，不覆盖旧分组或联合结果。
12组均完成500轮、验证选模；四条件等权注视58.11/58.27/58.38%、choice54.29/54.83/56.87%，
终点STOP63.53/62.97/62.73%，结构顺序为路径均值−熵/六深度/节点权重。
36次三seed配对模拟无截断，TEST未打开；111张PNG及2张PDF已生成。
`plot_choice_parameters.py --compare-individual`只读比较旧四mask联合与新独立拟合，核对相同划分。
独立总参数2500/2516/2604，相对联合628/632/654约四倍；准确率小幅提高，次数分布W略变差。
随后用户明确授权TEST对照，入口`choice_observation.py --test-compare-individual`只评估冻结的15份checkpoint。
结果另存individual目录的`test_comparison/`；同2890个trial/18613次注视，不改原fit、验证或模拟。
四条件等权独立TEST注视57.14/57.18/57.21%、choice54.68/54.29/55.67%；相对联合小幅提高，
整体STOP与测试预测NLL略变差。此批TEST已查看，不再宣称未打开，不据此修改选中epoch。
用户随后授权No mask测试对比，`choice_observation.py --test-compare-no-mask`固定单独/五条件共享观测/
五条件独立观测共9份checkpoint，仅评估Xixi5 TEST。结果另存condition_observation根目录的
`no_mask_test_comparison/`，不改变旧fit与验证结果。No mask单独注视65.24/63.82/63.74%、
choice83.04/84.38/85.04%，明显高于两种联合；参数专属观测只恢复部分choice，STOP差异较小。
每组自动生成验证预测、三seed模拟和图，TEST不打开；不启动No mask或Yaya。

新增条件专属观测参数试验：上述choice入口增加`--partition all --condition-observation`，
Xixi五条件分别学习q_near/a_far/gamma，记忆与所有决策参数共享；三模型637/641/663参数。
从头500轮、五条件等权、最多三个GPU进程；原划分、初始化、边界、loss不变，TEST不打开。
另存`exploration/bayesian_dynamic_decision_choice_confirmation_joint_condition_observation/`，
schema为bayesian-dynamic-decision-condition-observation-choice-confirmation-stop-v1，
原共享参数联合及分开拟合结果保留；未指定新开关时旧权重回放和模拟逐元素不变。
三组已完成500轮，均选中490轮；等权验证注视57.04/57.21/57.15%、choice57.85/60.09/60.19%，
终点STOP63.29/63.17/63.11%。No mask选择相对共享观测联合版提高，但注视未恢复。
45次模拟及图表完成、无截断，TEST未打开；三种拟合方式对照表在新目录summary。

新增Xixi五条件联合拟合：`unified_path/choice_observation.py --partition all --monkey xixi --run-all`。
路径均值−熵、六深度权重、节点权重各一组，最多三个GPU进程，均500轮；No mask与四mask等权，
仅gamma条件专属，其余观测、记忆及读出共享；保留原划分和完整No mask TRAIN，TEST不打开。
另存`exploration/bayesian_dynamic_decision_choice_confirmation_joint/xixi/all/`，参数629/633/655。
原分开拟合的12份结果保持不变，模型数学和schema不变。联合结果由partition和五条件配置识别。
三组已完成500轮，选中500/490/490轮；五条件等权验证注视56.98/57.05/57.13%，
choice57.08/59.29/59.11%，终点STOP62.43/62.16/62.19%。45次配对模拟、76张PNG完成，
无截断、TEST未打开。联合参数约减半，但准确率未改善，主要损失集中No mask；详见choice_observation文档。

PathEntropyChoiceModel和NodePathChoiceModel分别提供路径均值−熵、深度权重、节点权重三种设置。
注视43→14线性使用归一化节点价值；路径均值与节点价值的归一化公式见上文。
三个模型均使用ConfirmationStop：
C_N_policy=sum_j pi_fix(j)*(1-H_node_j)，C_P_max=1-min_p H_path_p；
STOP logit=b+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)，两个正系数共享。
只用预测注视策略，不用真实下一眼；无接受度、G、时间、独立STOP网络或扩散。
mask内q_near/a_far/遗忘/决策参数共享，gamma条件专属；No mask独立完整TRAIN，不降采样。
500轮、patience501、每5轮验证；gamma惩罚0；TEST未打开。
入口unified_path/choice_observation.py；该脚本目录仅保留归一化实验及后验模型复用的工具，
不是旧UnifiedPathModel的保留入口。参数图入口plot_choice_parameters.py。

## 原始后验概率＋两项确定性STOP

后续新增用户授权试验：`path_confidence/run_two_confirmation.py`，另存
`exploration/bayesian_dynamic_decision_posterior_two_confirmation/{xixi,yaya}/{mask,no_mask}/`。
在PosteriorConfirmationModel中`include_confidence=False`移除概率项参数，STOP只有bias和两项确定性；
choice仍pi=q，原belief与注视43→14（原均值尺度）不变，旧两份完整模型保留。
独立schema posterior-two-confirmation-stop-v1。两猴mask内共享q_near/a_far/记忆/读出，仅gamma条件专属，
No mask独立；完整TRAIN（Yaya20=9219、Xixi5=2088），gamma惩罚0，500轮、验证选模、最多3GPU进程。
mask626参数、No mask623参数，TEST不打开；拟合后自动NumPy审查、验证图和三seed模拟。
训练进度在新根目录status.json及各run.log，保存training_state.pt支持恢复；不要启动重复任务。
这次新授权不恢复下述已删除的旧消融结果，旧清理记录继续保留。
四组均完成500轮，选中Xixi mask495/No mask500、Yaya mask490/No mask475。
验证mask平均choice33.10/46.73%，No mask82.14/71.15%；终点STOP分别58.87/61.40与66.96/73.84%。
30次三seed模拟无截断、54张PNG完成，概率审查最大误差约1.11e-15；TEST未打开。
来源、配置、完整划分和无概率项参数均已核对，旧完整模型回放不变。详情见docs/posterior_confirmation.md。

2026-11-26按用户要求删除后验模型的两个STOP消融：仅两项确定性、仅最大后验概率。
专属模型分支、配置选项、拟合/模拟/图表、比较入口和文档已清理。
仅保留完整STOP（最大后验概率＋两项确定性）的Xixi/Yaya五条件联合结果；原schema/state键和数值不变。

PosteriorConfirmationModel直接继承CategoricalModel的特征与loss，序列回放在本类内，pi=q。
PathComparison从原始belief精确计算最优路径概率，树递推处理共享节点和并列均分；
不采样或枚举6^14，保留独立NumPy审查。STOP公式：
z=b+w*logit(max q)+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)。
C_N_policy与C_P_max定义沿用上文两项确认公式；策略来自预测注视分布，不读真实下一眼，不detach。
五条件628参数；schema bayesian-dynamic-decision-posterior-confirmation-v1。
入口path_confidence/run_posterior_confirmation.py；不再提供独立纯概率模型入口。
另存exploration/bayesian_dynamic_decision_posterior_confirmation/；两猴从头500轮并行，
划分、loss、seed、Yaya reference TRAIN2088不变，TEST未打开。详见docs/posterior_confirmation.md。
两组完成500轮、均选中500轮；验证Xixi注视56.25%、整体STOP90.60%、终点60.84%、choice42.12%、NLL4.37307；
Yaya46.39%、92.43%、61.49%、50.24%、NLL4.43672。三seed次数W为.20492/.44070，均无截断。
每猴21张图、summary准确率图及与正式非DDM基准的choice诊断仍保留；旧去接受度模型参与的双模型trial诊断已删除。

## 本轮清理约束

上述保留模型的权重、配置、划分、预测、模拟和图片均保持原值。
原始与processed数据、一阶转移、论文图1–6及当前slides不变。
保留模型的批量/单步回放、loss、固定seed模拟须与清理前逐元素一致。
不自动重拟合或重新打开TEST。提交遵循用户本轮授权，拟合输出和编译缓存继续不入Git。

已删除均值−路径熵choice＋可接受度STOP，以及不含确定性项的纯后验STOP模型。
二者的独立类、拟合入口、结果、专用文档和测试不保留。路径奖励卷积移到path_rewards.py，
公用模拟/指标与绘图移到unified_path/simulation_analysis.py和plot.py。
保留PosteriorConfirmationModel的模块类路径、schema、state键、参数顺序和数值；
不恢复旧入口，不为已删除模型保留兼容分支。
