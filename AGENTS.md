# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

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
