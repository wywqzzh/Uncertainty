# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

## 当前保留范围（2026-11-24）

1. 正式非DDM基准：`data/bayesian_dynamic_decision/`及`figures/bayesian_dynamic_decision/`。
2. 跨contrast联合F8-8无遗忘：`exploration/bayesian_dynamic_decision_race_joint/*/no_forgetting/`。
3. 跨contrast联合F8-8有遗忘：同目录的`forgetting/`。
4. 去接受度choice＋两项确认STOP：`exploration/bayesian_dynamic_decision_unified_path/no_acceptance/`。
5. 原始belief后验概率＋两项确定性STOP：`exploration/bayesian_dynamic_decision_posterior_confirmation/`。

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
只有五gamma按条件不同，遗忘版另共享记忆保持率r。参数1001/1002，float64。
v_t=s_t-rho*s_(t-1)，初始前分数0；扩散尺度固定1、无泄漏，跨路径/区间共享可学习固定正边界。
首次越界同时决定STOP与路径；区间长度1不代表真实一秒。
每次Adam更新五条件各128 TRAIN等权，较小条件用完重洗牌，epoch更新数依最大TRAIN量计算。
训练从头初始化，只继承正式基准配置和划分；默认1500轮、patience100、每5轮验证。
loss沿用完整停止时刻与choice似然，gamma正则.01mean(gamma)；验证NLL等权选epoch。

模型与模拟类路径不改。单条件视图只用于回放/模拟，不是独立拟合模型，不保存成独立checkpoint。
公共脚本race/common.py、analysis.py、evidence.py服务联合模型及论文，保留必要数学测试。
193/48训练网格对769/96完整VALIDATION核查，必要时TEST前统一加密一次，不改参数或选中epoch；
只有全部条件通过才打开TEST。拟合后max30、三seed配对模拟。
入口race/joint/fit.py、analyze.py、report.py及run.py；run直接调度四项联合拟合，GPU最多3进程。

联合分析只读取joint两变体及真实行为，不加载已删除独立DDM或非DDM结果。
每个contrast目录比较两猴、两记忆设置；共享参数与跨contrast图在figs/summary/。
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

## 去接受度与两项确认STOP

UnifiedPathModel只保留无接受度结构，不再提供接受度开关。已保存配置use_acceptance=False仅用于识别。
choice=softmax((mu-lambda_H*H_path)/tau_c)，H_path为16类路径总奖励分布的归一化熵。
C_N_policy=sum_j pi_fix(j)*(1-H_node_j)，C_P_max=1-min_p H_path_p；
STOP logit=b+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)，两个正系数共享。
只用预测注视策略，不用真实下一眼；无G、时间、独立STOP网络或扩散。
五gamma条件专属，其余共享；无A_c、delta、接受度系数，共629参数。
schema bayesian-dynamic-decision-mean-entropy-confirmation-v1，保留state和optimizer索引buffer。

Xixi五条件、Yaya五条件；仅Yaya reference TRAIN均匀抽2088，mask与VALIDATION/TEST不变。
seed1234，batch128/条件、lr.001、clip5、max_epochs=patience=1000、每5轮验证，原loss/NLL选模。
两组完成1000轮，Xixi最佳975、Yaya最佳985；各62张PNG及三seed验证模拟完成，均无截断。
验证Xixi注视57.46%、整体STOP90.97%、终点62.30%、choice56.23%、NLL3.79054、W.16921；
Yaya46.39%、92.48%、61.94%、56.57%、NLL4.22899、W.38323。TEST未打开。

入口unified_path/run_no_acceptance.py；fit.py默认此结构，可--resume、--output和--smoke-test。
run_no_acceptance.py --report-only仅汇总保存指标，不拟合、不模拟、不打开TEST。
结果保留no_acceptance/{xixi_bhv,yaya_mvb}/forgetting/，summary仅显示保留模型；详见docs/unified_path.md。

另保留`mask_revealed/`注视揭示观测设置：`RevealedBeliefFilter`中注视节点权重1，周边权重
kappa_c*(1-d/D)^gamma；四q_near及四kappa按条件学习，gamma跨条件共享，a_far固定0。
初始中心观测对14节点均使用周边核。kappa初值.5，其他初值不变，共631参数。
独立schema bayesian-dynamic-decision-revealed-confirmation-v1；标准观测结果保持不变。
`run_no_acceptance.py --revealed-observation --max-epochs 500`自动使用四mask条件、gamma惩罚0，
默认输出到mask_revealed；两猴GPU两进程并行，拟合后沿用三seed验证模拟，不打开TEST。
两猴500轮及全部分析已完成，均最佳495；验证注视57.70%/50.87%、
终点STOP63.50%/60.78%、choice53.13%/52.29%、NLL3.79127/4.23113。各52图、三seed模拟，
均无截断。近邻信息下降但gamma减小使远处信息增加，未注视节点平均更确定，旧错误trial未解决。
不根据这些结果替换标准模型；保留理由是任务中注视揭示与周边呈现的区别。

去gamma惩罚、四mask共享q_near、四mask独立q_near、固定a_far=0四套独立对照已删除。
其入口、暂停状态、结果及比较图不保留；结论摘要见docs/unified_path.md。
不恢复这些选项；RevealedBeliefFilter内部的独立q_near和固定a_far是保留机制的一部分。

## 原始后验概率＋两项确定性STOP

PosteriorConfirmationModel直接继承UnifiedPathModel的序列与loss接口，pi=q。
PathComparison从原始belief精确计算最优路径概率，树递推处理共享节点和并列均分；
不采样或枚举6^14，保留独立NumPy审查。STOP公式：
z=b+w*logit(max q)+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)。
C_N_policy与C_P_max定义沿用去接受度模型；策略来自预测注视分布，不读真实下一眼，不detach。
五条件628参数；schema bayesian-dynamic-decision-posterior-confirmation-v1。
入口path_confidence/run_posterior_confirmation.py；不再提供独立纯概率模型入口。
另存exploration/bayesian_dynamic_decision_posterior_confirmation/；两猴从头500轮并行，
划分、loss、seed、Yaya reference TRAIN2088不变，TEST未打开。详见docs/posterior_confirmation.md。
两组完成500轮、均选中500轮；验证Xixi注视56.25%、整体STOP90.60%、终点60.84%、choice42.12%、NLL4.37307；
Yaya46.39%、92.43%、61.49%、50.24%、NLL4.43672。三seed次数W为.20492/.44070，均无截断。
每猴21张图、summary准确率图及保留模型的错误trial诊断仍保留；删除包含旧纯概率模型的两张对照图及三份对照表。

## 本轮清理约束

五套主要模型及一套注视揭示观测设置的权重、配置、划分、预测、模拟和单模型图均保持原值。
原始与processed数据、一阶转移、论文图1–6及当前slides不变。
保留模型的批量/单步回放、loss、固定seed模拟须与清理前逐元素一致。
不自动重拟合或重新打开TEST。提交遵循用户本轮授权，拟合输出和编译缓存继续不入Git。

已删除均值−路径熵choice＋可接受度STOP，以及不含确定性项的纯后验STOP模型。
二者的独立类、拟合入口、结果、专用文档和测试不保留。路径奖励卷积移到path_rewards.py，
公用模拟/指标与绘图移到unified_path/simulation_analysis.py和plot.py。
保留PosteriorConfirmationModel的模块类路径、schema、state键、参数顺序和数值；
不恢复旧入口，不为已删除模型保留兼容分支。
