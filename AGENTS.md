# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

## 当前保留范围（2026-11-23）

1. 正式非DDM基准：`data/bayesian_dynamic_decision/`及`figures/bayesian_dynamic_decision/`。
2. 跨contrast联合F8-8无遗忘：`exploration/bayesian_dynamic_decision_race_joint/*/no_forgetting/`。
3. 跨contrast联合F8-8有遗忘：同目录的`forgetting/`。
4. 均值−路径熵choice＋可接受度STOP：`exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy/`。
5. 去接受度choice＋两项确认STOP：`exploration/bayesian_dynamic_decision_unified_path/no_acceptance/`。
6. 原始belief纯后验概率：`exploration/bayesian_dynamic_decision_raw_posterior/`。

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

## 均值−路径熵choice模型

AcceptanceGainModel只提供mean_entropy选择；保留原类路径、state键和schema。
choice=softmax((mu-lambda_H*H_path)/tau_c)，H_path为16类奖励分布归一化熵。
STOP=b+alpha*max(a)-beta*G+eta*(C-.5)，a=logit(E[sigmoid((R-A_c)/delta)])，
G为最大q的一步预期改善，C=1-min节点熵。保留五A_c、五gamma、共享delta及belief遗忘。
636参数，Xixi从头1000轮、最佳995，TEST未打开；其他已删除接受度choice分支不恢复。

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

## 原始后验概率模型

RawPosteriorModel直接根据原始belief计算最优路径概率q，choice概率pi=q。
精确树递推处理共享节点及并列分配；保留PathComparison和独立NumPy审查，不采样或枚举6^14。
STOP=b+w*logit(max q)，w为正；注视43→14线性。626参数，
没有belief倾斜、choice温度、路径先验、接受度、额外确定性、信息收益或路径相关注视修正。
独立schema bayesian-dynamic-decision-raw-posterior-v1；历史kind/path_confidence和类路径保持，
但该模块和脚本目录现在只支持raw_posterior，不保留其他机制选项。

入口path_confidence/run_raw_posterior.py，两猴五条件各500轮、两个GPU进程并行；
Yaya仅reference TRAIN抽2088，其他split/loss/seed不变。--report-only只读保存的验证指标。
两猴均完成500轮、最佳500；验证Xixi注视58.74%、整体STOP84.03%、终点13.22%、choice44.37%、NLL5.05500；
Yaya51.74%、87.81%、10.90%、51.47%、NLL5.35538。次数均值接近但分布过宽，W分别1.366/2.240。
41张PNG及三seed验证模拟完成，TEST未打开。达到预算上限，不声称自然收敛。详见docs/raw_posterior.md。

## 本轮清理约束

六类模型的权重、配置、划分、预测、模拟及单模型图均保持原值；只替换包含废弃模型的汇总图。
原始与processed数据、一阶转移、论文图1–6不变；slides删除已废弃636参数确认模型的末章。
保留模型的批量/单步回放、loss、固定seed模拟须与清理前逐元素一致。
不自动重拟合或重新打开TEST。提交遵循用户本轮授权，拟合输出和编译缓存继续不入Git。
