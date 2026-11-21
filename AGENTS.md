# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

## 当前保留范围（2026-11-20）

1. 正式非DDM基准：`data/bayesian_dynamic_decision/`及`figures/bayesian_dynamic_decision/`。
2. 跨contrast联合F8-8无遗忘/有遗忘：`exploration/bayesian_dynamic_decision_race_joint/`。
3. 均值−路径熵choice＋可接受度STOP：`exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy/`。
4. 两项确认STOP：bias＋策略加权节点确定性＋路径最大确定性，Xixi与Yaya各一份。
5. 一阶转移行为基线、论文图及使用保留模型的slides。

用户已要求删除：逐条件F8-8两种记忆版本、GC/SGC/SGCM、降采样SGCM、完整确认、五项STOP及其
非选中删项候选、Transformer全部seed，以及对应模型分支、入口、文档、拟合、模拟、图与日志。
联合DDM共用的AdaptiveBoundaryRace、扩散求解器及证据分析仍保留；不能因原文件名带adaptive就删除。
不再提供逐条件DDM拟合/加载入口，联合训练无需等待旧独立批次。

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

## 两项确认STOP模型

UnifiedPathModel只保留一种结构，636参数，不再暴露STOP删项或variant选项。
S=mu-lambda_H*H_path+lambda_A*a，choice=softmax(S/tau_c)；节点belief有遗忘，注视43→14。
C_N_policy=sum_j pi_fix(j)*(1-H_node_j)，C_P_max=1-min_p H_path_p；
STOP logit=b+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)，两个正系数共享。
只用预测注视策略，不用真实下一眼；不计算G、不读时间、无独立STOP网络或扩散。
五gamma和五A_c条件专属，其他参数共享；schema及已保存state键保持不变。

结果保留原位：
- Xixi：unified_path/two_term/xixi_bhv/forgetting/，500轮、最佳485。
- Yaya：unified_path/stop_pruning/yaya_mvb/models/policy_node+path_max/yaya_mvb/forgetting/，500轮最佳500。
Yaya历史目录只剩当前结果；仅reference TRAIN均匀抽2088，mask和VALIDATION/TEST不变。
CLI unified_path/fit.py默认500轮/patience500、seed1234、batch128/条件、lr.001、每5轮验证，
原loss和NLL选模不改；支持单独output、resume和无输出smoke-test，不打开TEST。
原checkpoint带显式旧flag时仅允许当前两项组合，其他旧结构应拒绝加载，不重标签沿用旧参数。
两份均已完成NumPy审查、三seed验证模拟及62张图；TEST未打开。
验证Xixi注视56.89%、整体STOP90.92%、终点61.50%、choice56.89%、NLL3.79976、W.19545；
Yaya46.02%、92.50%、63.51%、58.60%、NLL4.16490、W.42489。均无截断。
不得声称注视和choice全面优于其他保留模型，或Yaya已自然收敛。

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

## 新增无接受度消融（2026-11-21）

用户授权在当前两项确认STOP上，只去掉choice接受度；保留原636参数模型与全部结果。
use_acceptance=False时不注册5个A_c、共享delta及接受度权重，共629参数；
choice=softmax((mu-lambda_H*H_path)/tau_c)，STOP原bias＋策略节点＋路径最大确定性不变。
新schema bayesian-dynamic-decision-mean-entropy-confirmation-v1；旧schema/参数/回放不变。
Xixi五条件、Yaya五条件（仅reference TRAIN抽2088）从头seed1234，GPU两个进程并行，
max1000/patience1000、每5轮验证，原split/loss/batch128/条件/lr.001/clip5保持，TEST不打开。
入口unified_path/run_no_acceptance.py；拟合、审查、三seed验证模拟和机制图自动衔接。
结果另存unified_path/no_acceptance/{xixi_bhv,yaya_mvb}/forgetting/；实时状态在batch/status.json。
完成后对比原500轮及新1000轮，同时记录新训练前500轮内最佳验证指标，说明预算不同。
两组已完成1000轮，Xixi最佳975、Yaya最佳985；各62张PNG及三seed验证模拟完成，均无截断。
无接受度验证：Xixi注视57.46%、整体STOP90.97%、终点62.30%、choice56.23%、NLL3.79054、W.16921；
Yaya46.39%、92.48%、61.94%、56.57%、NLL4.22899、W.38323。原两份636参数结果不替换。
Yaya去掉接受度后choice下降2.03个百分点，不能声称无损简化；两个训练预算不同，
前500轮内的选中指标见summary/comparison.csv。TEST未打开，旧结果hash核查通过。
