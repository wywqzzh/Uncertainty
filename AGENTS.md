# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

## 当前保留范围（2026-11-28）

保留6种离散行为模型、44份拟合；按模型与训练范围区分为13项。
1. 正式非DDM基准14份，`data/bayesian_dynamic_decision/`及`figures/bayesian_dynamic_decision/`。
2. 跨contrast联合F8-8有遗忘2份，`exploration/bayesian_dynamic_decision_race_joint/*/forgetting/`。
3. 后验概率choice＋两项确定性STOP，mask/No mask分开，两猴共4份；
   `exploration/bayesian_dynamic_decision_posterior_two_confirmation/`。
4. 三种归一化choice＋两项确认STOP，原观测核：
   `exploration/bayesian_dynamic_decision_choice_confirmation_standard/`共12份；
   `exploration/bayesian_dynamic_decision_choice_confirmation_individual/`共12份Xixi独立mask拟合。
一阶转移另10份；连同上项共14项设置、54份结果。四模型对比、论文图和slides保留。

已删除非DDM/非转移模型中的其余五条件联合试验：旧后验最大概率STOP、
三种choice的五条件共享观测及条件专属观测，共8份拟合；同步删除专属入口、测试分支、图和文档。
独立高斯模块（含16份拟合与4份smoke）、4组最优行为agent及相关代码与结果全部删除。
不恢复这些分支，不保留旧checkpoint兼容入口。
有遗忘联合DDM的共享观测器、AdaptiveBoundaryRace和扩散求解器继续保留。
三种choice的共享模型类继续服务standard和individual，不能随删除的实验一起删除。

保留权重、配置、划分、缓存预测、模拟和图保持原值；不重拟合或读取TEST。
原始与processed数据、历史bak、一阶转移、论文图1–6、当前slides不改写。
节点均值(mu-3.5)/2.5，路径均值(mu_path-10.5)/7.5；两项STOP公式不变。
三种choice不含kappa；mask内共享q_near/a_far/记忆/读出，只有gamma条件专属。
无遗忘DDM的旧代码和数据此前已删除，已有历史对比图和slides仍保留。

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

入口`path_confidence/run_two_confirmation.py`；两猴mask四条件联合、No mask独立。
PosteriorConfirmationModel的choice为pi=q，PathComparison精确树递推处理共享节点和并列均分；
不采样、不枚举6^14。保留独立NumPy概率审查。注视43→14使用原始均值尺度。
STOP只有`b+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)`，不依赖最大后验概率。
配置标记include_confidence=False仅做校验，不提供True分支；类路径和state键不改。
schema为bayesian-dynamic-decision-posterior-two-confirmation-stop-v1。
mask626参数、No mask623；No mask完整TRAIN，Yaya20=9219、Xixi5=2088，不降采样。
gamma惩罚0，500轮、验证选模；结果和三seed模拟均已完成。详见docs/posterior_confirmation.md。

## 清理约束

保留模型批量/单步回放、loss、固定seed模拟须与清理前一致。
不得按文件名误删共用模块；不自动提交，不重拟合，不重新打开TEST。
