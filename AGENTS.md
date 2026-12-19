# AGENTS.md

使用`i-have-adhd`技能，直到用户明确关闭。未明确要求时不用多agent；GPU并行指独立拟合进程。

## 当前保留范围

[实验注册表](configs/experiments/registry.yaml)保留编号 1、2、12、15、17 共 34 份三阶段拟合。用 `python scripts/run.py --list` 查看。保持原编号，不恢复已删除实验、旧 checkpoint 入口和历史对比流程。

- 论文主模型 15 Belief-Guided Search 和 17 Hybrid 分别读取 `data/fits/belief_search/` 和 `data/fits/hybrid/`。Tree＋History、History Choice、History STOP、去掉 STOP 损失的补充分析和正式模拟单独管理。
- 参考模型为 1 非 DDM（含 Yaya BHV 补充批次）、2 有遗忘 F8-8 DDM、12 K=8 采样更新，以及独立的 Value STOP 和 Best Path STOP。保留 DDM 共享观测器、AdaptiveBoundaryRace 与扩散求解器。
- 12、15、17 每只猴子 No mask 与 c=1 分别拟合，三个低 contrast 联合拟合。固定 q_near=1、a_far=0，STOP 使用两项确定性和正时间系数，按深度加权选择，终点 STOP 和选择的损失权重为 1。15、17 用期望更新，17 用 Tree＋History 预测眼动。

保留权重、配置、划分、缓存预测、模拟和图保持原值；不重拟合或读取TEST。
原始与processed数据、历史bak、一阶转移、论文图1–6、当前slides不改写。
节点均值(mu-3.5)/2.5，路径均值(mu_path-10.5)/7.5；两项STOP公式不变。
无遗忘DDM的旧代码和数据此前已删除，已有历史对比图和slides仍保留。

## 模型与数据约定

核心在 `src/uncertainty/`，任务、数据、信念、决策、模型、训练、模拟、评估和实验调度分别维护。旧包 `bayesian_dynamic_decision` 仅转发历史类路径。配置在 `configs/`，正式拟合入口在 `scripts/fit/`，参考模型入口在 `scripts/legacy/`，论文分析和绘图在 `scripts/figure1/` 至 `scripts/figure5/`，共用方法在 `scripts/shared/`，其他分析在 `analysis/`。旧论文图的代码与图片归档在本地 `bak/paper/` 和 `bak/figures/paper/`，统计数据在 `bak/data/paper/`，旧图专用测试在 `bak/tests/regression/`。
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
训练从配置和冻结划分初始化，独立于基准权重；默认1500轮、patience100、每5轮验证。
loss沿用完整停止时刻与choice似然，gamma正则.01mean(gamma)；验证NLL等权选epoch。

模型与模拟类路径不改。单条件视图只用于回放/模拟，不是独立拟合模型，不保存成独立checkpoint。
联合模型和论文复用 `experiments/diffusion.py` 与 `analysis/evidence/`。保留必要数学测试。
193/48训练网格对769/96完整VALIDATION核查，必要时TEST前统一加密一次，不改参数或选中epoch；
只有全部条件通过才打开TEST。拟合后max30、三seed配对模拟。
统一入口选择模型 2。数值审查与最终评估入口为 `analysis.evidence.pipeline`，默认只到验证。

联合分析只读取joint有遗忘模型及真实行为，不加载已删除独立DDM或非DDM结果。
新生成的每个contrast目录比较两猴；现有含两记忆设置图片为历史材料，暂不删除。共享参数与跨contrast图在figs/summary/。
保留summary/4.1_contrast_evidence、4.2_drift_speed、4.3_drift_distribution；
各contrast仅4.1_evidence_trajectories和4.2_chosen_evidence_by_time，另有c0.0625精确长度对照。
真实侧证据为给定真实T与choice的回顾性后验，终点到B来自条件设定，不是独立机制证据。
停止后是否保留终值以各图定义为准；不能把插值或对齐后的均值斜率当作漂移率。
误差/分位范围、支持量及三seed任务聚类口径见docs/diffusion_race.md，不改已有缓存数值。

## 新实验的结果保护

- 已有归档只读，新训练写入 `data/fits/`。禁止把没有数据指纹的旧权重当作新实验的续训状态。新任务复用前核对 schema、配置、划分、训练与验证数据指纹、权重、选轮历史。
- `scripts/run.py` 根据完整训练状态自动续训，单任务使用 `scripts/fit/one.py --resume`。手动停止在运行目录创建 STOP。恢复前移除 STOP，保留原参数、设备和总轮数。仅有权重时不得自动从头训练。
- `load_dataset` 默认不构造 TEST 子集。基准预测图和汇总默认 validation，按 train、validation、test 分目录。不得因绘图而触发 TEST 评估。只有获得用户明确授权才运行最终评估。
- 训练流程修改时，用合成数据检查连续训练和断点恢复一致，运行 `python scripts/verify.py --all`。有原设备时再用 `--replay` 核对验证预测与模拟。

## 开发与验证

KISS；避免不必要抽象、防御与兼容层。路径用pathlib，随机过程暴露seed。
清理前后保留模型的权重、回放、loss、模拟和指标必须数值一致，不重拟合或重新打开TEST。
数学、loss或任务定义变更同步文档与数值测试。交付运行相关测试、CLI帮助与smoke-test。
不提交缓存、临时文件或拟合输出；不自动提交现有工作区。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/legacy/baseline/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/legacy/diffusion/fit.py --group xixi_bhv --device cpu --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

## 清理约束

保留模型批量/单步回放、loss、固定seed模拟须与清理前一致。
不得按文件名误删共用模块；不自动提交，不重拟合，不重新打开TEST。
