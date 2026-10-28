# 联合 DDM 的三个候选实验

用户已授权在Xixi五条件上并行拟合与后续分析。候选8项及joint回归19项测试通过，三候选CPU smoke通过。现有 joint、独立 DDM 和非 DDM 结果保留。

## 固定实验范围

首轮 Xixi BHV 四个 contrast 加 Xixi5 reference，共五条件联合拟合，无遗忘。
沿用各条件正式基准的合法 trial、seed1234 和已有 TRAIN/VALIDATION/TEST 划分。
共享观测精度、注视网络、分数网络、边界及 rho；五个 gamma 分别学习。
五条件每次各128个 TRAIN trial，等权梯度，Adam lr0.001，float64，梯度裁剪5，
最多1500 epoch、patience100，验证间隔5。新候选从头初始化，不加载旧权重。

| 候选 | 注视 | 路径分数 s | 观测 | 联合参数量 |
|---|---|---|---|---:|
| 当前基准 | 43→14 | 28→8(tanh)→8(tanh)→8 | 平均后验 | 1001 |
| A full_belief | 99→14 | 84→8(tanh)→8(tanh)→8 | 平均后验 | 2233 |
| B deeper_network | 43→32(tanh)→16(tanh)→14 | 28→8(tanh)→8(tanh)→8(tanh)→8 | 平均后验 | 2631 |
| C sampled_observation | 43→14 | 28→8(tanh)→8(tanh)→8 | 随机观测 | 1001 |

A 将14×6个节点概率按节点/价值顺序展开成84维，注视加15维上一位置 one-hot。
不添加均值或熵特征。线性注视头不能直接从概率计算熵，因此 A 的下降不能单独证明完整 belief 无用。
B 增加两个网络的深度；DDM仍以8作为隐藏宽度。三个候选均使用原漂移
`v_t=s_t-rho*s_(t-1)`、初始前一分数0、共享固定正边界和单位扩散尺度。

## C 的采样与概率

每次中心观察及节点注视，对全部14个节点按 `P(o|真实价值, 当前注视位置, gamma_c)` 独立采样类别。
真实价值只作为环境产生观测的条件；节点后验按抽到的观测与原核做 Bayes 更新。
继续使用全视野观测，不把周边节点删掉。padding 不更新 belief。

训练每个 trial 保留4条完整感知历史。前向 Gumbel-Max 为真实离散类别，反向使用
straight-through Gumbel-Softmax，固定温度0.5。观测核及全部网络仍联合更新。
这是有偏的连续松弛梯度，不能声称精确离散梯度或精确 MLE。温度不是新增可学习参数。
TRAIN 每次更新刷新随机数；保存 torch/NumPy/CUDA RNG 状态用于续训。
VALIDATION 使用独立固定 seed47291，以 trial ID 和条件生成每个 trial 的随机数，
不依赖 batch size；增加粒子数保留原有随机历史前缀。32条历史验证选 epoch，64条检查稳定性。
无梯度回放每次最多计算4条历史的DDM，再统一混合，降低参考网格的峰值显存；不是平均各分块loss。

令第k条历史的注视概率、STOP hazard、终点条件选择概率为 f_kt、h_kt、c_k。
在状态t预测前，历史权重为：

\[
w_{k,t}\propto\prod_{j<t}(1-h_{k,j})f_{k,j}(a_j).
\]

当前 STOP 概率为 \(\sum_k w_{k,t}h_{k,t}\)。已继续时，下一注视的概率为：

\[
P(a_t\mid\mathrm{continue},H_t)=
\frac{\sum_k w_{k,t}(1-h_{k,t})f_{k,t}(a_t)}
     {\sum_k w_{k,t}(1-h_{k,t})}.
\]

终点路径概率使用 \(w_{k,T}h_{k,T}\) 归一化后的权重汇总 c_k。
权重仅使用已经发生的注视和存活；真实终点及 choice 不进入更早预测。
不能直接逐时平均各粒子的 softmax，不能平均粒子 loss，也不能先平均 belief 再读出。
每条粒子的 DDM 仍由现有吸收扩散求解器积分，不另外采样 DDM 轨迹用于训练。

对混合后的条件概率使用现有尺度：注视 CE/(batch×TRAIN平均次数) +
停止时刻NLL/trial + 条件choice CE/trial + 0.01×mean(gamma)。未归一化的
fixation/STOP/choice log likelihood 相加，等于粒子联合行为概率先平均再取log；
注视项仍按基准独立归一化。K=1应精确恢复单条历史的原loss。
有限K及松弛带来近似，仍需运行数值与采样检查后才能评估效果。

## 程序与输出

模型在 `src/uncertainty/bayesian_dynamic_decision/race_candidates.py`；
所有CLI与读写在 `scripts/descriptive/bayesian_dynamic_decision/race/candidates/`。
独立schema为 `bayesian-dynamic-decision-joint-race-candidates-v1`。
现有 joint trainer 仅新增可选的建模/验证回调，默认基准行为不变。
候选配置、网络形状及schema一同保存，不给旧checkpoint改标签。

默认输出：

```text
exploration/bayesian_dynamic_decision_race_candidates/
  full_belief/xixi_bhv/no_forgetting/
  deeper_network/xixi_bhv/no_forgetting/
  sampled_observation/xixi_bhv/no_forgetting/
  <candidate>/figs/<dataset>/
  batch/xixi_bhv/
  comparison/xixi_bhv/
```

每个模型目录的 `joint_seed-1234.joblib` 保存参数、训练历史和split；`training_state.pt`
保存完整续训状态。`data/<dataset>/test_prediction.joblib` 是因果概率回放。
三个seed的闭环模拟仅输入同批合法任务的奖励，max_fixations30，生成数据保留原字段。
独立 `candidate_state_seed-*.joblib` 保存belief、DDM证据、停止时刻、截断标记及采样观测；
真实观测类别为0..5，平均后验候选和padding为-1，支持逐步重放。

运行命令示例：

```bash
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_race_candidates.py'
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/candidates/benchmark.py --candidate sampled_observation --device cuda:0
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/candidates/fit.py --candidate full_belief --device cpu --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/candidates/run.py --devices cuda:0 --max-workers 3
```

`benchmark.py`只在TRAIN上计时前向/反向，不更新参数、不保存结果；实际运行前先测速。
`run.py`默认只拟合至VALIDATION结束并汇总验证结果，不自动打开TEST。
确认设置后可用同一run命令加 `--finalize`；完成的拟合会跳过，三个拟合全部成功后再分析。
也可单独运行 `analyze.py --candidate ... --finalize`。原独立及joint目录不写入。
已完成的候选可按用户要求提前分析，不等待其他候选训练。单候选分析使用文件锁，
后续队列复用参数hash及模拟seed一致的完成标记，避免并发写入和重复打开TEST。
用户要求A/B可视化与joint保持相同分析口径，不提供基准对比图。运行
`report.py --candidates full_belief deeper_network --max-workers 5`，只读取各自已完成的
评估与三seed模拟，在每个候选的`figs/reference/`、`c1/`、`c0.25/`、`c0.125/`、
`c0.0625/`及`summary/`保存预测、参数、客观行为及证据图。每个候选独立展示，
不混入旧模型、其他猴子或遗忘分支。原始结果与参数保持不变。
复用joint的吸收bridge、64次停止时间后验积分、任务聚类SEM与bootstrap、逐trial漂移
及分位数定义；真实历史的潜在证据依赖真实T和choice条件，不能视为神经测量。
原两步长度分组保留，c0.0625另保留精确T分组的停止平台及10–90%分位带。
报告先完整写入临时目录，成功后更新本候选图片，不触及旧joint图片。`report_status.json`
记录完成状态；不因画图重拟合、重开TEST或重生成模拟。
`--resume`只从相应完整训练状态续训，已开放TEST的checkpoint不允许继续选模。

## TEST之前的检查

1. 所有五条件的32/64历史比较：验证选模分数差<0.02，各阶段概率MAE<0.01。
   失败时保留诊断并关闭TEST，不能以TEST选择采样数或温度。
2. 相同感知随机数比较当前网格与769点0–80、96点积分：有效状态最大STOP/choice概率差<0.005，
   截断距离尾概率<1e-6。C用64条历史做这一检查。
3. 若网格失败，允许TEST前统一加密一次，参数和选中epoch不变；最终网格再次检查采样稳定性。
   仍失败则不评估TEST。检查阈值在拟合前固定，不为通过而随结果放宽。

冻结后评估注视top1/top2、整体和终点STOP、choice及各项NLL，再生成相同任务三seed模拟。
比较次数分布均值/标准差/尾部、Wasserstein、截断率和描述性AIC/BIC。
AIC/BIC基于未归一化TRAIN联合NLL，checkpoint不是MLE，C还有有限粒子误差，不作为严格模型证据。
预测/观测/次数图按数据集保存，共享训练和网络权重只在候选的summary/group画一次。
客观行为图复用原分析函数，读取第一个模拟seed，与真实合法任务配对；
候选比较仅在独立comparison目录，不改joint原证据图或将C的平均belief当成完整潜在轨迹。

## 验证状态

新增测试覆盖结构/参数量、padding/零注视/梯度、手算两历史联合概率、单历史loss退化、
观测后验枚举、随机数前缀与分批不变、checkpoint往返、条件快照以及模拟观测重放。
已通过8项候选测试、19项joint回归测试、相关证据分析测试和三候选CPU smoke。
单独GPU训练计时：A约18.31秒/epoch、B约13.47秒、C约20.05秒，不含完整验证；
峰值显存A/B各约1.2GB、C约4.8GB，正式运行在一张RTX4090上三个进程并行。
完整拟合、数值审计及结果是否通过需以结果目录状态为准，不能用smoke结果代替正式结果。

Xixi五条件的三个候选均已完成1500轮训练、VALIDATION数值检查、TEST评估及三seed模拟。
最佳epoch：A1470、B1480、C1485。C还通过全部五条件32/64历史的采样检查，
测试集五条件等权平均：注视59.31%、整体STOP86.66%、终点STOP30.51%、choice58.70%。
A/B各完成76张PNG、9份PDF的joint式完整分析；C仅完成基础图，尚未生成完整证据后验图。
旧结果641份文件hash核对通过。本仓库不提交拟合输出、图片或分析缓存。

正式Xixi批次由systemd用户服务uncertainty-race-candidates-xixi执行，三个候选共享cuda:0。
只读monitor服务每60秒写batch/xixi_bhv/monitoring/latest.json和history.jsonl，完整流程完成或失败后自行退出。
比较脚本生成验证/测试summary.json及逐条件模拟距离表，并核对启动前641份旧结果hash。
