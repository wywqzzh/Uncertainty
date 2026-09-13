# 固定 belief 的 sequence 线性读出对照计划

日期：2026-09-13。状态：linear43模型、训练配置及公共回放支持已实现；未启动正式拟合。
计划依据代码：`92bf077047662518fadbc518cd8a60f36718d515`。

## 1. 问题与实验边界

在产生 MLP16 测试眼动 Top-1 63.5455% 的 sequence 协议下，用直接线性读出替换
MLP 隐藏层，检验同一份 belief、同一输入、同一训练预算下的预测能力。
本轮只新增一个候选 `linear43`，完成50个初始化的训练、验证选择和一次冻结测试评价。
“一次拟合实验”指完整的一轮50起点对照，不是仅运行一个随机种子。

主要问题是：直接线性读出能在多大程度上保留 MLP 的眼动预测表现？
同时报告最终路径选择表现，不能仅报告眼动最高值或最低综合分数。
不预设必须达到63%，不以结果高低作为程序验收条件。

对照只使用已经冻结的 MLP16 seed1240；baseline 为历史参照。
不重新训练旧 MLP、不重新挑选旧 MLP seed、不用 GRU 的最高测试数值替代主对照。
旧测试 session 已被查看，本实验属于历史固定留出上的后续开发对照，不称新盲测。

本实验不是 `categorical_linear.yaml` 的28维、带手工bias、联合观测参数拟合。
也不是 belief_prediction 的 R4 三折开发实验；不得混用这些协议或指标。

## 2. 固定数据和时间划分

数据：`data/processed_eye/Xixi_mask_bhv/Xixi_mask_bhv-c0.0625_dedup.joblib`。

SHA256：`b1eaafa54e593ccab73fc91d0cdaddbb98f97f8f89b9a745584bed144053dd57`。

直接复用 `scripts/descriptive/sequence/configs/split.yaml`，不随机重新划分。
按已有加载器保留 `choice_valid` trial；不改变去重、空序列、节点或路径编码规则。

| 子集 | session | 合法trial | 眼动预测 |
|---|---|---:|---:|
| Train | 260717、260719、260721、260722、260723、260724、260725、260726、260727、260729、260730、260731、260801 | 3357 | 22438 |
| Validation | 260802、260803、260804 | 791 | 5042 |
| Test | 260805、260806、260807 | 833 | 5404 |

Train 包含5条空眼动序列，Test包含1条；空序列贡献选择loss，不贡献眼动loss。
正式执行时核验完整trial ID顺序、session归属、有效长度与上述计数。
验证失败先查数据来源，不通过额外过滤使计数凑齐。

训练阶段仅准备Train/Validation特征和指标。读取源DataFrame进行哈希、划分检查
不等于评价Test；Test的belief、预测和性能只在新候选冻结之后计算。

## 3. 固定 belief 和43维因果输入

使用 `scripts/descriptive/sequence/configs/belief_anchor.yaml`：

| 项目 | 固定值 |
|---|---|
| 快照SHA256 | `55eb08a1747a94ed3830549a68839c41252f438d66483c21d2595cc9af0103a6` |
| 历史来源 | joint-c03，seed1353；仅作来源标识，不加载已删除源文件 |
| q_near | 0.894173534389064 |
| a_far | 0.0 |
| gamma | 5.323548782078812 |

其余模型设置全部沿用快照：六类别均匀先验、原混淆矩阵、中心观察、原始平均posterior
递推、无遗忘。用真实过去fixation更新全部节点。训练不修改观测参数。

每个预测位置使用：

`x_t = [14个原始均值mu, 14个归一化熵H, 上一个节点的15维one-hot]`。

均值不除以6、不做z-score；熵为 `-sum(b log b)/log(6)`。one-hot编码中心0及节点1..14。
第一个输入为中心观察之后的belief和中心one-hot。后续输入只含已发生眼动的信息。
终点输入使用最后一次观察更新之后的belief和最后一个节点one-hot；空序列使用中心状态。

不输入下一眼、未来时长、最终选择标签、trial最终长度特征或session编码。
长度只用于mask和终点定位。无需时长文件；若复用历史45维缓存，仅取前43维，
并在Train/Validation核验与不加载时长直接构造的43维输入逐元素相同。
复用 `recurrent/data.py::make_inputs` 和 `prepare_subset` 的已有时序约定。

## 4. 唯一结构变化

原MLP：`h_t = tanh(x_t W_h + b_h)`，`43 -> 16`，两个头共享h。

新模型：

```text
眼动 logits_t = x_t W_eye + b_eye       W_eye: (43,14), b_eye: (14,)
选择 logits   = x_terminal W_choice + b_choice
                                           W_choice: (43,8), b_choice: (8,)
```

分别对14节点和8路径做softmax。没有隐藏层、激活、递归状态，也不叠加categorical
手工几何bias、MI或path gain。上一节点one-hot允许模型学习当前节点相关的截距效应。

| 模型 | 训练参数 |
|---|---:|
| 原MLP16 | 1078 |
| linear43眼动头 | 616 |
| linear43选择头 | 352 |
| linear43合计 | 968 |

固定belief参数不计入本轮优化参数，但报告其训练内估计来源，不能说模型完全没有
感知参数估计成本。相同seed用于可复现，不意味着不同维度网络的初始权重逐项配对。
两个头按眼动、选择顺序用Torch默认Linear初始化；不把初始化改成全零。

解释边界：直接替代同时改变非线性、共享隐藏表示和参数化方式，并略减参数量。
直接线性模型两个头没有共享可训练参数，选择loss不向眼动头提供直接参数梯度；
但两者仍受共同的验证checkpoint选择和全模型梯度裁剪影响。因此不得声称这是一项
仅隔离tanh作用的消融。单独的共享线性隐藏层对照不在本轮范围。

## 5. 训练目标、优化和预算

保持 `sequence_loss` 原实现，训练平均长度固定为 `22438/3357`。
对含B条trial的minibatch：

```text
L_batch = (sum_eye_NLL + 2 * sum_eye_accuracy_surrogate) / (B * train_mean_length)
          + 0.3 * sum_choice_NLL / B
accuracy_surrogate = sigmoid((max_wrong_logit - true_logit) / 0.02)
```

sum只覆盖有效预测，不包括padding；choice覆盖batch内全部trial。
不得用当前batch的有效fixation数替换固定训练平均长度归一化。
gamma正则 `0.01 * gamma` 是固定报告常数，不参与网络梯度或验证选参。
不增加L2、权重边界、dropout或新的accuracy超参数搜索。

| 项目 | 设置 |
|---|---|
| 优化器 | Torch Adam，除lr外沿用原代码默认参数 |
| 学习率 | 0.001 |
| minibatch | 128条trial，不是128个fixation |
| 最大epoch | 300 |
| patience | 30 |
| 有意义改善阈值 | 相对验证分数改善1e-6，仅控制patience |
| 梯度裁剪 | 全模型梯度范数上限5.0，保持原实现 |
| dtype | float64 |
| 初始化 | seed1234..1283，共50个 |
| shuffle | 每seed独立NumPy RNG，每epoch打乱训练trial |
| 执行 | CPU、进程内单线程、确定性Torch算法 |

训练设置以原 `recurrent.yaml` 和实际fit代码为准。使用已有BayesianBrain环境运行Torch，
记录Torch/NumPy版本和device；若与旧MLP版本或设备不同，明确记录差异，不声称逐位复现。
正式执行前核查旧checkpoint的实际配置与本表一致。
计划编写时已直接核对seed1240：CPU、Torch `2.1.2+cu121`、NumPy `1.26.4`，
43维输入、1078参数，最佳epoch296；保存的训练超参数与本表一致。

每epoch完整计算Train/Validation指标，保存history；任何严格降低验证分数的epoch
都可更新checkpoint，不以patience阈值限制checkpoint保存。等分保持较早epoch。
每个seed只保存一套验证最佳权重，不保存全部epoch权重。

50起点是固定比较预算。即便线性模型达到300epoch上限，也先保留实际结果和退出状态，
不根据Test反复提高epoch、学习率或seed预算；额外优化属于后续独立协议。

## 6. 验证选择与一次测试评价

选择分数完全复用sequence协议：

`S_V = validation_eye_NLL / validation_predictions + validation_choice_NLL / validation_trials`。

它不含accuracy surrogate、gamma正则，也不在choice项乘0.3。
不使用belief_prediction的0.01-NLL容差加Top-1规则。

每seed以最低S_V选epoch；50份结果复用 `evaluation.select_main` 选择主seed：
S_V在最低值的1e-10以内视为并列，按保存训练objective、seed依次决胜。
主seed不得由训练盆地、测试Top-1或测试NLL决定。

冻结前仅核验Train/Validation回放与保存指标一致，50个seed均已完成且结果有限。
记录所选seed、epoch、配置、数据/快照/权重校验信息、候选文件哈希及选择规则。
训练“盆地”或多起点分布只作为优化诊断，不替代验证选择。

随后只对主seed计算一次Test预测和指标；不对50个seed逐个评分Test。
历史MLP和baseline的Test对照只读取原 `final/evaluation.joblib` 的已保存统计，
不再次评分它们的Test，也不修改旧manifest或旧结果。
评价完成后画图读取保存统计，重复运行应复用匹配的已保存Test评价。

主要历史参照：

| 模型 | Test眼动Top-1 | Test眼动Top-2 | Test眼动NLL/次 | Test选择Top-1 | Test选择NLL/trial |
|---|---:|---:|---:|---:|---:|
| MLP16 seed1240 | 63.5455% | 87.8793% | 0.963745 | 57.5030% | 1.170581 |
| baseline seed1379 | 57.1429% | 74.2413% | 1.306746 | 52.8211% | 1.236205 |

MLP源文件：`exploration/categorical_sequence/04_recurrent/mlp16/data/`
`Xixi_mask_bhv-c0.0625_dedup/Xixi_mask_bhv-c0.0625_dedup_seed-1240.joblib`。
源SHA256：`8104c581358daad6f98741d3408c9aa2480762e7640223ec1e83965bc8ace06f`。

## 7. 指标、区间与结论规则

主要报告Test眼动Top-1及相对冻结MLP的百分点差。并列报告Train/Validation/Test的
眼动Top-2、眼动平均NLL、选择Top-1/Top-2、选择平均NLL和综合S。
同时给出各子集有效trial与预测数量。

诊断包括每一步眼动准确率及样本数、三个Test session分别的表现、14类眼动与8类
选择混淆矩阵、训练/验证学习曲线、50seed验证分数分布、最佳epoch及停止原因。
第二眼是已知薄弱环节，单独展示，但不据其分数修改模型。

复用 `evaluation.paired_intervals`：linear减MLP，2000次session内分层的trial配对
bootstrap，seed20260912。先检查trial ID、session与预测数完全对齐。眼动accuracy
按预测数加权，choice按trial加权；重采样保持一个trial内部全部眼动在一起。
保存六个主要指标差与95%区间，不把session内trial区间称为跨被试泛化证据。

没有预设统计等效界值，因此差值区间跨零只能解释为尚未检出明确差异，不能证明等效。
若线性接近MLP，只能说明这一协议下无需MLP隐藏层也能取得接近表现；若明显下降，
说明完整MLP参数化在本设置下有收益，不独归因于非线性或真实心理机制。
仅3个Test session、同一被试同一条件、历史测试已被查看、优化与选参不确定性均需保留。

## 8. 输出目录与保存约定

新根目录建议固定为 `exploration/categorical_sequence_linear_eye/`，只含本次linear43。
组织方式沿用全数据categorical目录的 `data/<dataset>/` 和根目录 `figs/`：

```text
exploration/categorical_sequence_linear_eye/
  data/
    Xixi_mask_bhv-c0.0625_dedup/
      Xixi_mask_bhv-c0.0625_dedup_seed-1234.joblib
      ...
      Xixi_mask_bhv-c0.0625_dedup_seed-1283.joblib
  figs/
    Xixi_mask_bhv-c0.0625_dedup/
      learning_curves.png
      seed_diagnostics.png
      train_validation_test.png
      step_session_accuracy.png
      confusion_weights.png
    comparison/
      linear_vs_mlp.png
      paired_differences.png
```

每seed一个joblib，包含实际配置与划分、固定belief来源、权重、最佳epoch、history、
Train/Validation汇总与trial级统计、停止原因、耗时、峰值内存、环境版本、代码commit。
为解释学习进展，明确区分最佳验证epoch的训练objective与history中最低训练objective。

不额外保存summary CSV/JSON、日志、第二套fit文件或全部belief轨迹。
全局选择信息先原子写入本轮主seed的joblib；测试后再原子补充其 `test` 和
`comparison` 字段，保存主seed的冻结权重摘要和50个候选的测试前哈希记录。
其他seed不添加Test字段。不得覆盖已有历史实验文件。

Train/Validation共享特征缓存使用临时目录，任务结束后清理，不当作正式结果。
续跑只接受配置、数据哈希、快照哈希、seed、模型结构、特征schema一致的文件；
改变协议使用新输出目录。已有测试记录只可复用，不自动重新选参或覆盖。
本轮实验结论写入独立中文结果文档，引用上述joblib与图，不改写历史报告。

## 9. 实现任务与数值验证

正式实施时按以下五步推进；本计划保留实验全流程，模型与入口实现不等于已完成正式实验。

1. 在 `src/uncertainty/benchmarks/recurrent.py` 的现有接口加入直接linear编码路径，
   或等价的最小实现，保持输出 `(N,T,14)` 与 `(N,8)`、padding和终点语义一致。
   不修改categorical belief数学，不影响已有MLP/GRU参数键与回放结果。
2. 新建sequence线性实验配置及薄脚本入口，复用现有输入、Adam训练、loss、指标和
   选参函数；增加独立扁平结果目录支持。显式映射模型名，避免旧代码的else分支
   将linear误识别为GRU。命令帮助必须清楚说明50seed、输出目录及Test隔离。
3. 数值测试覆盖：直接线性公式与梯度、968参数计数、眼动/选择头梯度边界、空trial、
   padding无污染、中心/末眼输入时序、真实未来标签不进入输入、确定性训练、
   选择规则与resume校验。验证MLP既有Train/Validation输入和输出不变。
4. 运行3条训练trial（包含可用空序列案例）、2epoch的smoke，不保存正式fit。
   再运行一个seed的3个完整Train epoch并评价Validation，测每epoch时间与峰值内存，
   不评分Test、不保存成正式起点。这个固定小预算用于执行核验和估时，不用于调参。
5. 检查资源后运行50个正式seed；冻结验证选择；一次Test评价；从保存统计画图，
   核验指标、哈希和文件完整性，写结果说明。

相关验证使用真实公共实现，不在测试或脚本复制一套loss或belief公式。
针对性测试通过后按变更影响运行sequence回归；说明可选依赖跳过项。

## 10. 资源、预计时间和完成标准

现有BayesianBrain环境、CPU外层seed进程池，Numba/BLAS/OpenMP/Torch每进程单线程。
并行上限50，实际worker数根据测得的单进程峰值和实时可用内存选择。
建议沿用原执行保护形式：`1.25 * worker_peak_GiB * workers + 20 < available_GiB`；
其中worker_peak至少取本轮实测峰值与原脚本保守预算1.5GiB的较大者，且计入其他活动池。

计划阶段不引用local模型毫秒评分速度推断本实验时长。
实现与针对性验证暂估30–60分钟；正式训练时间在上述3epoch测量后给出具体估计：
`50 * 300 * 实测每epoch时间 / 实际worker数`，另计并行争用、序列化及一次评价开销。
该公式按300epoch上限估计，不保证所有seed会早停。

完成标准：50个唯一seed的有限结果及真实退出状态；原数据、旧实验不变；
Train/Validation/Test支持数量正确；只由Validation选定一个主seed；
主seed的Test和配对区间可从保存trial统计复算；图与joblib一致；
无临时输出、重复fit或多余summary文件。达不到63%不构成失败，也不触发自动扩大搜索。
