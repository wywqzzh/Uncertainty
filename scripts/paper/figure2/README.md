# Fig.2：一阶转移模型能解释哪些探索行为

主图：[figure2_exploration_process.png](../../../figures/paper/figure2/figure2_exploration_process.png)。独立a–c和PDF/SVG位于 `figures/paper/figure2/`。模型、模拟及新统计位于 `data/paper/figure2/transition/`；之前 `process/` 的统计留作历史记录，新图不读取它们。

## 运行

```bash
conda activate BayesianBrain
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/analyze.py --smoke-test
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/analyze.py --max-workers 3
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/analyze.py --motif-tests-only
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/analyze.py --search-tests-only
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/analyze.py --reward-tests-only
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/analyze.py --reward-curves-only
PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 python scripts/paper/figure2/plot.py
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_paper*.py'
```

模型通过TRAIN计数直接估计，用CPU即可，不涉及神经网络优化。默认三进程处理十份数据。`--dataset`可指定一份，`--repeats 128`、`--bootstrap-draws 1000`、`--seed 1234`控制模拟与分析；同一seed的任务随机流与worker数量和任务顺序无关。Bootstrap沿用共享分析工具的固定seed1234，区别于模拟seed。

已有统计时用`--motif-tests-only`更新d、`--search-tests-only`更新b。`--reward-curves-only`只读保存state，新增c的绝对概率与各自区间，不改原检验；`--reward-tests-only`同时更新残差检验与绝对曲线。均不重新拟合或模拟，完整分析入口包含这些统计。

`--smoke-test`仅使用TRAIN/VALIDATION各8个trial，不评估TEST或保存正式参数、模拟。指定单份数据运行会把根目录汇总表更新成这一份；完整组图前应不带`--dataset`运行全部数据。

## 模型与范围

唯一新增的统计基线是 `src/uncertainty/bayesian_dynamic_decision/transition.py` 的 `TransitionModel`：

\[
Q_{ij}=\frac{N^{\mathrm{train}}_{ij}+0.5}{\sum_{k\ne i}N^{\mathrm{train}}_{ik}+6.5},\quad j\ne i;
\qquad Q_{ii}=0.
\]

下一眼只取决于当前节点：

\[
P(a_{t+1}=j\mid a_{1:t},R)=Q_{a_t,j}.
\]

每猴、每条件独立一张14×14表。行内13个允许目标之和为1，没有时间、奖励、访问历史、STOP或choice参数。无TRAIN转移的行采用均匀的非对角先验；中心0不参与模型。固定先验0.5不使用VALIDATION或TEST调整。

保持原合法trial、trial划分和Yaya masked r=2.4筛选。原joint checkpoint仅用来读取既有划分，不使用其参数或预测。拟合只用TRAIN；VALIDATION报告预测、不选模型；行为比较只用已有TEST。每个TEST任务保留真实首点与T，随后自行采样128次，保存完整序列；零次trial生成空序列。因而首点、长度分布和自主停止不属于模型被检验的解释能力。原六类Bayesian/DDM主模型不变。

## 四个panels

顺序为：a转移基线 → b搜索推进 → c奖励调节 → d多步序列模式。

| Panel | 检验 | 实际与模型如何比较 |
|---|---|---|
| a | 一阶模型是什么 | TRAIN-only转移表，2猴×5条件，白—橙统一线性色标0–1；与旧图全数据描述矩阵区分 |
| b | 搜索推进、两侧子树组织 | 真实减模型的不同节点比例差、跨侧概率差，均为百分点；不同节点比例=截至第t眼的不同节点数/t。横轴和0参考线保留；绝对比例曲线在补充图 |
| c | 已看奖励的关联 | 六奖励水平，根/中层→直接子节点及跨侧；真实点及各自误差条、一阶预测虚线及区间，纵轴0–100%绝对概率；无主图星号 |
| d | 多步搜索模式 | 六种片段在T≥3的留出trial中是否至少出现一次；画真实比例减128次模型均值，单位百分点，星号为Holm校正后P<0.05 |

d的六种模式预先固定、允许重叠：连续父→子→孙(1→3→7)；父→孩子→其兄弟(1→3→4或3→7→8)；孩子→父→另一个孩子(7→3→8)；同侧另一局部分支再下钻(7→4→9)；跨侧再下钻(7→2→5)；左右侧返回(A→B→A，压缩同侧连续访问后统计)。除侧返回外均要求相邻访问，返回等价于至少两次跨侧。不能把各行比例相加成策略占比。

大子树是L={1,3,4,7,8,9,10}和R={2,5,6,11,12,13,14}，包含两个根节点。局部三节点分支仅用于d的同侧换分支定义；不再用局部stay混合不同层级的动作。

## 条件检验与不确定性

生成检验：每个任务的128条序列先求平均，再对任务/session统计；相同首点和长度使每个时间点的真实与模型风险集完全相同。显示前15步并要求每个条件至少20个贡献任务。尾部的不同任务人群不能当作固定人群的时间变化。

同状态条件检验：只在真实还有下一眼的状态，计算模型的动作集合概率。例如根1下钻是Q[1,3]+Q[1,4]，跨侧是当前行中另一侧七节点概率之和。当前侧coverage为截至当时访问过的该侧不同节点数(1–7)，包括根；它不是trial最后的覆盖数。coverage曲线保留每个bin真实节点构成，不因分箱相异就宣称因果影响，模型在相同状态的预测提供位置混合的基准。

b主图覆盖子图显示不同节点比例差：截至第t次注视，先用不同节点数除以已完成注视次数t，再计算真实减128次模拟均值，并对达到该步的trial平均。显示值为100×(U_real−mean(U_model))/t，单位百分点；分母是t，不是任务的14个节点，也不是该trial最终长度。正值表示相同注视次数下真实探索覆盖效率更高。跨侧子图仍为同一真实历史状态的实际跨侧指示值减模型解析概率，在当前侧coverage相同的状态内按状态计权平均，单位仍为百分点。两猴同类指标共用y轴范围，均显示0参考线。

继续要求每点至少20个不同trial；覆盖轨迹只画前15步。补充图`supplementary/search_organization_absolute.*`同步显示U/t及相应bootstrap区间。`search_tests.csv`、`trajectories.csv`仍保存原节点计数口径；绘图时覆盖均值及区间统一除以t，主图再乘100。逐时间点的t统计量、P值及Holm结果不受这个正比例换算影响，星号保持不变。主图阴影仍为trial口径95%t区间，不相减两条曲线各自的区间；原统计、拟合和模拟不变。

c的奖励为1、2、3、4、5、6六个单独水平，共同匹配精确step、node、当前是否回访和当前侧coverage，以真实六组共同支持分布加权。模型预测列与真实动作列使用同一批历史状态。模型在匹配node之后的奖励曲线应当平坦，数值检查验证了这一点。客观奖励来自已访问节点；不把未来或未访问节点奖励作为特征。固定形状和奖励混杂仍不能分开。

b、c、d以trial为独立单位，不读取session标签。d和b覆盖数用普通单样本t检验；b跨侧按trial聚类；c使用共同匹配估计量的trial影响量计算SE。绝对发生率等补充图保留原有session bootstrap区间，Xixi5单存储session按trial。所有区间均条件于已拟合Q，不含TRAIN参数不确定性。差值不显著不证明模型等价，没有预设等价界限。

### b的五行显著性

四个子图内部顶部各设五行紧凑星号，从上到下依次为No mask、c=1、0.25、0.125、0.0625。只用条件颜色区分，不显示行文字；星号与被检验点的x坐标严格对齐。行距为轴高的4.5%，星号限制在坐标框内，曲线及区间保留在星号区域下方。Holm校正后P<0.05显示一个`*`，否则留空。所有子图、条件和横轴位置作为一个独立于d的检验家族统一校正；不逐条件或逐子图校正。

覆盖数：在每个注视步，使用该步全部trial的真实覆盖数减128次模型均值，按d同一公式计算SE、双侧t检验和95%t区间。前两步差值恒为0，P设为1、不画星号，仍计入校正家族。

跨侧概率：在某个coverage分箱中，trial i有m_i个状态，其实际跨侧指示值减解析模型概率的和为D_i。保留现有按状态加权的均值，并按trial计算聚类稳健SE：

\[
\Delta=\frac{\sum_iD_i}{\sum_i m_i},\qquad
SE=\frac{\sqrt{\frac{N}{N-1}\sum_i(D_i-m_i\Delta)^2}}{\sum_i m_i},\qquad
t=\frac{\Delta}{SE},\quad df=N-1.
\]

N为该bin贡献数据的不同trial数，不是转移次数。同trial重复状态不增加自由度；每trial仅一状态时退化为普通单样本t检验。该SE与按trial聚类的截距回归CR1计算一致。阴影为均值±t_(0.975,N−1)×SE的未校正95%区间；星号使用Holm校正P，两者不必一一对应。`search_tests.csv`及各dataset副本保存均值、SE、区间、t、df、任务/状态数、原始P、校正P；`search_inference.json`记录方法与源文件hash。

### c的绝对概率与补充残差检验

主图c保留六组共同支持及同一真实目标权重；`reward_absolute.csv`分别保存真实与解析模型的概率、SE和95%t区间。
真实点为圆Xixi、方Yaya；五色对应条件，一阶模型画虚线及浅区间。匹配后的模型曲线为水平线是结构约束。
各source区间由各自的trial影响量独立计算，不能移动或复用原残差区间。各自影响量之差与原残差影响量严格一致。
主图不画零差值检验星号；原残差图与全部31个显著点原样保留在`supplementary/reward_guidance_residuals`。
新图与图4c共享指标、配色及概率轴；图2在真实历史上条件预测，图4使用完整自由模拟，不仅凭曲线重叠作模型排名。

每猴、每条件、每转移类别单独匹配，仅保留六个奖励都有状态的stratum。令C_sg为stratum s、奖励g的状态数，D_sg为其中真实动作减模型解析概率的和；M为匹配状态总数：

\[
W_s=\frac{\sum_g C_{sg}}M,\qquad \mu_{sg}=\frac{D_{sg}}{C_{sg}},\qquad
\Delta_g=\sum_s W_s\mu_{sg}.
\]

补充残差图画100Δ_g，单位百分点；主图分别画两个source的加权均值。匹配状态保留率为60.6%–96.0%。每点至少20个该奖励的匹配trial；唯一隐藏点为Xixi5、中层→孩子、奖励1（18个trial）。隐藏该点不改变其他奖励的共同支持或权重。

SE同时计入组内均值和共同目标权重的抽样变化。对每个匹配trial i，C_is是所有奖励的状态数，C_isg和D_isg是该奖励的计数与残差和：

\[
I_{ig}=\frac1M\sum_s C_{is}(\mu_{sg}-\Delta_g)
+\sum_s\frac{W_s}{C_{sg}}(D_{isg}-C_{isg}\mu_{sg}),\qquad
SE_g=\sqrt{\frac N{N-1}\sum_i I_{ig}^2}.
\]

N是六组共同支持内所有贡献trial数，同trial状态先汇总。双侧t近似使用Δ_g/SE_g和N−1自由度，阴影为未校正95%t区间；推断条件于已选共同支持，不包含重新选择支持集或重新拟合TRAIN参数的不确定性。CSV的n记录该奖励的trial数，n_inference=N决定df；两者不要混淆。

180个残差候选点中179个满足样本门槛，统一Holm校正；五行彩色星号只在补充残差图显示，校正后P<0.05标单星。检验某奖励组残差是否为0，不是高低奖励比较。`reward_tests.csv`及各dataset副本和`reward_inference.json`原样保留；主图c读取`reward_absolute.csv`及`reward_absolute_inference.json`。历史三组奖励统计不参与新c。

### d的零差值检验

每个trial先计算`d_i = real_i - mean(model_i, 128 repeats)`。检验H0：平均差值为0。所有数据集统一使用普通双侧单样本t检验，以trial为独立样本；不按session分组、聚类或调整。N为T≥3的TEST trial数：

\[
\bar d=\frac1N\sum_i d_i,\qquad
s_d=\sqrt{\frac{\sum_i(d_i-\bar d)^2}{N-1}},\qquad
\mathrm{SE}(\bar d)=\frac{s_d}{\sqrt N},\qquad
t=\frac{\bar d}{\mathrm{SE}(\bar d)},\quad \mathrm{df}=N-1.
\]

误差条为同一SE计算的未校正95%t置信区间：

\[
\bar d\pm t_{0.975,N-1}\,\mathrm{SE}(\bar d).
\]

两猴×五条件×六模式共60个检验统一作Holm校正。图上单个`*`表示校正后P<0.05，不显著不标；正值表示真实更多，负值表示模型更多。CI未作多重校正，因此CI不跨0不一定有星号。128条模拟仍在各trial内部先平均，不增加独立样本数。该方法以trial独立为假设，暂不考虑session内相关；不能把结果解释为已验证跨session稳定性或猴子总体效应。

计算公式与[SciPy单样本t检验](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html)一致；多重检验使用[Holm step-down校正](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)。检验源hash和设置保存于`motif_inference.json`，每个差值、SD、SE、95%t区间、t、df、原始P及校正P保存于`motif_tests.csv`。历史`motifs.csv`中的bootstrap区间保留，只供绝对发生率补充图使用；d直接读取新的检验表。

## 保存内容

每个 `transition/<dataset>/` 有：

- `model.joblib`：独立schema、Q、固定先验、TRAIN UID、原始split、频率对照。读取后可用 `TransitionModel(record['probabilities'])` 构造模型。
- `simulation.joblib`：原任务UID、值设置、真实序列、T，以及 `(trial, repeat, visit)` 的int8模拟序列；padding=0，使用lengths截取；来源是TEST任务。
- `validation_predictions.csv`、`test_predictions.csv`：逐trial预测NLL与正确数，首点不计分；频率对照也禁止当前节点。
- `motif_trials.csv`、`trajectory_trials.csv`、`states.csv`、`bout_trials.csv`：完整分析源记录。`states.csv`包含同真实状态上的解析模型概率，不是模拟状态。
- 聚合CSV：`transitions`、`motifs`、`trajectories`、`conditional`、`reward_effects`、`side_bouts`、`prediction`、`counts`；根目录合并十份，`provenance.json`保存输入hash、`status.json`记录完成状态。

补充图保留留出预测检查、六模式真实/模型绝对发生率、搜索覆盖/跨侧概率绝对曲线、下一眼新节点概率、同侧bout长度分布。终末bout由trial结束截断，不能解释为主动离开一侧的等待时间。旧汇总热图和stay图已退出本版主图。

## 当前结果

十份模型已完成，7,545个留出任务、965,760条重复序列，seed1234。原TEST曾被查看，所有比较为探索性内部验证。

d的零差值检验已改为trial口径：60项中23项Holm校正后P<0.05，Xixi 10项、Yaya 13项；逐项结果见`motif_tests.csv`。b的170个显示点中121个Holm校正后P<0.05，含89个覆盖数差点和32个跨侧差点；未把固定零差点标成显著。复用已有模拟，均值不变，重新计算SE、t区间和显著性。25项论文分析测试通过；全部60个d检验与170个b检验及区间与SciPy/statsmodels交叉核对一致，121个顶部星号的颜色、x位置及所属行已核对。

c目前显示六奖励绝对概率，全部点估计与原表real_mean/model_mean逐项核对一致，分别新增source区间。原179个残差显示点中31个Holm校正后P<0.05，已移补充图。模型、模拟、共同支持、原检验及其他panel保持不变。

一阶模型明显优于TRAIN目标频率对照：TEST下一眼Top1，Xixi约45.1%–51.4%，Yaya约32.8%–40.2%（均不含固定首眼）。这说明位置转移规律具有实际预测能力，但不能单独作为树算法证据。

它能近似复现若干连续下钻、回溯及左右往返比例，但残差依条件和模式而异。例如Xixi c0.0625，同侧换分支后下钻比模型多9.9百分点、跨侧后下钻少16.0百分点；Yaya c0.0625，连续下钻多8.6百分点、同侧换分支后下钻多13.4百分点。配套CI见motifs.csv，不能把所有差异概括成同一机制。

八个masked条件的第8次访问时，真实平均覆盖节点数比模型多0.93–1.20个：模型更容易重复查看。根/中层奖励关联也存在模型不能复现的部分，且两猴和不同条件并非同一方向。它们提示稳定位置转移之外还有历史或刺激相关调节；不据此单独认定规划、记忆、价值或感觉机制。

当前图面采用`scripts/paper/style.py`的统一编码：颜色为五条件，圆形Xixi、方形Yaya；主图183×240mm。仅显示panel字母，图例置于坐标区；方法说明保留在图注，原星号检验及统计不变。
