# Path-IG 参数边界原因诊断实验计划

## 1. 目标与结论边界

本计划不以“让参数离开边界”为目标，而是判断边界结果主要来自：

1. 优化器进入局部最优；
2. 数值搜索范围过窄；
3. 参数弱识别或相互补偿；
4. 数据支持无效应或极限子模型；
5. 数据量不足；
6. 跨 session 异质；
7. 数据预处理或行为编码缺少相应事件；
8. 模型结构与真实行为不匹配。

这些原因可以同时存在。最终结果应记录主要原因、次要原因、证据强度和未排除的竞争解释，不强制把每个边界唯一归类。

本计划能够判断数值优化、预测等价和统计识别问题，但不能仅凭行为拟合证明猴子的真实心理机制。因此，“真实机制”统一表述为“当前数据支持或偏好该机制”。

## 2. 统一实验框架

### 2.1 模型与数据

- 数据集：Yaya_mask、eyeMovement_Yaya_20sessions、Xixi。
- 候选价值：node、mean、max。
- acquisition：\(M_0\)、\(M_U\)、\(M_{IG}\)。
- 共 \(3\times 9=27\) 个“数据集 × 模型规格”。
- 所有模型使用相同 trial filter、几何结构和外层数据划分。
- 汇总跨数据集证据前，先确认数据集之间是否存在 subject、session 或 trial 重叠；存在重叠时不得把它们视为独立重复实验。

### 2.2 Seed 与优化设计

默认指定一个 master seed，并通过独立的 SeedSequence 命名空间派生：

\[
6\text{ 个 outer split seeds}
\times
4\text{ 个 optimizer seeds}
\times
12\text{ 个 restarts}.
\]

- 同一 outer split 在全部模型间严格复用。
- split、optimizer、restart 和 simulation 使用互不共享状态的 RNG。
- 固定 split 后，合并全部 \(4\times12\) 个候选解再选择训练目标最优解。
- optimizer seed 只用于检查数值稳定性，不作为统计独立样本。
- 若六个 outer test 集相互重叠，先对同一 trial 的 out-of-sample 损失求平均，再进行统计推断；不得把六个 split 当作六个独立观测。
- 同时报告六个 split 的结果范围和方向一致率，作为训练集变化的敏感性分析，不将 split 本身用于计算普通标准误。
- 每个结果保存 master、split、optimizer、restart 和 simulation seed。

### 2.3 嵌套验证与信息隔离

每个 outer split 分为三层：

1. **inner train**：拟合参数和建立 profile likelihood；
2. **inner validation**：选择边界范围、子模型、特征尺度和其他实验分支；
3. **outer test**：所有选择锁定后只评价一次。

禁止使用 outer test：

- 选择 optimizer 候选；
- 决定是否继续扩边；
- 选择 raw 或 standardized 特征；
- 选择子模型或新增机制；
- 反复检查后再修改判定标准。

模型和参数选择只使用 inner train/validation。outer test 仅用于最终确认泛化结论。

### 2.4 统计单位与统一指标

主要预测指标为每 fixation cross-entropy：

\[
\mathrm{CE}=\frac{\mathrm{NLL}}{N_{\mathrm{fix}}}.
\]

每次拟合至少记录：

- train、inner-validation 和 outer-test NLL/CE；
- 每个 trial 的 out-of-sample NLL、fixation 数和 session；
- 参数、边界方向、边界命中率和变换后坐标；
- 收敛状态、起点、终点、目标复算误差和 projected-gradient/KKT 残差；
- 不同解之间的 logits、预测概率、平均 total-variation 距离和参数距离；
- 数据、代码、配置和方法文档哈希。

统计推断以 trial 为基本单位；若 trial 在 session 或 block 内相关，则使用 session/block cluster bootstrap。所有正式模型比较必须配对使用相同 outer-test trial。

### 2.5 预先固定的判定阈值

正式执行前在配置文件中锁定下列阈值：

- 归一化参数距边界不超过 \(\delta_b=10^{-4}\) 时记为命中边界；
- 在归一化参数坐标中，projected-gradient 的无穷范数不超过 \(10^{-4}\) 时记为通过一阶收敛检查；无导数目标则要求预设局部扰动均不能带来超过 \(\varepsilon_{\mathrm{opt}}\) 的改善；
- 优化目标可忽略差异

\[
\varepsilon_{\mathrm{opt}}
=
\max\left(
10\,\varepsilon_{\mathrm{recalc}},
10^{-6}
\right)
\quad\text{nats/fix},
\]

其中 \(\varepsilon_{\mathrm{recalc}}\) 是相同参数重复计算目标函数时的最大每-fixation误差；
- 预测非劣/等价主阈值为

\[
\varepsilon_{\mathrm{CE}}=0.005\quad\text{nats/fix},
\]

对应困惑度约允许 \(0.5\%\) 的相对变化，并同时报告 \(0.001\) 和 \(0.01\) 的敏感性分析；
- 预测分布近似等价要求平均 total-variation 距离的 95% bootstrap CI 上界不超过 \(0.01\)；
- bootstrap 置信区间使用 95% 水平，默认至少 2000 次重采样；
- 主要比较需提前列出，不以事后筛选结果替代；探索性检验按“同一个 \(H_k\) × 同一个参数 × 27 个规格”定义一个 family，并在 family 内采用 Benjamini–Hochberg FDR \(q=0.05\)；PPC 则对每个 dataset × model 的全部主要 discrepancy 单独形成一个 family。
- 模拟实验至少运行 50 个 replicate；继续增加 replicate，直到主要连续指标的相对 Monte Carlo standard error 不超过 \(5\%\)，且边界/子模型选择率的绝对 Monte Carlo standard error 不超过 \(0.03\)，关键结论最多使用 500 个 replicate；达到 500 后仍不满足标准时必须标记为“Monte Carlo 精度不足”。

所有阈值必须在查看 outer-test 结果前锁定。若数值误差审计表明上述阈值不适用，只能基于 inner 数据修改并记录版本。

### 2.6 边界参数的推断原则

边界点通常不满足普通渐近正则条件，因此：

- 不使用普通 Wald 标准误判断边界参数是否显著；
- 不直接使用默认 \(\chi^2\) 阈值做边界嵌套模型的 likelihood-ratio test；
- 优先使用 profile likelihood，并通过 parametric bootstrap 校准 profile/LR 阈值；
- “没有显著差异”不能解释为“两个模型等价”，等价结论必须通过预设非劣界检验。

## 3. 假设与验证

### H1：边界来自局部最优

**假设**

相同训练数据下，不同初值进入不同局部最优，部分较差局部解位于边界。

**验证方法**

1. 固定 outer split，在 inner train 上完成 \(4\times12\) 个候选拟合。
2. 初值同时包含 Sobol/LHS 空间填充点、默认点和边界附近锚点，覆盖整个归一化参数空间。
3. 按归一化参数距离和训练 CE 对候选解聚类，识别不同 basin。
4. 所有候选统一重新 polish，并检查目标复算、约束、projected-gradient/KKT 残差和局部扰动；每次保留原候选与 polish 候选中训练目标更好的一个，局部优化失败或变差不得覆盖原解。
5. 对训练 CE 差异超过 \(\varepsilon_{\mathrm{opt}}\) 的任务，至少执行两次独立 DE + L-BFGS-B；对分段光滑目标再使用一种无导数优化器交叉检查。
6. optimizer 候选只按训练目标选择，不使用 inner validation 或 outer test 选择数值最优解。

**严格判定**

- 只有当一个数值收敛的非边界解在训练 CE 上严格优于边界解，且被至少两个独立起点或算法重复得到，才支持“该边界由局部最优造成”。
- 参数不同但训练 CE 差异不超过 \(\varepsilon_{\mathrm{opt}}\)，且预测分布等价时，转入 H4/H5，不归因于局部最优。
- 所有扩充算法的池化最优解都位于同一边界，只能表述为“未发现优化器原因”，不能证明全局最优。

### H2：当前数值搜索范围过窄

**假设**

训练目标的有限内部最优位于当前搜索范围之外。

**验证方法**

1. 在物理参数坐标中做一维条件 profile；固定目标参数，其余参数多起点重新优化。
2. \(\sigma\) 使用 log-spaced 网格，\(\rho_F\) 在 0 和 1 附近加密。
3. 每个边界至少扩展三档，而不是只比较一个新上限；当前 \(30\rightarrow100\)、\(0.005\rightarrow0.0005\) 和 \(-50\rightarrow-100\) 仅作为首轮锚点。
4. 将旧解映射到相同物理参数后作为 warm start，避免内部 fraction 参数化改变比较对象。
5. 对共同触边或高度相关的参数补做二维 profile，尤其是 \(\sigma_{\mathrm{far}}\times\rho_F\)。
6. 对在零点触边的 \(\beta_U,\beta_{IG},\beta_{\mathrm{PV}}\) 和 distance 系数，先确认非负符号约束是否有理论依据；若没有，做允许负值的诊断拟合。
7. \(\rho_F=0\)、仅直接观测和 repeat 结构不可选等情况用精确子模型表示，不以巨大有限参数近似。

**严格判定**

- 旧边界外连续至少两个 profile 网格区间的 CE 降幅都超过 \(\varepsilon_{\mathrm{opt}}\)，且 bootstrap 单侧斜率 95% CI 上界小于 0；扩展后又出现被至少两个起点/算法复现、满足 H1 收敛标准的有限内部最低点，其 bootstrap profile 区间不再接触新边界：说明旧范围对训练目标过窄。
- 参数持续移动到每一个新边界：归为 runaway、分离或极限模型，不判定为“范围仍然不够”。
- profile 跨数量级近似平坦：转入弱识别 H4/H5。
- 是否把扩展范围用于最终模型，由 inner validation 选择，并在锁定后用 outer test 确认；训练目标在旧范围外改善不等于扩大范围具有更好泛化。

### H3：数据支持边界简化机制

**假设**

当前数据不需要连续内部参数，显式无效应或极限子模型已具有相同预测能力。

**显式子模型**

| 边界现象 | 精确定义 |
|---|---|
| \(\sigma_{\mathrm{far}}=\sigma_0\) | 无空间观测差异 |
| \(\sigma_{\mathrm{far}}\rightarrow\infty\) | 对 \(j\ne f\) 固定 \(\kappa_{f,j}=0\)，仅直接注视产生有效观测 |
| \(\rho_F=1\) | 无遗忘 |
| \(\rho_F=0\) | 对 \(j\ne f\)，先删除超出先验的历史自然参数，再加入本次周边观测；对 \(j=f\)，保留历史并加入本次直接观测 |
| \(\beta_U=0\) | 无 uncertainty 驱动 |
| \(\beta_{IG}=0\) | 无 IG 驱动 |
| \(\gamma_{\mathrm{repeat}}\rightarrow-\infty\) | 仅在 repeat 被任务或行为编码定义为结构不可选时，从候选集中精确排除 current node |

如果 repeat 是合法候选但从未被选择，属于 complete separation，应转入 H6，不能用“结构不可选”子模型代替。

**验证方法**

1. 父模型和子模型使用相同 outer split、相同优化预算和相同 inner 选择流程。
2. 在 outer-test trial 上计算加权的每-fixation差异

\[
d
=
\frac{
\sum_i\left(
\mathrm{NLL}_{\mathrm{simple},i}
-
\mathrm{NLL}_{\mathrm{full},i}
\right)
}{
\sum_i N_{\mathrm{fix},i}
},
\]

并按 trial 或 session/block 做配对 cluster bootstrap；每次重采样后都重新计算上述加权比值，不能直接对不同长度 trial 的 CE 做未加权平均。
3. 若需要参数层面的 LR 检验，使用 parametric-bootstrap LRT。
4. 多个参数同时触边时，比较预先指定的联合子模型，不只做逐参数删除。

**严格判定**

只有同时满足以下条件，才称“数据支持简化子模型”：

1. H1 未发现边界解被可重复的非边界解支配；
2. H2 未发现边界外稳定的有限内部最优；
3. \(d\) 的 95% bootstrap CI 上界小于 \(\varepsilon_{\mathrm{CE}}\)；
4. H9 表明在当前样本量下，如果内部真值相对边界子模型具有至少 \(\varepsilon_{\mathrm{CE}}\) 的生成分布预测优势，实验具有足够区分能力。

若 H9 显示功效不足，只能归为“不可识别”，不能据此接受真实简化机制。只在一个 dataset × model specification 中成立的结论不得自动推广到全部数据集。

### H4：观测噪声与遗忘相互补偿

**假设**

较弱的周边观测和较快的遗忘都能使未注视节点保持高 uncertainty，因此 \(\sigma_{\mathrm{far}}\) 与 \(\rho_F\) 形成似然山脊。

**验证方法**

使用规则坐标

\[
g=\log\frac{\sigma_{\mathrm{far}}}{\sigma_0}\geq0
\]

与 \(\rho_F\) 计算二维 profile：

\[
\mathcal L_{\mathrm{profile}}(g,\rho_F)
=
\min_{\theta_{-\{g,\rho_F\}}}
\mathcal L(\theta).
\]

- \(\sigma_0\) 和全部行为参数作为 nuisance parameters 重新优化。
- 每个网格点使用多起点，并从两个方向 warm-start，检查路径依赖和 hysteresis。
- 网格包含 \(g=0\)、接近仅直接观测的区域、\(\rho_F=0\) 和 \(\rho_F=1\)，并在低 NLL 区域自适应加密。
- profile 只使用 inner train；inner validation 用于诊断预测曲面，outer test 只用于锁定方案后的最终确认。
- 使用 parametric bootstrap 校准 95% profile 集合。
- 沿山脊保存 \(z(U)\)、\(z(IG)\)、完整 logits、预测概率和 nuisance-parameter 轨迹。

**严格判定**

“较大范围”预定义为 profile 集合在 \(g\) 轴上的投影宽度至少为 \(\log 3\)，且在 \(\rho_F\) 轴上的投影宽度至少为 \(0.25\)。沿等价轨迹的每个点都与训练 profile 最优点比较，不以任意两点的偶然相似代替。

只有 bootstrap profile 集合同时满足上述范围，并且等价轨迹上各点相对最优点的预测 CE 与 total-variation 距离的 95% CI 均满足统一等价阈值，才支持参数补偿或弱识别；同时报告 \(\log 2/\log 3/\log 5\) 和 \(0.1/0.25/0.5\) 的范围敏感性。

- profile 存在紧致内部最低点：不支持补偿解释。
- train 形成山脊但 validation/test 只偏好一端：优先解释为过拟合，而不是等价补偿。
- 发现山脊后，固定哪一个参数应依据外部测量、可解释性或显式子模型比较，不得任意选择。

### H5：stepwise z-score 削弱 belief 尺度识别

**假设**

不同 belief 参数改变 \(U\) 或 \(IG\) 的绝对尺度，但 stepwise z-score 删除了候选集合内的位置和尺度信息：

\[
z(a_t x_t+b_t\mathbf 1)=z(x_t),
\qquad a_t>0.
\]

因此策略 likelihood 可能无法识别 belief 的绝对尺度。

**验证方法**

1. 在 \((\sigma_0,g,\rho_F)\) 网格上，逐决策时刻比较实际候选集合的 \(U\)、\(IG\) 和 \(PV\) 向量，不把不同 trial 和时刻直接池化。
2. 对每一步计算 centered-direction cosine、z-score RMS 差异、top-rank 一致率，并单独记录零方差步骤。
3. 重新优化行为系数后，比较完整 logits、预测概率、total-variation 距离和 held-out CE。
4. 计算 belief 参数到 logits/概率的局部 Jacobian、有效 Fisher information 或 profile 宽度；行为参数作为 nuisance parameters 处理。
5. raw-feature 诊断改为具有固定外部尺度或自然单位的 fixed-scale 版本；尺度只由 inner train 决定，并冻结到 inner validation 和 outer test，且与 standardized 版本使用相同 split 和优化预算。
6. 在 H9 中分别执行 standardized 与 fixed-scale 参数恢复。

**严格判定**

只有同时满足以下条件，才支持“z-score 是弱识别的主要原因”：

1. belief 参数跨越具有实际意义的范围；
2. 至少 95% 的非零方差步骤满足候选特征相关性不低于 0.99，且 z-score RMS 差异不超过 0.1，并报告阈值敏感性；
3. 重新拟合行为系数后，预测差异满足统一等价阈值；
4. fixed-scale 版本的 95% profile 投影宽度不超过 standardized 版本的 \(50\%\)，或 normalized RMSE 至少下降 \(25\%\)，且配对 bootstrap CI 排除“无改善”；同时报告 \(25\%/50\%/75\%\) 宽度比和 \(10\%/25\%/50\%\) RMSE 改善阈值的敏感性。

若 standardized 和 fixed-scale 版本都平坦，只能归因于 belief 结构本身或 belief × behavior 参数补偿，不能归因于 z-score。

### H6：repeat 边界来自数据预处理或行为编码

**假设**

\(\gamma_{\mathrm{repeat}}\) 的负边界可能来自连续重复注视被合并、repeat 不在风险集，或 repeat 虽可选但从未发生。

**事件定义**

对 trial \(i\) 的 fixation 序列长度 \(L_i\)，原始相邻转移数为

\[
D_{\mathrm{raw}}=\sum_i\max(L_i-1,0).
\]

真正的 repeat 风险集机会数为

\[
E
=
\sum_i\sum_{t=2}^{L_i}
\mathbf 1\!\left(
f_{i,t-1}\in\mathcal C_{i,t}
\right),
\]

其中 \(\mathcal C_{i,t}\) 是时刻 \(t\) 的实际候选集合。repeat 事件数为

\[
R=\sum_i\sum_{t=2}^{L_i}
\mathbf 1\!\left(
f_{i,t-1}\in\mathcal C_{i,t},
f_{i,t}=f_{i,t-1}
\right).
\]

这里 \(D_{\mathrm{raw}}\) 不是 fixation 总数，只表示已经存在 current node 的原始相邻转移数；只有确认每个时刻 current node 都属于候选集合时，才有 \(E=D_{\mathrm{raw}}\)。当前模型实现对全部 14 个节点评分，因此在当前实现下 \(E=D_{\mathrm{raw}}\)，但任务编码和数据 provenance 仍需独立审计。

**当前可复现基线**

| 数据集 | \(R/D_{\mathrm{raw}}\) | 比例 |
|---|---:|---:|
| Yaya_mask | \(0/21925\) | \(0\%\) |
| eyeMovement_Yaya_20sessions | \(303/27783\) | \(1.0906\%\) |
| Xixi | \(356/24028\) | \(1.4816\%\) |

lookLoca_raw、CSV 标准化 lookLoca、Python preprocess 和现存 clean joblib 在三组数据上的 \(R/D_{\mathrm{raw}}\) 一致。因此，当前 CSV 导出和 Python clean 阶段没有合并或删除任何可计数的连续同节点转移；但这不能排除更上游眼动事件分段或凝视聚合已经合并连续记录。正式事件率必须在风险集审计后报告为 \(R/E\)。

**验证方法**

1. 通过 trial ID 和事件时间追踪原始眼动事件、MATLAB 导出、merged CSV 和 clean joblib。
2. 明确一个 action 的事件定义，并确认每个决策时刻 current node 是否属于实际候选风险集。
3. 按 dataset、session、current node 和 fixation step 报告 \(D_{\mathrm{raw}}\)、\(E\)、\(R\) 和 \(R/E\)。
4. 检查非法节点过滤是否把 \([a,\mathrm{invalid},a]\) 人工连接成 repeat。
5. 对 \(\gamma_{\mathrm{repeat}}\) 做一维 profile，并做 \((\gamma_{\mathrm{repeat}},\beta_{\mathrm{distance}})\) 二维 profile；repeat 候选距离恒为 0，两者可能强混淆。
6. 比较允许 repeat、结构排除 current node，以及弱正则化估计三个诊断规格；正则化只用于有限估计敏感性，不用于把结构零解释成有限心理效应。

**严格判定**

- 上游原始事件存在 repeat，但某个处理阶段显著减少：支持该处理阶段造成边界。
- repeat 从不在候选风险集中：删除 \(\gamma_{\mathrm{repeat}}\)，并将 current node 结构排除。
- repeat 在风险集中但 \(R=0\)：属于 complete separation，有限 MLE 不存在；只能说明数据支持极强抑制，不能把数值下界解释为效应大小。此时普通 nonparametric bootstrap 会退化为 \([0,0]\)，应报告单侧上限：独立机会可使用 exact-binomial/rule-of-three，存在 session/trial 聚类时使用 cluster-aware parametric bootstrap 或相应二项层级模型。
- repeat 非零但 profile 向 \(-\infty\) 开放：属于稀疏事件或近分离。
- 只有 profile 两端有限且有效信息充分时，才把 \(\gamma_{\mathrm{repeat}}\) 作为可识别连续参数报告。

### H7：现有数据量不足

**假设**

模型在给定任务设计下可以识别，但当前有效 fixation 数不足以稳定估计 belief 参数。

**验证方法**

1. 每个 outer split 固定 outer test，只从剩余训练池构造 \(25\%,50\%,75\%,100\%\) 的嵌套子样本。
2. 按 session、trial 长度和 fixation 数分层；每个比例至少重复抽样 30 次，并保持相同优化预算。
3. trial 是抽样单位，同时报告实际 \(N_{\mathrm{fix}}\)；学习曲线以 \(\log N_{\mathrm{fix}}\) 为主要横轴。
4. 报告变换尺度上的参数离散度、profile 区间宽度、边界率及其 CI、validation/test CE 和预测稳定性。
5. 与 H9 中相同样本规模的已知真值恢复结果联合解释。
6. 在全部样本量条件中冻结模型规格、参数范围、特征尺度和判定阈值；不得让每个样本量重新选择不同模型后再把差异解释为样本量效应。

**严格判定**

只有同时观察到：

1. \(\log\) profile 宽度对 \(\log N_{\mathrm{fix}}\) 的预设回归斜率 95% CI 上界小于 0，且从 \(25\%\) 到 \(100\%\) 的边界率至少下降 25 个百分点，并在至少 \(4/6\) 个 outer splits 中方向一致；
2. H9 按其预设标准判定当前 \(1\times\) 样本恢复失败，而 \(4\times\) 的 normalized RMSE 至少下降 \(25\%\)、配对 CI 排除 0，且恢复误差的 log-log 斜率为负；
3. 令 \(\Delta\mathrm{CE}=\mathrm{CE}_{100\%}-\mathrm{CE}_{25\%}\)，其配对 95% CI 上界不超过 \(\varepsilon_{\mathrm{CE}}\)；CE 是否已经稳定作为独立结果报告，不作为参数可识别的替代判据；

才支持“当前数据量不足”。真实数据中的边界率单独变化不能完成归因；全数据下仍不改善也不能直接判为结构不可识别。

### H8：跨 session 异质导致总体边界

**假设**

不同 session 具有不同观测或遗忘机制，合并模型用单一参数拟合时被推向边界。

**验证方法**

1. 报告每个 session 的 trial/fixation 数，以及 reward、trial 长度、节点覆盖、session 顺序等协变量分布。
2. 单 session 拟合只作探索，并报告 profile 区间，避免把小样本波动当成异质性。
3. 比较 pooled、session-specific 和部分池化模型。对待诊断参数先变换到无约束坐标，例如

\[
\phi_s
=
\bar\phi+u_s,
\qquad
u_s\sim\mathcal N(0,\omega^2),
\]

其中 \(\phi\) 分别使用 \(\log\sigma_0\)、\(g\)、\(\operatorname{logit}\rho_F\) 或无约束行为系数。精确的 \(\rho_F=0/1\) 由 H3 子模型处理，不放入 logit random-effect 模型。首轮每次只允许一个待诊断参数具有独立 session random effect，其余参数保持 pooled，不估计 random-effect 相关矩阵；通过 maximum marginal likelihood/Laplace approximation 拟合。
4. 在相同的 session 内 held-out trial 上比较模型，估计 between-session variance，并使用 session-cluster bootstrap 或 parametric-bootstrap LRT。
5. 构造匹配样本量的 pooled 伪 session 对照，区分异质性与单 session 样本量不足。
6. leave-one-session-out 仅用于识别影响力 session 和检验新 session 泛化。
7. 在匹配 reward、trial length 和 session order 后复查参数差异，排除 covariate shift。

**严格判定**

若可用 session 少于 8 个，或具有有限单-session profile 的 session 少于 5 个，则不做正式异质性归因，只报告探索性结果。

“可忽略 session 方差”通过预测尺度定义：将目标参数从 \(\bar\phi\) 改为 \(\bar\phi\pm\omega\) 所引起的平均 total-variation 距离，其 95% CI 上界不超过 \(0.01\)。

只有同时满足以下条件，才把边界主要归因于 session 异质：

1. \(\omega\) 的 bootstrap profile 区间排除 0，且预测尺度差异不满足上述可忽略标准；
2. 令 \(\Delta\mathrm{CE}=\mathrm{CE}_{\mathrm{partial}}-\mathrm{CE}_{\mathrm{pooled}}\)，其配对 95% CI 上界小于 0，且点估计不大于 \(-\varepsilon_{\mathrm{CE}}\)；
3. 加入异质性后，总体均值参数的 95% profile 区间位于边界容差之外，或 outer-split 边界命中率至少下降 50 个百分点。

若只有删除某个 session 后结果改变，标记为“影响力 session”；若单 session profile 很宽，则证据不足。

### H9：模型参数不可恢复

**假设**

即使数据由当前模型生成，部分参数仍可能无法从注视选择中恢复。

**验证方法**

将恢复实验分为两类：

1. **精确自恢复**：生成过程与拟合 likelihood 使用相同的 expected update，这是检验实现正确性和可识别性的主实验。
2. **失配敏感性**：使用 sampled observation 生成，再用当前 expected likelihood 拟合；该结果只反映生成—拟合失配，不用于直接判定结构不可识别。

真值设计至少包括：

- 覆盖实际范围的多个内部设计点；
- 当前最佳拟合附近的参数；
- H4 山脊两端和中部；
- 无空间差异、仅直接观测、无遗忘、完全遗忘；
- \(\beta_U=0\) 和 \(\beta_{IG}=0\)；
- 实际大小而非只在边界附近的 \(U/IG\) 效应。

每个条件先执行两层实验：

1. 固定生成模型并拟合同一个模型，只检查纯参数恢复；
2. 再运行完整模型选择流程，检查父模型与边界子模型的选择错误。

每个条件：

- 使用独立 simulation 和 optimizer seeds；
- 至少生成 50 个数据集，并按 2.5 的 Monte Carlo 标准误停止规则自适应增加；
- 采用真实 reward、session、trial 长度等外生设计，并明确拟合条件于真实 fixation count，不检验 stopping；
- 使用两种扩增方式：经验设计重复在相同外生 trial 上生成独立轨迹，用于检验固定设计下的信息累积；设计扩展则从经验 reward/session/trial-length 分布分层生成或重采样新的外生 trial，用于检验设计覆盖。两者都使用 \(1\times,2\times,4\times\) trial 数；仍疑似结构不可识别时增加 \(16\times/64\times\) 或使用解析敏感度检查；
- 使用与真实数据完全相同的拟合、边界和模型选择流程；
- 同时拟合父模型与相邻边界子模型，形成模型选择混淆矩阵。

内部真值报告 bias、median absolute error、normalized RMSE、真值—估计斜率、95% profile/bootstrap CI coverage、错误边界率、真值 NLL 与拟合 NLL 差异，以及预测 KL/log score。边界真值主要报告正确子模型选择率、错误内部化率、错误边界方向和预测恢复，不把普通 bias/RMSE 作为主要指标。

对内部参数 \(k\)，在预注册的变换坐标上定义实际范围宽度 \(s_k\)，并使用

\[
\mathrm{nRMSE}_k
=
\frac{\mathrm{RMSE}_k}{s_k}.
\]

内部真值的“恢复成功”预定义为：\(\mathrm{nRMSE}\leq0.10\)、95% interval coverage 位于 \([0.90,0.98]\)、错误边界率不超过 \(0.05\)，且预测 total-variation 距离满足统一等价阈值；同时报告 nRMSE 阈值 \(0.05/0.10/0.20\) 的敏感性。

**严格判定**

- 当前 \(1\times\) 样本满足 \(\mathrm{nRMSE}>0.25\) 或错误边界率 \(>0.20\)，而 \(4\times\) nRMSE 至少下降 \(25\%\)、log-error 对 log-\(N\) 的斜率 95% CI 上界小于 0，且 coverage 向 \([0.90,0.98]\) 收敛：支持当前样本下 practical non-identifiability。
- 即使在 \(16\times/64\times\) 和设计扩展下仍未达到恢复成功标准，同时最小/最大奇异值比不超过 \(10^{-6}\)、profile 不随 \(N\) 收缩，或存在 \(\theta\ne\theta'\) 但预测等价的解：支持 structural non-identifiability；同时报告奇异值阈值 \(10^{-4}/10^{-6}/10^{-8}\) 的敏感性。
- \(4\times\) 数据仍失败但没有解析或大样本证据：只能称为强弱识别证据。
- 模拟能够恢复、真实数据稳定触边：转入 H3 或 H10，不能直接称为真实边界。

### H10：边界用于补偿模型失配

**假设**

极端噪声、遗忘或行为参数可能被用来补偿模型尚未描述的行为规律。

**验证方法**

执行 conditional parametric predictive check，而不是 posterior predictive check，并严格拆分发现与确认：

1. 在 inner validation 上执行探索性 PPC，用于发现 discrepancy 和提出候选遗漏机制。
2. 只使用 inner train/validation 选择候选机制、主要 discrepancy、方向和判定阈值，随后锁定全部定义。
3. 在未参与发现的 outer test 上执行一次确认性 PPC；固定 trial 的 reward、session 和真实 fixation count。
4. 每个锁定模型生成至少 500 个 replicate；通过参数 bootstrap 纳入估计不确定性。
5. 预先指定主要 discrepancy：
   - fixation step 条件下的注视距离；
   - repeat/revisit lag 和 unique-node coverage；
   - 左右与层级 transition matrix；
   - choice 对 \(PV\)、\(U\)、\(IG\) 分位数的校准；
   - categorical choice probability calibration 和 log score。
6. 其他统计量标记为探索性，并控制多重比较。
7. uncertainty 随步数的轨迹是模型潜变量，只作为机制敏感性图，不作为独立行为拟合优度证据。
8. 当前模型条件于 fixation count，因此本实验不检验 fixation-count 分布；若要检验 stopping，必须加入独立 stopping 模型。
9. 如果 outer test 已被用于发现 discrepancy 或选择机制，则该数据不能再用于确认；必须预留新的 confirmation set 或使用全新的 outer split。

**严格判定**

确认性结论使用预先定义的全局 discrepancy 或 95% simultaneous predictive band；不能把多个逐项 95% 区间当作一个总体 95% 检验。稳定模型失配要求 pooled outer out-of-sample 统计量越过 simultaneous band，并且至少 \(4/6\) 个 outer splits 的标准化差异方向一致。

仅有 PPC 失败不能证明边界在补偿失配。只有加入预先定义的候选机制后同时满足：

1. 新旧模型的 outer-test 配对 \(\Delta\mathrm{CE}=\mathrm{CE}_{\mathrm{new}}-\mathrm{CE}_{\mathrm{old}}\) 的 95% CI 上界小于 0，且点估计不大于 \(-\varepsilon_{\mathrm{CE}}\)；
2. 对应全局 discrepancy 回到 95% simultaneous predictive band 内，并在至少 \(4/6\) 个 outer splits 中向正确方向改善；
3. 原边界参数在至少 \(4/6\) 个 outer splits 中不再命中边界，且总体 bootstrap profile 区间位于边界容差之外；

才支持“边界主要在补偿该遗漏机制”。否则结论为“边界与模型失配并存，补偿解释尚未证实”。

## 4. 执行顺序与停止条件

### 阶段 A：数据与优化审计

1. 固定数据、代码、配置和文档哈希。
2. 执行 H6，确认事件定义、候选风险集和数据 provenance。
3. 执行 H1 的交叉 seed、空间填充初值和多算法检查。

若发现边界解被稳定的非边界解严格支配，先修正优化流程并重新建立全部基线，再进入后续阶段。

### 阶段 B：边界与等价集

1. 执行 H2 的一维多档扩边 profile。
2. 对共同触边参数执行 H4 的二维 profile。
3. 执行 H5 的逐时刻特征不变性和 fixed-scale 对照。

该阶段只识别外部有限最优、runaway、平台和等价山脊，不提前接受心理机制解释。

### 阶段 C：恢复、数据量与异质

1. 先执行 H9 的精确自恢复，建立当前设计下的识别能力标尺。
2. 使用 H9 标尺解释 H7 的嵌套学习曲线。
3. 执行 H8 的 session 审计和部分池化比较。

没有 H9 的已知真值证据时，H7 不能把真实数据的边界率解释为数据量不足。

### 阶段 D：显式子模型

执行 H3 的父模型、单边界子模型和预设联合子模型比较。筛查可提前进行，但只有 H1、H2 和 H9 的必要条件满足后，才能正式接受简化子模型。

### 阶段 E：模型失配

对前述实验仍不能解释的边界执行 H10。只在 inner-validation PPC 中发现缺口并提出候选遗漏机制；机制与判据锁定后，再在 outer test 上通过预测改善、PPC 修复和参数回到内部三项证据确认补偿解释。

## 5. 最终判定规则

| 证据组合 | 结论 | 后续处理 |
|---|---|---|
| 非边界解可重复且训练目标严格支配边界解 | 局部最优 | 修正优化并重跑全部基线 |
| profile 在旧边界外出现稳定有限内部最低点 | 数值范围过窄 | 内层选择新范围，外层确认 |
| 参数不同但目标与预测均等价，profile 宽而平 | 弱识别 | 固定、删除或重新参数化 |
| 两参数形成 bootstrap 支持的等价山脊 | 参数补偿 | 固定一个参数或比较联合子模型 |
| 边界子模型外层非劣，且恢复实验有区分能力 | 数据支持简化机制 | 删除对应自由参数 |
| repeat 不在风险集或出现 complete separation | 结构零或分离 | 修改候选集或停止解释有限系数 |
| profile 随 \(N\) 收缩且恢复随 \(N\) 改善 | 数据量不足 | 报告精度限制或增加数据 |
| 部分池化改善预测并缓解边界 | session 异质 | 使用层级/部分池化模型 |
| 大样本自恢复仍失败且敏感度秩亏 | 结构不可识别 | 修改任务设计或简化模型 |
| 替代机制同时改善预测、修复 PPC、缓解边界 | 模型失配补偿 | 保留经验证的新机制 |
| 证据同时支持多个解释 | 混合原因 | 标记主要/次要原因及证据强度 |
| 必要对照未通过或结果互相矛盾 | 结论不确定 | 不强制分类，保留待验证项 |

## 6. 输出规范

所有新结果写入独立目录，不覆盖现有拟合：

~~~text
outputs/path_ig_boundary_diagnostics/
  config/
  data_provenance/
  crossed_seed/
  profiles/
  feature_invariance/
  recovery/
  sample_size/
  session_heterogeneity/
  submodel_comparison/
  parametric_predictive/
  final_classification.csv
~~~

至少保存：

- 锁定的阈值、split 和全部 seed；
- 每个 restart 的起点、终点、目标值和收敛诊断；
- inner/outer trial ID 与 out-of-sample prediction；
- profile 网格、每个网格点的 nuisance parameters 和 bootstrap 阈值；
- bootstrap 重采样索引；
- simulation truth、生成配置和恢复结果；
- 所有表格与图的源数据。

final_classification.csv 至少包含：

- dataset、model、parameter 和 boundary direction；
- boundary rate、optimizer/split/session 稳定性；
- profile 类型和预测等价指标；
- recovery、sample-size、heterogeneity 和 PPC 结果；
- primary cause、secondary causes、evidence strength；
- unresolved alternatives、recommended action；
- 证据文件路径和版本哈希。

## 7. 资源设置

- 任务级并行使用 96–112 个 worker，保留系统余量。
- 每个 worker 的 BLAS、OpenMP 和 Numba 线程固定为 1。
- 每个并行任务只写入独立临时文件，主进程汇总，避免竞争覆盖。
- 先执行阶段 A；只有未解决的参数进入昂贵 profile、恢复和 PPC。
- 任何模型定义或阈值变化都使用新输出子目录，并记录配置与版本哈希。
- 失败任务保存异常、seed、参数和输入索引，允许精确重跑。

## 8. 报告原则

每个最终结论分为：

- **支持**：必要判据全部满足，主要竞争解释已通过对照排除；
- **不支持**：关键预测与假设相反；
- **证据不足**：统计功效不足、对照缺失或多个解释无法区分。

报告中必须区分：

- 已验证的数值或统计事实；
- 对模型机制的解释；
- 尚未验证的心理学解释；
- 当前设计无法回答的问题。

“数据支持简化机制”不能写成“证明猴子使用该机制”；“未发现局部最优”不能写成“证明全局最优”；“PPC 失败”不能直接写成“边界在补偿模型失配”。
