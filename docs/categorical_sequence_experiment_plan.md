# Categorical 眼动与最终选择：四阶段实验计划

计划日期：2026-09-12；数据选择与训练/验证/测试方案更新于2026-09-13。

当前状态：四阶段已完成，本文保留原预设方案作为历史记录。清理后只维护基线、MLP、GRU及GRU时长对照；其余机制的代码、专用脚本和大批结果已撤下，不按下文旧命令重新运行。当前入口见 `scripts/descriptive/sequence/README.md`；执行结果见 `categorical_sequence_experiment_results.md`。

## 实验的首要原则

**目标是找到能够解释并预测猴子行为的模型，在这个前提下尽可能提高预测质量。不能为了让分数变好而作弊，也不能把对当前数据的记忆或对评价规则的利用当成行为机制。**

预测准确率是重要目标，但不能通过牺牲信息边界、数据真实性或比较公平性来提高。模型可以预测错误；结果可以不支持原假设。诚实的负结果优于通过不合理处理得到的高分。

| 原则 | 本实验中的具体约束 |
|---|---|
| 只使用预测时可用的信息 | 预测当前眼动时不输入真实最终选择、未来fixation、当前尚未结束的duration或完整trial的最终长度；状态必须先预测后更新 |
| 区分训练监督与预测输入 | 最终选择可监督参数学习，但不能作为前序决策特征；仿真视觉观测时使用真实刺激value是显式的生成模型假设，不等于允许policy直接获知其真实值 |
| 不挑选有利结果 | 保留所有有效fit与失败状态；主seed按预先固定的验证集规则选取；不按测试集挑seed、模型或有利trial |
| 不事后修改评价规则 | 不为提高accuracy删除错误trial、合并难预测节点、扩大命中集合、改变并列处理、替换target或调整眼动提取阈值；合理的数据修正需说明原因并对所有对照一致重做 |
| 机制结论必须有对照 | 增加参数后的高分不自动证明机制正确；必须检查嵌套/消融对照、参数稳定性、数据可用性与优化质量 |

发现数据或数学错误时允许修复，但必须记录修复前后差异、受影响范围与重算结果，不能只保留有利的一版。

本计划预先固定主指标、参数范围、起点预算和对照。需要更改时，先把原因与新规则写入结果记录，再执行新实验；原结果继续保留，不在看到新结果之后反向改写原假设。

四阶段允许模型效果逐步改善，也允许没有改善。不能因负结果省略阶段报告、无限补seed，或不断加入针对某个错误案例的独立参数。

**四项实验全部使用同一份预先锁定的训练集、验证集和测试集。** 参数仅在训练集拟合；超参数、checkpoint及主seed只依据训练/验证结果确定。四阶段模型都锁定后，统一评估测试集，对比同一个拟合结果在训练集与测试集的预测表现。不能用训练分数替代测试结果。

候选数据曾用于旧的全数据实验，因此这不是从未接触过的外部盲测。本轮所有模型必须重新只在训练session拟合，不使用旧全量参数、旧拟合belief或测试集最优seed初始化。测试结果表示本轮锁定流程下的后续session留出表现；历史上的模型开发仍可能受这批数据影响，这一限制必须保留在最终结论中。

最终模型需要同时具备：合理的信息处理假设、可解释的核心机制、可复现的数值实现和可信的预测表现。不能保证每个机制参数都可识别；识别失败也必须如实报告。GRU始终只是预测参照。

## 1. 目标与执行顺序

目标是分别检验：最终选择监督、路径关注隐状态、注视时长，以及小型循环网络，能否改善当前任务的眼动和最终路径预测。

| 顺序 | 实验 | 核心问题 | 主要对照 | 阶段完成条件 |
|---|---|---|---|---|
| 1 | 联合选择 loss | 最终选择能否帮助识别 belief 与决策参数？ | 训练集重拟合的眼动模型加一个选择读出 | 训练拟合、验证比较、画图记录、中文提交；测试锁定 |
| 2 | 路径关注隐状态 | 持续关注某条路径是否解释剩余眼动结构？ | 无隐状态、无状态持续性 | 训练拟合、验证/状态分析、中文提交；测试锁定 |
| 3 | 注视时长 | 相同注视次数但不同停留时间是否导致不同证据？ | 无时长、打乱时长 | 数据核对、训练/验证诊断、中文提交；测试锁定 |
| 4 | GRU预测参照 | 历史与非线性关系还包含多少可预测信息？ | 相同输入的前馈网络和解释模型 | 训练/验证、锁定全部候选、统一测试对比、中文提交 |

阶段顺序固定。某个机制没有改善也属于有效结果：完成记录与提交后继续下一个实验。

只有数据对齐、数值正确性或实现问题没有解决时，暂停相应正式实验。不能因为结果不好而省略报告，也不能为了得到改善不断调整数据或指标。

GRU仅作为预测参照，不作为最终认知解释模型，不赋予单个神经元未经验证的心理含义。

## 2. 统一基准

### 2.1 数据与范围

先在两个目录中核对全部8个去重条件，只按数据量与session数量选择本轮数据，不依据哪个条件已经有更高模型accuracy：

| 数据集 | 合法选择trial | fixation预测数 | session数 |
|---|---:|---:|---:|
| **Xixi_mask_bhv-c0.0625_dedup** | **4,981** | **32,884** | **19** |
| Xixi_mask_bhv-c0.125_dedup | 4,794 | 31,373 | 19 |
| Xixi_mask_bhv-c0.25_dedup | 4,787 | 31,469 | 19 |
| Xixi_mask_bhv-c1_dedup | 4,682 | 27,852 | 19 |
| Yaya_mask_bhv-c0.0625_dedup | 2,939 | 31,771 | 17 |
| Yaya_mask_bhv-c0.125_dedup | 2,870 | 30,065 | 17 |
| Yaya_mask_bhv-c0.25_dedup | 2,952 | 30,095 | 17 |
| Yaya_mask_bhv-c1_dedup | 3,293 | 27,906 | 17 |

选择trial和fixation都最多、且有19个session的Xixi低contrast条件。四个实验都只使用：

```text
data/processed_eye/Xixi_mask_bhv/Xixi_mask_bhv-c0.0625_dedup.joblib
```

2026-09-13实际核对：

| 项目 | 数量 |
|---|---:|
| 文件中的全部 trial | 7,323 |
| `choice_valid=True` 的 trial | 4,981 |
| 有效 fixation / 眼动预测数 | 32,884 |
| 合法选择但 fixation 为空的 trial | 6 |
| 合法选择 trial 所涉及的 session | 19 |

保留现有 `choice_valid` 筛选与 `trial_uid`，不另行筛选最优选择、不改变眼动分段或去重规则。6条空序列trial不贡献眼动loss，但用中心观察后的belief贡献选择loss。

源文件SHA-256：

```text
b1eaafa54e593ccab73fc91d0cdaddbb98f97f8f89b9a745584bed144053dd57
```

本次读取用于确定数据规模、session分组与文件指纹，不运行新的模型测试评分。其他猴子、contrast和mask条件不在本轮自动扩展范围内。

### 2.2 固定的训练、验证与测试划分

按session日期从早到晚划分，避免同一天的trial分散在训练和测试中。比例按session数近似为68%/16%/16%，不为凑齐精确trial比例拆散session。

| 部分 | session数 | 合法trial | fixation预测数 | 空fixation trial | 用途 |
|---|---:|---:|---:|---:|---|
| 训练集 | 13 | 3,357 | 22,438 | 5 | 参数优化、训练特征缓存 |
| 验证集 | 3 | 791 | 5,042 | 0 | 选择lambda、主seed、checkpoint与后续anchor |
| 测试集 | 3 | 833 | 5,404 | 1 | 全部候选锁定后的统一最终评价 |
| 合计 | 19 | 4,981 | 32,884 | 6 | 三部分不重叠且完整覆盖 |

固定session列表：

```yaml
dataset: Xixi_mask_bhv-c0.0625_dedup
train_sessions:
  - '260717'
  - '260719'
  - '260721'
  - '260722'
  - '260723'
  - '260724'
  - '260725'
  - '260726'
  - '260727'
  - '260729'
  - '260730'
  - '260731'
  - '260801'
validation_sessions:
  - '260802'
  - '260803'
  - '260804'
test_sessions:
  - '260805'
  - '260806'
  - '260807'
```

该列表与源文件指纹写入 `scripts/descriptive/sequence/configs/split.yaml`；在首次拟合前核对并锁定。各阶段配置引用同一文件。只在加载时选行，不复制三份processed数据，不重新随机分割。

每个trial的全部fixation、终点选择和时间字段始终属于同一部分。各trial独立从先验和中心观察开始；不把训练/验证末尾belief或GRU隐状态传到测试trial。

超参数与数据驱动的校准值只根据训练/验证确定；特征缩放、参数初始化及任何经验先验仅使用训练数据或预先固定的任务定义。测试数据可以按锁定提取规则生成时间字段和完成结构核对，但在最终阶段前不生成测试模型预测、错误案例或性能图。

该划分检验同一猴子、同一contrast下对后续session的预测，不能据此声称泛化到其他猴子或contrast。时间上存在行为漂移的可能，最终报告需区分过拟合与session差异，不能因测试较差重新洗牌。

### 2.3 模型基准

配置来源：`scripts/descriptive/categorical_entropy_static_raw.yaml`。

模型设置来源于 `exploration/categorical_static_raw_eye/`，不是已加入 `path_choice_gain` 的模型。旧结果仅作为历史背景，不作为新训练/测试比较的baseline参数。

固定设置：

```text
categorical direct
raw features
static switch
no forgetting
no MI
no path_choice_gain
共享第一眼与后续 bias
enabled_biases = distance, side, switch, class, tree,
                 descendant, ancestor, same_level, target_vertical
gamma_lambda = 0.01
accuracy_lambda = 2
accuracy_tau = 0.02
optimizer = lbfgsb
lbfgsb_maxiter = 1000
```

六类别先验、混淆矩阵、现有17个自由参数及其 bounds 全部从该 YAML 读取。新实验分别保存完整有效配置，不修改已有 YAML 或结果的含义。

新baseline必须仅在3,357条训练trial上重新运行200个L-BFGS-B起点。眼动基础参数不能从任何全数据旧fit、旧belief缓存或全数据最优seed读取。该批baseline可先50点验证运行，最终补齐200点。

训练完成后，对每个有效baseline fit固定其17参数，仅用训练trial拟合两个选择读出系数，再按第8节的验证集规则选出统一baseline主seed。保存每个fit的训练与验证结果；测试保持锁定。历史约50%的准确率来自不同数据/全数据拟合，不作为本轮目标或验收标准。

### 2.4 统一损失尺度与验证分数

训练时 \(N_f=22{,}438\) 为训练fixation数，\(N_c=3{,}357\) 为训练合法最终选择数，不能使用全数据计数。当前眼动目标记为：

\[
J_f=\operatorname{NLL}_f+2R_{\mathrm{acc}}+0.01N_f\gamma.
\]

四阶段需要选择监督时，使用：

\[
J=J_f+\lambda_c\frac{N_f}{N_c}\operatorname{NLL}_c.
\]

等价的每预测尺度为：

\[
\overline J
=\frac{\operatorname{NLL}_f+2R_{\mathrm{acc}}}{N_f}
+0.01\gamma
+\lambda_c\frac{\operatorname{NLL}_c}{N_c}.
\]

保留原始总和尺度供现有优化器使用；这样关闭选择项时，目标函数、梯度和停止尺度都与当前实现一致。`choice_lambda` 属于训练配置，不是自由模型参数。

不同 \(\lambda_c\) 的训练objective不能直接互相排名。验证、测试与最终训练表现分别用各自的样本数归一化。用于主seed、checkpoint及跨权重选择的固定验证分数为：

\[
S_{\mathrm{val}}
=\frac{\operatorname{NLL}_{f,\mathrm{val}}}{N_{f,\mathrm{val}}}
+\frac{\operatorname{NLL}_{c,\mathrm{val}}}{N_{c,\mathrm{val}}}.
\]

它是等权的两项平均预测NLL，不加入gamma正则或accuracy surrogate，也不是BIC。训练objective仍按各自YAML优化；评价时分别报告纯NLL、Top-1和Top-2。测试集不参与任何权重或seed选择。

## 3. 模块设计与实现边界

### 3.1 内聚模块

| 文件 | 职责与改动 |
|---|---|
| `src/uncertainty/categorical/generative.py` | 唯一的 observation、belief update、teacher forcing、评分和回放时序；增加必要的选择、时长输出 |
| `src/uncertainty/categorical/decision.py`，新增 | 路径特征、选择读出、路径关注状态递推及对应导数；只处理数组与参数，不读文件 |
| `src/uncertainty/categorical/fitting.py` | 配置解析、参数组织、特征缓存、梯度与现有优化器；调用生成模型与 decision 数学 |
| `src/uncertainty/benchmarks/recurrent.py`，新增 | 前馈/GRU预测参照、训练及回放；PyTorch只在此参照路径导入 |
| 现有眼动提取与数据脚本 | 阶段3补充时间数组，复用现有分段结果，不在模型中处理MAT或文件路径 |

不为每个实验复制一份 `generative.py` 或 `fitting.py`，不创建基类、插件注册系统、通用pipeline或新的优化器体系。

新增 `decision.py` 的主要函数按功能组织：

```python
path_features(...)             # belief -> 每条路径的mean和mean entropy
choice_log_probabilities(...)  # 路径特征 -> 8维选择log probability
filter_path_attention(...)     # 8状态预测、观察后更新和导数
```

参数与结果dataclass继续放在现有模型模块；`decision.py`只接收数组和标量，不反向导入generative，避免循环依赖。几何、8条路径顺序只使用 `TaskGeometry`。

实现新增机制时采用能表达假设的最小参数化。不是为了代码行数少而省略必要计算，也不是为了贴合错误案例而增加没有明确功能含义的分支。

### 3.2 CLI与画图

按执行前最新要求，本轮脚本集中放在一个目录，按实验类别分类：

```text
scripts/descriptive/sequence/
  common.py                 固定划分与数据读取
  evaluation.py             统一指标、主seed选择与画图
  configs/                  固定划分及实验YAML
  joint/fit.py              解释模型的统一多起点队列
  joint/plot.py             联合选择损失比较
  attention/                隐状态实验的专用分析
  duration/                 时长提取与专用分析
  recurrent/                MLP/GRU训练与分析
```

解释模型均调用现有核心拟合函数，复用同一个任务队列；不复制四套模型数学。旧实验入口保持可用。

新拟合入口支持 `--split-config`：脚本按session列表构建训练与验证数据；优化器只接收训练batch，训练完成后固定参数进行验证回放。session选择留在脚本层，不让核心模型读取文件或session名称。

正式实验绘图显式选择 `train` 或 `validation`。测试评估是四阶段末尾的独立命令步骤，必须读取已冻结的候选配置与seed列表，不能把测试路径作为拟合输入。三个subset分别计算样本数和loss分母。

新增两个具有明确职责的入口：

```text
scripts/descriptive/sequence/joint/plot.py
scripts/descriptive/sequence/recurrent/fit.py
```

前者统一生成四阶段特有的对照图，后者负责神经网络训练与GPU调度。通用参数/眼动/belief诊断仍复用现有画图函数。

### 3.3 缓存与数值要求

复用节点mean、entropy、静态bias特征与trial offsets；增加路径特征和终点特征缓存。优化循环不保存完整belief轨迹，画图时才回放最优结果。

仅修改policy、选择读出或隐状态参数时，不重新计算belief。观测参数或时长参数改变时，重新生成相关特征。缓存依赖必须覆盖新增参数，并包含数据subset/指纹，禁止训练缓存与验证/测试缓存混用。

模型继续使用float64与单线程Numba。阶段1选择读出使用解析梯度；阶段2必须包含隐状态递推对参数的导数，不能把过滤后的状态视为常量。观测参数沿用现有混合梯度。

关闭全部新机制时，概率/轨迹最大绝对误差小于 \(10^{-12}\)，完整NLL误差小于 \(10^{-8}\)。小数据解析梯度对照有限差分，非边界非并列点目标为最大缩放误差小于 \(10^{-5}\)；并列处单独验证当前次梯度约定。

## 4. 实验一：加入最终选择loss

### 4.1 假设

当前belief主要由眼动loss确定。最终选择监督可能帮助区分“能解释注视”与“也能解释最终决策”的参数。

检验两件不同的事：固定belief是否已包含可泛化的选择信息；让训练选择loss反向影响belief参数后，验证眼动与选择是否同时改善。阶段内不读取测试表现。

### 4.2 选择规则

对每条路径 \(p\)，由终点belief得到：

\[
V_p=\sum_{j\in p}\mu_j,
\qquad
U_p=\frac{1}{3}\sum_{j\in p}u_j.
\]

\(V_p\in[3,18]\)，\(U_p\in[0,1]\)。\(U_p\) 是平均节点熵，不是路径价值熵，也不是路径选择分布的熵。

\[
P(c=p\mid B_{\mathrm{end}})
=\operatorname{softmax}_p(\theta_vV_p+\theta_uU_p).
\]

新增 `choice_beta_value`、`choice_beta_uncertainty`，初始bounds均为 `[-100,100]`，允许发现相反偏好。与眼动的两个系数分开；不增加路径专属截距。

新参数全部为policy参数。启用联合拟合时有19个自由参数。关闭选择模块时仍为17个，不留下无效优化参数。

当前终点读出预测的是探索结束后报告的最终路径；选择阶段还有实际的层级执行过程，本实验不声称已经建模该阶段所有新增视觉证据。

### 4.3 对照与拟合设置

| ID | 设置 | 拟合安排 |
|---|---|---|
| `readout` | 固定每个训练集baseline fit的17参数，只用训练数据拟合两个选择系数 | 每个baseline fit做一次有界softmax NLL优化，再固定参数回放验证集；不使用旧全数据参数 |
| `joint-c01` | 联合拟合，\(\lambda_c=0.1\) | 50个起点初筛，候选补齐200 |
| `joint-c03` | 联合拟合，\(\lambda_c=0.3\) | 同上 |
| `joint-c1` | 联合拟合，\(\lambda_c=1\) | 同上 |

先给训练集baseline参数附上训练得到的最优读出，作为一个额外定向初始化，检查联合模型能否至少达到该起点的训练objective。该初始化单独标记，不冒充独立LHS起点。

各权重只在训练集拟合。主seed及权重按固定验证集规则选择，分别展示同一主seed的训练/验证表现；保留最低训练objective seed作为优化诊断，不用它替换验证选出的主结果。

### 4.4 数据流与验证

`chosen_paths` 在选择模块开启时保留，与trial ID一次性映射到0..7的目标索引。真实路径只出现在终点loss中，不进入任何前序眼动特征。

首眼前仍做中心观察，每次真实fixation全节点更新。空序列的终点就是中心观察之后。训练、验证、测试三者采用同一时序，但只有训练回放参与参数优化。

验证：选择概率和为1；只改变选择系数不改变同参数下眼动概率；只改变最终选择标签不改变同参数下眼动概率与belief；开启联合优化后观测参数可以因新增目标改变，这属于预期行为。

### 4.5 图与结果解释

保留通用诊断图，新增：

```text
choice_diagnostics.png          最终选择Top-1/Top-2、路径混淆矩阵、真实路径概率
joint_tradeoff.png              3个lambda的训练/验证眼动与选择NLL、accuracy
belief_parameter_shift.png     q_near、a_far、gamma及观测函数的改变
```

若只有事后读出的验证表现改善，说明选择规则有价值，不等于联合监督改善了眼动。若联合拟合仅降低训练loss而验证表现变差，记录为过拟合或目标取舍；后续anchor只按验证规则确定。阶段1提交训练/验证图与结论，测试栏标为“候选未全部锁定，暂未评估”。

## 5. 实验二：持续性的路径关注隐状态

### 5.1 假设与状态含义

猴子可能在若干次注视中持续考察某条路径。新增隐状态表示关注对象，不表示该路径一定最优，也不直接等于最终选择。

\[
z_t\in\{1,\ldots,8\}.
\]

状态与固定合法路径一一对应；不手工根据最终选择标记早期状态。

### 5.2 转移与发射规则

令 \(B_t\) 为预测第 \(t\) 眼之前的belief，用实验一的选择系数计算当前路径偏好：

\[
s_t(p)=\operatorname{softmax}_p(\theta_vV_{p,t}+\theta_uU_{p,t}).
\]

首眼预测前 \(w_1=s_1\)。之后：

\[
w_t(p)=\rho\alpha_{t-1}(p)+(1-\rho)s_t(p),\qquad 0\le\rho\le1.
\]

等价转移矩阵为 \(A_t(q,p)=\rho\mathbf1[q=p]+(1-\rho)s_t(p)\)。只拟合一个持续性参数，不拟合任意的 \(8\times8\) 转移表。

给定关注路径 \(p\)，节点发射概率为：

\[
e_t(j\mid p)=\operatorname{softmax}_j
\left(L_t^{\mathrm{base}}(j)+\kappa\mathbf1[j\in p]\right).
\]

节点预测与状态更新分别为：

\[
P(f_t=j\mid\mathcal H_t)=\sum_p w_t(p)e_t(j\mid p),
\]

\[
\alpha_t(p)=
\frac{w_t(p)e_t(f_t^{\mathrm{data}}\mid p)}
{\sum_qw_t(q)e_t(f_t^{\mathrm{data}}\mid q)}.
\]

时序固定为：预测 \(w_t\) -> 计算当前眼动概率和loss -> 用当前真实fixation更新 \(\alpha_t\) -> 更新真实belief。不能用更新后的 \(\alpha_t\) 评分同一次眼动。

### 5.3 最终选择与参数

终点选择允许受到关注状态影响：

\[
r(c=p\mid z=q,B_{\mathrm{end}})
=\operatorname{softmax}_p
\left(\theta_vV_{p,\mathrm{end}}+\theta_uU_{p,\mathrm{end}}
+\delta\mathbf1[p=q]\right).
\]

\[
P(c=p\mid f_{1:T})=\sum_q\alpha_T(q)r(c=p\mid z=q,B_{\mathrm{end}}).
\]

空序列使用中心belief对应的 \(s_1\) 作为终点状态权重。最终选择仅用于该边缘概率的监督，不用它回填早期预测。

新增参数：`attention_retention` \(\rho\in[0,1]\)、`attention_bias` \(\kappa\in[0,10]\)、`choice_attention_bias` \(\delta\in[0,10]\)。这是关注状态的持续性，不是belief forgetting的retention。

在19参数的联合模型上增加3参数，总计22个。所有路径共享这些参数。状态可以用过去眼动做在线filter；若额外展示用了完整序列的平滑状态，必须独立标为事后解释，不得用于报告预测accuracy。

### 5.4 对照、优化与正确性

固定阶段1选出的 \(\lambda_c\)，运行：

| ID | 设置 | 用途 |
|---|---|---|
| `joint-anchor` | 阶段1保留的主模型 | 无路径隐状态对照，复用其结果 |
| `attention-iid` | \(\rho=0\)，拟合 \(\kappa,\delta\) | 检验当前路径混合本身的效果，21参数 |
| `attention` | 三个新参数均自由 | 检验历史持续性的额外效果，22参数 |

两个新设置各50个独立起点；`attention`及其必要配对对照补齐200。保留一组 \(\kappa=\delta=0\) 的嵌套初值，检查实现能否复现阶段1。

全部参数仅用训练session拟合，阶段1的anchor也必须来自训练拟合与验证选择。验证回放在每条trial中重新初始化关注状态，只利用该trial已发生的fixation更新filter；不跨session传递状态，不使用验证/测试最终选择平滑前序状态来提高眼动分数。

使用缩放或log空间前向递推，计算的是每个trial序列的边缘概率，不采样隐状态，也不先硬指定一条状态路径。

accuracy penalty使用同一组边缘节点概率的 \(\log P(f_t=j)\) 作为logits；禁止先平均各状态logits或分别平均各状态accuracy loss。

缓存仍可复用belief特征，但过滤权重依赖所有发射与转移参数。用前向敏感度递推获得policy梯度，小型trial通过全部 \(8^T\) 状态枚举及有限差分验证。不能套用“各预测点彼此独立”的旧缓存梯度，也不能假设内层优化仍然凸。

\(\kappa=\delta=0\) 时节点与选择概率应复现无隐状态模型，此时 \(\rho\) 不可识别是预期现象，不能把它的方差解释为行为证据。

### 5.5 图与解释

```text
attention_comparison.png       无状态、无持续性、有持续性的训练/验证指标对比
attention_trajectories.png     固定随机trial中的8维预测前关注概率及真实注视
attention_parameters.png       rho、kappa、delta的盆地内分布及相关
attention_error_types.png      第二眼、跨树、同一路径延续及典型错误
```

若 `attention` 在验证集优于 `attention-iid`，且持续性参数与轨迹在优质fits间稳定，才得到关注持续性的候选证据；最终是否在留出session复现等统一测试后判断。只有两者都优于anchor，不能把全部改善归因于持续性。

阶段2状态轨迹图只从训练/验证集中按预先固定seed抽取trial，并允许附加固定规则选出的错误例子。不能只展示“像是在沿路径规划”的trial，也不能把模型推断状态当成已观测到的猴子心理状态。测试状态图待最终评估后生成。

## 6. 实验三：加入真实注视时长

### 6.1 时间数据与序列一致性

现有processed文件只保留节点序列，没有每次fixation的时长。复用当前 `extract_fixations()`，只为目标数据集补充：

```text
fixation_start_ms       每次去重后fixation的首个有效片段起点
fixation_duration_ms    被合并有效注视片段的持续时间之和
```

提取仍为第一个20到其后第一个22；1000 Hz使用原采样，其余沿用当前线性插值配置。去掉0、-1后，按与现有完全相同的规则合并连续同节点。

同节点的多个片段若在过滤后合并，时长只加总有效注视样本，不能用最后终点减最早起点代替。中间扫视、中心和空白不提供节点观察时长。

输出为：

```text
data/processed_eye_timed/Xixi_mask_bhv/
  Xixi_mask_bhv-c0.0625_dedup.joblib
```

原有数据保持完整。新数据的trial ID、节点value、chosen path、fixation序列、顺序和其他旧字段必须逐项相同；新增时间数组长度与各trial的fixation长度相同。

先核对5个固定训练trial的片段，再按锁定规则提取该条件全量时间字段。若序列不一致，修复时间提取对齐，不能悄悄换成另一批trial后比较accuracy。6条空序列保留空时间数组。

带时间数据继承原session划分和原trial IDs，记录新的时间数据指纹。不得依据验证/测试错误调整提取阈值；时长模型的参数与任何经验尺度只从训练数据估计。

### 6.2 一个参数的时间观测模型

令当前观测矩阵为 \(K(d)\)，均匀矩阵为 \(U_{o,v}=1/6\)。一次有效停留时长为 \(D\)，单位ms：

\[
w(D)=1-\exp(-D/\tau_{\mathrm{obs}}),
\]

\[
K_D(d)=w(D)K(d)+(1-w(D))U.
\]

短时长保留较少视觉信息，长时长逐渐接近当前近/远距离观测模型。矩阵每列仍为合法概率分布。\(K(d)\) 在这个扩展中表示充分停留时的识别上限。

新增 `observation_tau_ms`，拟合bounds为 `[1,1000]` ms，初始化在该范围对数均匀。配置 `duration_observation=false` 时不启用、不拟合该参数；数值测试用 \(w=1\) 精确回到旧观测矩阵。

必须用 \(K_D\) 同时生成真实value对应的observation权重与六分支Bayes posterior，不能只修改其中一处。继续使用现有expected-posterior数学，不增加一次观察的采样分支。

中心初始化暂时保持原来的单次中心更新，不臆造中心停留时间。只在真实任务节点fixation更新时加入 \(D\)。这样时长实验只改变一个机制。

\(\tau_{\mathrm{obs}}\) 可能与 `q_near/a_far/gamma` 补偿，不能只看它是否远离边界。需查看任务实际时长范围中的 \(w(D)\) 与 \(K_D(d)\) 是否稳定。

### 6.3 对照与时序

| ID | 设置 | 初筛 |
|---|---|---|
| `joint-time` | 阶段1主模型加时长，20参数 | 50起点，候选补齐200 |
| `joint-time-shuffled` | 相同结构，时长按固定规则打乱 | 50起点，作为必要对照时补齐200 |
| `attention-time` | 阶段2完整状态模型加时长，23参数 | 仅在状态模型有保留价值时运行；50起点，候选补齐200 |

打乱只用于模型输入副本：训练集在同一session、同一目标节点内置换已完成注视的duration，固定seed=20260912，保持训练节点序列与边际时长分布不变。

验证/最终测试的打乱对照不借用其他留出trial的时长：根据节点从训练时长库确定性抽样，随机seed由固定根seed、subset、trial UID和步骤组合生成；该节点训练库为空时使用全部训练时长库。抽样只在该次fixation结束后用于belief更新。此对照测试缺少真实时间对齐时的效果，不表示真实生理轨迹，不修改processed文件。

真实与打乱时长各自重新拟合，避免只把打乱值输入一个已适应真实时长的模型而夸大差异。

预测第 \(t\) 眼之前只能使用已经结束的前 \(t-1\) 次时长。当前真实第 \(t\) 眼的duration在计入眼动loss之后用于更新belief，随后影响第 \(t+1\) 眼和最终选择。禁止使用尚未发生的下一眼时长或trial最终长度预测当前眼动。

若没有可保留的隐状态结果，仍完整执行 `joint-time` 与其打乱对照，不中止时间实验。

### 6.4 图与判断

```text
duration_distribution.png      各节点及各步骤的真实时长分布
duration_observation.png       w(D)、不同距离/时长下的识别概率
duration_comparison.png        无时长、真实时长、打乱时长的训练/验证眼动及选择指标
duration_parameter_tradeoff.png tau与观测参数的补偿及函数稳定性
```

真实时长在验证集稳定优于无时长且优于打乱时长，支持保留该机制进入统一测试。两种时长版本相近，只说明新模型形式或总体时长分布可能有帮助，不能断言真实时间对齐解释了行为。只改善训练结果时明确报告训练/验证差距。

若 \(w(D)\) 在实际范围几乎恒为1，则模型退回按次数更新；如实记录，不强行扩大bounds寻找效果。

## 7. 实验四：小型GRU预测参照

### 7.1 目的与输入

GRU用于估计当前输入下可学习的序列关系，不替代最终解释模型。和认知模型使用同一trial、同一session划分、同一预测目标、同一可用历史。

先冻结阶段1只在训练集拟合、通过验证集选出的主模型观测参数，再分别生成三个subset的特征；测试特征仅在最终候选冻结后生成。不能使用旧全数据belief拟合参数。每个预测前缓存节点mean、entropy和上一fixation：

\[
x_t=[\mu_t(14),u_t(14),\operatorname{onehot}(f_{t-1};15)]\in\mathbb R^{43}.
\]

首眼上一节点为中心0。静态几何在此任务中固定，网络输出允许学习固定位置偏好。不额外输入真实节点value、最终选择、optimal path、未来fixation或最终序列长度。

使用baseline belief意味着此参照检验的是决策映射/历史表示，不是一个完全独立的知觉模型。平均belief近似仍然存在。

时间版本在相同belief输入上追加上一次已完成注视的duration和已发生的累计有效注视时间，均用固定的 `log1p(ms/100)` 编码。首眼为0；不使用trial结束时刻或剩余总fixation数。

### 7.2 网络与训练

第一版固定为一层16单元GRU，加14节点输出头与8路径输出头，不搜索大型结构。

\[
h_t=\operatorname{GRU}(x_t,h_{t-1}),
\qquad P(f_t)=\operatorname{softmax}(W_fh_t+b_f).
\]

最后一次真实fixation更新belief后，额外输入一次终点特征，只计算选择输出，不增加虚假的眼动预测。零fixation trial在中心特征上只计算选择loss。

trial内状态连续、trial间清零；单向处理，不使用双向RNN。padding与终点选择mask分别处理。

| 设置 | 内容 | 数量 |
|---|---|---:|
| `mlp16` | 一层16单元前馈网络，相同43维输入，无额外递归记忆 | 50个网络初始化 |
| `gru16` | 16单元GRU，相同43维输入 | 50个网络初始化 |
| `gru16-time` | GRU加已完成时长输入 | 时间数据可用时50个初始化 |

两类网络都有相同的眼动与选择输出。前馈读出是必要对照：GRU优于旧模型但不优于前馈网络时，收益可能主要来自非线性，而不是额外序列记忆。

神经网络不机械套用“优质盆地不足20就补200”的规则，报告50次初始化的训练/验证分布；主seed选择最低验证分数，不选择最高测试accuracy的网络。

训练初始配置固定在独立YAML：Adam，learning rate=0.001，batch=128训练trials，最多300 epochs，梯度范数上限5，float64，不使用混合精度。每个epoch结束计算训练目标与完整验证分数 \(S_{\mathrm{val}}\)。验证分数连续30个epoch相对改善不足 \(10^{-6}\) 时停止，保留最低验证分数的checkpoint。

早停只依据验证集；最大epoch数、网络结构和学习率均在测试解锁前固定。达到300 epoch仍改善时如实记录，不在查看测试表现后延长训练或更换checkpoint。任何后续探索须单独记录，不能继续把同一测试集当成未见测试。

损失使用同一 \(\lambda_c\) 的平均眼动NLL、现有accuracy surrogate与平均选择NLL。冻结观测参数后的gamma正则是常数；记录它以便跨模型展示，但它不影响网络训练梯度。

mini-batch按trial采样时，眼动项除以训练集平均fixation数/每trial，选择项按trial平均，避免每批除以不同有效fixation数而改变全量目标的权重。完整训练目标仍按 \(N_f,N_c\) 精确汇总。

### 7.3 图与解释

```text
recurrent_learning_curves.png  训练目标、验证分数及眼动/选择分项随epoch变化
recurrent_comparison.png       解释模型、MLP、GRU与GRU-time的训练/验证表现
recurrent_error_types.png      第二眼及固定错误类型的变化
recurrent_seed_spread.png      网络初始化间的指标分布
```

GRU在验证及最终测试中优于MLP和解释模型时，下一轮再通过历史截断等分析寻找可解释的机制；本轮不据此解释某个神经元。若仅训练accuracy大幅提高而测试没有提高，不能认为其已获得更强的预测能力。

GRU参照的高分既不是本任务的理论预测上限，也不能在没有未见数据验证时当成真实可达到的泛化水平。不得通过输入最终选择或更完整的未来数据人为制造它优于解释模型的结论。

## 8. 跨阶段起点、筛选与比较规则

### 8.1 起点可复现与扩展

解释模型的每个新设置预先生成200点LHS，seed root=1234，任务seed为1234..1433。初筛仅执行前50点，补齐时执行余下150点。

不能先生成50点LHS，再生成200点LHS后复用相同seed文件，因为这会改变前50个seed的初始化含义。CLI仅增加必要的初始化总数、任务子集参数，续跑核对初始化向量与配置。

相同参数维度、不同 \(\lambda_c\) 的设置使用完全相同的初值。不同维度模型使用确定的LHS与额外嵌套初值，不声称仅相同seed号就意味着共享参数初值逐元素一致。

每次50个独立起点均保存。定向的嵌套初始化使用单独标识，不混入随机起点成功率。小规模smoke fit只验证实现，不保存正式结果。

### 8.2 优质盆地与推进规则

同一设置内沿用首个显著训练objective跳跃规则，其优质盆地集合只用于优化与参数稳定性诊断。预测主seed在全部通过数值核对的有效fit中按最低 \(S_{\mathrm{val}}\) 选择；若分数在 \(10^{-10}\) 内相等，依次选更低训练objective和更小seed。

最低训练objective seed另外记录，不能为展示更高训练accuracy替换主seed。验证最优seed若不在训练优质盆地内，保留并明确说明这一现象，不人为排除它。

初筛后，处于验证集眼动/选择指标Pareto前沿的候选以及必要机制配对对照补齐200点。最终要选作下一阶段anchor的设置必须完成200点；若无改善，复用本轮训练/验证流程下已有anchor，不复用旧全数据拟合结果。

若50点训练优质盆地不足20，但设置仍有验证竞争力，同样补齐200。200点后仍不足20时报告优化不稳定，不自动无限增加起点。区分保存成功、优化收敛与达到迭代上限。补seed的决定在测试解锁之前完成。

阶段1选择后续 \(\lambda_c\) 时，先在验证集筛选相对训练集baseline加读出对照：眼动Top-1下降不超过0.5个百分点、眼动NLL/预测增加不超过0.01 nat的设置；在其中按最低 \(S_{\mathrm{val}}\) 选择，同分选更小 \(\lambda_c\)。

这两个阈值是预先指定的实用容忍范围，不是统计显著性标准。若没有候选通过，后续仍以 `joint-c03` 作为预先规定的联合对照继续实验，同时保留原baseline，明确阶段1未得到可接受的联合改进。

### 8.3 必报指标

| 类别 | 指标 |
|---|---|
| 眼动 | 纯NLL、NLL/预测、Top-1、Top-2、逐步accuracy，重点第二眼 |
| 最终选择 | 纯NLL、NLL/trial、8路径Top-1/Top-2及路径混淆矩阵 |
| 错误结构 | 真实3预测4、真实5预测6、真实10预测9；同时报告错误数与该真实节点全部决策数 |
| 优化稳定性 | 起点总数、优质盆地数、收敛数、迭代上限数、参数边界率 |
| 计算成本 | 编译时间、预热评分/梯度时间、单fit耗时、整轮wall time、RSS/GPU峰值 |

所有预测指标明确标注 `train`、`validation` 或 `test`；总NLL用于保存核对，不用不同样本量下的总和判断泛化差异。可补充近似并列集合accuracy，但必须同时报告平均集合大小，不能替代固定Top-1/Top-2。

同一subset内，各模型先在每trial汇总正确数和loss，按session分层做2,000次配对trial bootstrap，seed=20260912。bootstrap不重新拟合；区间以当前session为条件，不覆盖参数估计与完整跨session变异。另列各session指标，尤其最终测试的3个session。只有3个测试session，不能用很窄的trial条件区间声称已经覆盖广泛跨日泛化。

训练与测试来自不同trial，二者不是逐trial配对样本。训练-测试差距通过各自的样本统计计算；如需区间，在两部分独立重采样，再取差值。

fit seed是优化起点，不是独立行为样本。不得对seed accuracy做普通t检验来宣称行为显著改善。

最高训练accuracy seed可以在训练诊断中补充展示，但不能替代验证选出的主seed。不计算所有seed的测试accuracy来找“最佳测试seed”。不同训练loss的objective、加权NLL与标准BIC分开，不以惩罚后objective代入BIC。

结论同时说明“提高了多少”“付出了什么代价”和“仍然解释不了什么”。只改善选择却损害眼动、只改善Top-1却显著损害概率质量，均报告为取舍，不写成整体改进。优化未收敛时不能把较差结果直接归因于模型机制无效。

### 8.4 四阶段完成后的统一测试

先将baseline及每个机制候选/必要对照的模型配置、主seed、网络checkpoint、数据指纹和split写入结果记录并冻结。候选名单根据训练/验证确定；没有改善的机制也保留至少一个预先确定代表，避免只报告成功实验。

随后一次性回放这些固定结果在训练、验证和测试三个subset上的表现。测试不运行优化器、不更新参数、不做梯度、不进行GRU早停，也不把训练和验证合并重拟合后再展示为同一结果。

最终主要展示：

| 模型/主seed | 训练眼动Top-1/Top-2 | 测试眼动Top-1/Top-2 | 训练路径Top-1/Top-2 | 测试路径Top-1/Top-2 | 训练/测试每样本NLL |
|---|---|---|---|---|---|
| 训练集baseline + readout | 待运行 | 待运行 | 待运行 | 待运行 | 待运行 |
| 联合选择loss | 待运行 | 待运行 | 待运行 | 待运行 | 待运行 |
| 路径隐状态与必要对照 | 待运行 | 待运行 | 待运行 | 待运行 | 待运行 |
| 时长与必要对照 | 待运行 | 待运行 | 待运行 | 待运行 | 待运行 |
| MLP/GRU预测参照 | 待运行 | 待运行 | 待运行 | 待运行 | 待运行 |

每行训练与测试必须来自完全相同的参数/checkpoint。额外报告accuracy差距 `train - test` 与NLL差距 `test - train`，并保留完整验证列。训练提高而测试下降，明确报告过拟合/泛化失败；测试差距也可能包含时间上的行为漂移，结合三个测试session的分项观察，不能单凭差距归因。

预先声明的主候选由验证规则决定；测试用于独立评价，而不是再次搜索模型。测试图和错误案例在全部候选锁定后才能生成；若根据它们提出新的修改，记录为下一轮探索，需要新的未见数据来验证，不能在同一测试集上反复选择后继续称作盲测。

## 9. CPU、GPU与运行安排

### 9.1 实际资源快照

2026-09-12 23:44 CST核对：

| 资源 | 状态 |
|---|---|
| CPU | AMD EPYC 9754，128物理核/256逻辑CPU |
| 内存 | 总计503 GiB，`MemAvailable`约147 GiB |
| GPU | RTX 4090，约24 GiB显存，利用率0%，已用约204 MiB |
| 项目所在磁盘 | 可用约518 GiB |
| Python | uncertainty环境中尚未安装PyTorch |

该快照不是未来可用资源的保证。每阶段启动前重新检查正在运行的进程、短时CPU占用、内存与GPU，不终止其他实验来腾资源。

### 9.2 解释模型

复用一个外层进程池，同阶段的全部配置与seed放在同一个任务队列，空闲worker立即领取下一个任务。

每个worker的Numba、BLAS、OpenMP均为单线程。默认目标上限200 workers，但实际为待运行任务数、空闲CPU预算与内存预算的最小值：

\[
1.25\,R_{\mathrm{worker,peak}}\,W+20\ \mathrm{GiB}
<\operatorname{MemAvailable}.
\]

父进程缓存也计入测量。小批任务比较物理核数附近与更多逻辑核的吞吐量，不能假定200个进程与单进程具有相同单fit耗时。

图只在拟合任务完成后读取已原子保存的训练/验证结果，少量绘图进程不阻塞拟合pool。整个阶段拟合结束并完成报告、提交后，才开启下一个阶段。前3个阶段的并行绘图不得触发测试评估。

### 9.3 GRU

阶段4使用独立预测参照环境安装兼容当前驱动的PyTorch，不改变正在运行的categorical环境。本轮写计划时不安装。

GPU先运行1个任务测速度与峰值，再根据显存和吞吐量尝试2个，最多4个独立训练任务；不把200个GPU进程同时放上单张4090。数值使用float64，因此是否比CPU快也以小规模实测为准。

数据预加载后使用少量CPU线程，避免GPU训练同时占满所有CPU。原子保存checkpoint，训练过程不累计大量逐epoch checkpoint。

### 9.4 时间估计与监控

此前Xixi mask20数据baseline前10个seed的单fit耗时约154至495秒，包含当时并行负载；数据集现已更换，该数值仅作为历史参考。新估时基于本轮22,438个训练预测及5,042个验证预测，不用全量旧数据计数推算。

每阶段只先做约100条短训练trial的预热评分、梯度与RSS测试；正式初筛直接开始，使用最早完成的约10个正式任务更新预计完成时间，不先完整跑一份额外fit来估时。测试集不参与性能调优或smoke fit。

估计同时考虑剩余任务数、有效并行度与长尾：

\[
T_{\mathrm{remaining}}
\approx\frac{n_{\mathrm{pending}}\,\operatorname{median}(T_{\mathrm{fit}})}{W}
+T_{\mathrm{tail}}.
\]

报告中位、90%分位、整轮wall time与估计区间，不只报告最短seed。神经网络先用短warmup测每epoch耗时后估计，不提前编造GPU训练时长。

长时间运行约每30分钟核对完成数量、异常、资源与预计剩余时间；出现任务失败及时处理。没有数值故障或资源问题时，不因超过任意10分钟阈值终止正常fit。

## 10. 数据、图与实验记录

### 10.1 独立结果结构

```text
exploration/categorical_sequence/
  01_joint/
    <setting>/data/<dataset>/<dataset>_seed-<seed>.joblib
    <setting>/figs/<dataset>/<train|validation|test>/*.png
    figs/comparison/*.png
  02_attention/
    <setting>/data/<dataset>/<dataset>_seed-<seed>.joblib
    <setting>/figs/<dataset>/<train|validation|test>/*.png
    figs/comparison/*.png
  03_duration/
    <setting>/data/<dataset>/<dataset>_seed-<seed>.joblib
    <setting>/figs/<dataset>/<train|validation|test>/*.png
    figs/comparison/*.png
  04_recurrent/
    <setting>/data/<dataset>/<dataset>_seed-<seed>.joblib
    <setting>/figs/<dataset>/<train|validation|test>/*.png
    figs/comparison/*.png
  figs/final_comparison/*.png
```

各阶段目录下都保留全部有效fit，不在本轮自动删除非最优seed。`test/`与`final_comparison/`在最后统一评价前不生成性能图片。只复用本轮相同split下的对照结果，不复制几百份joblib，也不引用旧全数据fit作为训练基准。

最终新增：

```text
train_test_fixation_accuracy.png  眼动Top-1、Top-2；每模型train/test并列柱
train_test_choice_accuracy.png    最终路径Top-1、Top-2；每模型train/test并列柱
train_test_nll.png                眼动/路径平均NLL的train/test比较
generalization_gap.png           同一模型的accuracy与NLL训练-测试差距
test_step_accuracy.png           测试逐步准确率，突出第二眼
```

最终图带置信区间、样本数、主seed与split说明。通用诊断分别在各subset下生成，不能把测试trial混进训练belief均值、观测参数选择或训练准确率。

### 10.2 每个fit保存什么

继续每训练任务一个joblib，保存：完整配置、实际seed与初始化、参数或网络权重、自由参数名、训练loss与objective、固定参数下的验证指标、各自预测/选择数与trial IDs、训练chosen paths、优化状态、耗时、数据指纹、split列表/指纹与代码版本。

时长实验另记录时间数据来源与指纹；网络结果只保存一个CPU上的验证最优state dictionary、所选epoch与紧凑的训练/验证epoch指标数组。续跑核对配置、数据/split指纹、目标路径、初始化和schema；旧全数据fit不能通过新split的续跑校验。

最终测试指标记录到Markdown结果表与图片，关联冻结fit路径和checkpoint，不为测试重新生成一份“拟合结果”，也不根据测试表现改写原fit的主seed或最佳epoch。

不保存每fit完整belief、隐状态或预测大数组。诊断回放最优seed时即时计算；网络与模型共用同一指标统计口径。

### 10.3 可提交的实验记录

新增 `docs/categorical_sequence_experiment_results.md`，按四阶段逐次追加，包含：

1. 实际执行的配置、数据、session划分、任务数量、版本与命令。
2. 主结果表：baseline、对照、候选，明确验证集seed选择依据；前3阶段仅填训练/验证，最终补齐同一参数的训练/测试对照。
3. 本阶段PNG列表与相对路径链接，以及最重要的图片解释。
4. 参数/优化稳定性、耗时、失败任务与已知限制。
5. 支持或不支持的假设、后续anchor选择、下一阶段具体设置。

任何与原计划不同的范围、参数、指标、数据处理或预算都在同一报告中注明改动时间和理由。保留负结果与限制，不把事后发现写成事前预测。

不增加summary CSV、JSON或单独运行日志。数字写入Markdown表，原始fit与图片保留在上述结果目录。

当前Git忽略 `exploration/`、joblib与PNG。阶段提交包含代码、YAML、测试与Markdown结果记录；数据和图片保存在本机并由报告链接，不强制加入Git，不改 `.gitignore` 绕过现有约定。

## 11. 阶段验收与中文提交

### 11.1 每阶段必须完成的流程

```text
实现本阶段最小改动
-> 数值/梯度/关闭开关回归
-> 小规模smoke与资源检查
-> 仅用训练集正式拟合与必要补齐
-> 固定参数验证回放并按验证规则选择主seed
-> 生成训练/验证通用诊断及阶段对照图
-> 更新中文Markdown实验记录
-> 检查差异并中文提交
-> 进入下一阶段
```

阶段4在上述训练/验证流程完成后，先冻结四阶段全部候选，再统一评估测试集，完成最终训练/测试图表与中文提交。前3阶段提交时，测试栏明确标为未评估，不能提前看测试结果来决定下一阶段。

图片检查可读取、标签完整、无重叠；参数稳定性使用训练优质fits，其余诊断使用验证选出的同一主seed。网络同样使用验证选出的checkpoint/seed，并展示训练/验证初始化分布。

每阶段运行修改范围对应的真实实现测试；阶段结束运行categorical相关回归。修改数据提取时额外运行眼动和数据测试，加入网络时运行因果mask/保存回放测试。最终完整运行：

```bash
PYTHONPATH=src /home/zzh/anaconda3/envs/uncertainty/bin/python \
  -m unittest discover -s tests -p 'test_*.py'
```

可选PyTorch测试在独立环境执行，基础categorical测试不要求导入PyTorch。

数据划分专项测试必须验证：session/UID不重叠且完整覆盖；训练目标不访问验证/测试标签；subset样本数与loss分母正确；模型缓存有subset边界；时间/GRU输入不包含未来信息；修改测试标签不能改变训练参数、验证主seed或训练checkpoint。最后这项用小型合成数据验证，不对真实测试集做调参。

### 11.2 版本隔离

当前工作区已有尚未提交的path gain实现和路径分析脚本。执行阶段1前先记录这些差异；若与四阶段改动交叠，建立可回溯的基线提交，提交信息明确它们属于先前工作，不能伪装成本轮新增结论。

已有运行中的任务先检查来源代码与缓存位置；修改实现不能覆盖它们正在加载的源码、Numba/native缓存。必要时使用独立worktree，数据只读共享，结果写入新目录。

每次提交只暂存本阶段或明确记录的前置改动，不执行 `git add -A` 混入未知修改。`bak/`、原始数据、缓存、临时文件和拟合输出继续排除。用户授权的是阶段中文提交，本计划不包含自动push。

### 11.3 提交信息

实际提交信息根据结果措辞，不能在无改善时写“提高准确率”。建议格式：

```text
实验一：加入路径选择联合损失并记录对照结果
实验二：加入路径关注隐状态并完成持续性对照
实验三：加入注视时长观测并完成置换对照
实验四：完成GRU参照及四阶段训练测试对比
```

报告写明实现所依据的基线commit；阶段最终报告由该阶段提交版本标识，不试图在提交内容里预先写入其自身尚不存在的hash。提交成功后核对工作区与提交包含的文件，再推进下一阶段。

## 12. 实施进度

- [x] 核对当前代码、基准配置、目标数据与服务器资源。
- [x] 写出四阶段模型定义、对照、记录与提交规则。
- [x] 比较8个候选数据集，确定Xixi c0.0625及13/3/3个session的固定划分。
- [x] 实验一：实现、拟合、画图、记录、中文提交（800/800，`bda9cd1`）。
- [x] 实验二：实现、拟合、画图、记录、中文提交（400/400，持续性未获支持）。
- [x] 实验三：时间数据、实现、拟合、画图、记录、中文提交（400/400，时间对齐收益不明确）。
- [ ] 实验四：环境、训练、画图、记录、中文提交。

当前执行动作：以joint-c03（lambda=0.3）为anchor，实施路径关注隐状态及rho=0对照；测试集仍未解锁。
