# 独立可微 categorical 模型

`uncertainty.differentiable` 使用 PyTorch float64 实现观测核、belief 递推、
43维特征和眼动/选择读出。三个观测参数和全部决策参数从第一个 batch 起联合训练。
保留 linear、MLP 和 local 读出；MLP 可注入独立的局部路径信息模块。
没有遗忘、时长调节或冻结 belief。
旧 JIT 实现仅作为数值对照；新核心不导入旧模型或实验脚本。

## 模块与接口

| 模块 | 对象 | 职责 |
|---|---|---|
| `data.py` | `TrialTensors` | 从已验证的 `TrialBatch` 编码类别、路径，支持 `.to()`、`.select()` |
| `belief.py` | `BeliefFilter` | 持有观测参数，构造观测核，递推和计算均值/熵 |
| `model.py` | `CategoricalModel` | 直接持有编码层和两个预测头，提供特征、预测与联合损失方法 |

预测、读出与损失由同一个 `CategoricalModel` 类实现，不再单独包装读出、损失或输出类。
`BeliefFilter` 保留为负责贝叶斯递推的计算组件，`TrialTensors` 只负责数据。

模型接口为 `model(value_indices, fixations, lengths)`。
节点值类别为0～5；fixation为外部节点编号1～14，padding为−1；中心位置为0。
选择标签为几何定义中8条路径的索引0～7，只传给损失，不传给模型。
返回三元组 `(eye_logits, choice_logits, beliefs)`，形状分别为 `[B,T,14]`、`[B,8]`、`[B,T+1,14,6]`。
`model.features(beliefs, fixations, lengths)` 构造43维特征；
`model.loss(eye_logits, choice_logits, fixations, lengths, choices, train_mean_length)` 计算联合损失。
损失系数在构造模型时设置，gamma直接取自模型；训练集平均长度作为loss的显式参数，不另建损失对象。

校验只放在必要的入口：任务层验证路径和几何，张量转换确认节点值可编码，belief构造检查概率与参数边界。
内部方法信任这些输入，不重复检查路径、几何数值或每个batch的训练集平均长度。
训练保留非有限损失/梯度检查；配置中的学习率交给Adam检查，CLI只检查影响循环和早停的设置。

## 观测与 belief

固定混淆矩阵 $C$ 的行是观测类别、列是真实类别，对角线为0，每列和为1。
所有距离使用15个位置的全局最大距离归一化：

$$w(d)=a_{far}+(1-a_{far})(1-d/d_{max})^\gamma$$

$$K(o\mid v,d)=w(d)[q_{near}\mathbf1_{o=v}+(1-q_{near})C_{ov}]+(1-w(d))/6.$$

每个节点的递推与当前 JIT 的枚举观测更新相同：

$$\widetilde b(v)=\sum_o K(o\mid v^*)\frac{b(v)K(o\mid v)}{\sum_u b(u)K(o\mid u)},
\qquad b'(v)=\frac{\widetilde b(v)}{\sum_u\widetilde b(u)}.$$

这保留逐步平均后验的原有语义，不等同于对全部潜在观测历史进行精确边缘化。
不采样观测，不截断时间梯度。每次 forward 根据当前参数重新计算观测核和 belief。

状态0是完成中心观测之后的 belief，可用于预测第一眼；完成第 $t$ 次 fixation 后得到状态 $t$。
因此 `beliefs[i,lengths[i]]` 是选择时的状态，对应旧实现的 `belief_trajectory[i,lengths[i]+1]`。
零 fixation trial 仍有中心观测并预测选择。padding 状态重复终点 belief。

模型直接训练 `q_near`、`a_far` 和 `log_gamma`；`gamma=exp(log_gamma)` 保持计算图。
更新后在 `no_grad` 下投影到配置边界；默认 `q_near∈[0.2269980568787163,1]`、
`a_far∈[0,1]`、`gamma∈[0.05,100]`。q的下界必须满足 $q\ge\max(C)/(1+\max(C))$。
允许 `a_far=0` 初始化。prior、confusion、类别值和几何固定。

最大距离处对幂函数的零底数作安全处理；零概率熵遵循 $0\log0=0$。
不可能观测的零分母用安全占位值处理，不扰动正分母；不对 belief 添加概率下限。
参数边界处不要求存在唯一双侧导数；梯度数值对照在区间内部进行。

## 决策与损失

特征顺序为14个原始均值、14个归一化熵 $-\sum b\log b/\log6$、15维上一位置 one-hot。
均值不除以6，第一状态的上一位置为中心。有效特征满足 $t\le lengths$。

linear使用43→14和43→8两个线性头，共968个决策参数；
MLP使用共享的43→16 Tanh编码层和16→14、16→8两个头，共1078个决策参数。
加上三个观测参数，分别为971和1081个训练参数。

令 $M_{it}=\mathbf1[t<lengths_i]$、$\bar T$ 为固定的训练集平均序列长度：

$$L=\frac{\sum_{it:M_{it}=1}(CE_{eye,it}+2s_{it})}{B\bar T}
+0.3\frac{\sum_i CE_{choice,i}}B+0.01\gamma,$$

$$s_{it}=\operatorname{sigmoid}[(\max_{j\ne y}z_{it,j}-z_{it,y})/0.02].$$

损失只提取 mask 内的眼动 logits 和标签；padding 标签不会传入交叉熵。
每条 trial 贡献一次选择损失，包括零 fixation trial。
训练以固定 $B\bar T$ 归一化，使不同长度 batch 的加权聚合一致；评估眼动平均NLL以实际有效 fixation 数归一化。
gamma正则参与梯度，不再是报告常数。选择最佳epoch/seed使用验证集眼动平均NLL加选择平均NLL，不含正则或smooth项。

## 训练与保存

脚本中的一次更新为 `zero_grad → forward → loss → backward → clip → Adam.step → project_parameters_`。
默认学习率0.001、batch128、梯度裁剪5、1500epoch、patience100；相对改善阈值1e−6仅控制patience，
每次实际验证分数改善都会保留最佳状态。验证使用分批 `no_grad`，不更新参数。

每个seed仅保存一份包含完整 `state_dict`、独立配置、划分与数据SHA256、最佳状态指标及训练历史的joblib。
学习后的观测参数与决策头总是来自同一epoch。回放从该状态恢复，不重新读取历史anchor。
结果格式为 `differentiable-categorical-v2`，决策层直接存于模型下，旧checkpoint不兼容。
历史参数仅在编写独立实验配置时用于确定初值。

外层seed进程池、内部单线程；缓存只包含原始trial数组。测试集只在选定checkpoint后由独立评估CLI显式解锁。
运行命令见 `scripts/descriptive/differentiable/README.md`。


### Local 节点读出

`model.readout: local` 使用原始节点均值 V、除以 log(6) 的节点熵 U，
以及固定静态几何 bias。每个节点的 logit 为上述特征与共享权重的内积，
无额外节点截距。14 个眼动权重的顺序为 value、uncertainty、distance、side、
switch、class1、class2、class3、tree、descendant、ancestor、same_level、
vertical_left、vertical_right。

bias 与旧 raw policy 一致：负欧氏距离、左 +1/右 -1、换侧 +1/同侧 -1
（中心为 0）、前三类指示变量（第四类为参照）、有符号树距离、后代/祖先/
同层指示变量，以及分别作用于左右树的目标上下符号。所有九类静态 bias
固定启用，不引入历史动态 switch 或其他分支。

初始化时从任务几何生成 15×14×12 的 buffer，预测第 t 次注视时仅按第 t-1
次真实注视查表，第一眼使用中心。无需在每个 trial 中重复存储几何特征。
V 和 U 在 forward 内从可微 belief 计算，14 个读出权重与观测参数联合优化。
眼动 padding 仍由原 mask 排除；终点选择使用原始 43 维特征的线性头。
配置入口为 `scripts/descriptive/differentiable/configs/local.yaml`。

## 独立局部路径信息模块

`PathInformation(paths, value_levels, mode, chunk_size)` 接收有效状态 `[N,14,6]` 和
当前中心视觉观测核 `[6,6]`，返回原始 VOI（奖励单位）、IG（nats）或二者拼接。
它不导入 belief、完整模型或旧 JIT 代码，不接收真实值、注视标签和选择标签。
模型通过可选 `path_information` 对象注入；关闭时维持原网络和 checkpoint 键。

实际历史 belief 仍按完整视野递推，假想信息只来自目标节点。这是精确的局部信息价值，
不是完整视野信息价值。每次 forward 合并有效时间状态（含终点状态）后分块计算，
无采样、无截断梯度、不提前合并六种条件后验。共享 MLP 因此使用43/57/71维输入；
三种扩展增加224/224/448个学习参数，信息模块只有固定 buffer。

令 $K=q_{near}I+(1-q_{near})C$，$q_a(o)=\sum_v b_a(v)K(o|v)$。
仅目标节点替换为 $b_a^o(v)=b_a(v)K(o|v)/q_a(o)$，其余节点不变。
节点均值为 $\mu_a$，路径均值为 $Q_p$，定义

$$A_a=\max_{p:a\in p}(Q_p-\mu_a),\quad B_a=\max_{p:a\notin p}Q_p,
\quad r_a(o)=\sum_v v b_a(v)K(o|v).$$

则精确局部 VOI 可以无除法计算：

$$VOI_a=\sum_o\max(q_a(o)A_a+r_a(o),q_a(o)B_a)-\max_pQ_p.$$

IG先用树形inside/outside递推一次计算
$J_a(v,p)=P(V_a=v,P^*=p|b)$；并列最优按全局最优路径数量均分。
再计算 $T_a(o,p)=\sum_vK(o|v)J_a(v,p)$，令 $r_p=P(P^*=p|b)$：

$$IG_a=\sum_{o,p}T_a(o,p)\log\frac{T_a(o,p)}{q_a(o)r_p}.$$

这与观察前路径熵减去六分支后验路径熵的加权和等价；不是节点熵相加或MLP输出熵。
VOI与IG进入网络前分别除以15和$\log8$；诊断保留原始单位。不对小负舍入误差截断。
零概率项遵循 $0\log0=0$，仅保护对数输入，不给概率加平滑常数。
VOI几乎处处可微；概率边界与路径并列点单独验证稳定性，有限差分在内部可微点进行。
三个观测参数仍参与联合训练；其中$a_{far},\gamma$经历史belief影响特征。

实验与GPU基准入口见 `scripts/descriptive/path_information/README.md`。
