# 实验 A · 正式信念搜索模型的参数恢复

## 研究问题

如果猴子的行为确实由现在的模型生成，用相同任务布局、样本量和训练方式，能在多大程度上找回生成参数？同时检验原始权重和预测分布，区分参数偏差与行为偏差。

**数据版本**　实验 A 的 Xixi No mask 使用 Xixi5。当前正式流程使用 Xixi15，旧实验的恢复结果不适用于这套新权重。

本实验用当时的 6 套正式权重作为生成真值。每套分别生成 10 份数据，每份重新初始化并联合估计全部参数，共 60 次回拟。每次都更换了模拟种子和拟合种子，重复之间的变异同时包含行为抽样和初始化的影响。固定六套真值只能评估在这些参数附近、当前样本量下的恢复表现，不能证明全参数空间可识别。

## 生成与回拟

| 被试 | 拟合组 | 每份 TRAIN | 每份 VALIDATION | 模型参数个数 |
|---|---|---:|---:|---:|
| Xixi | No mask | 2,088 | 448 | 614 |
| Xixi | c = 1 | 3,277 | 702 | 614 |
| Xixi | 三个低对比度 | 10,191 | 2,184 | 624 |
| Yaya | No mask | 9,219 | 1,976 | 614 |
| Yaya | c = 1 | 2,791 | 598 | 614 |
| Yaya | 三个低对比度 | 7,611 | 1,632 | 624 |

1. 使用登记模型 15 的验证集最优权重。核对权重、配置、划分和训练、验证数据指纹。每个布局保留原 trial ID 和 14 个节点奖励。猴子的注视、时长、停止位置和选择都不进入生成规则。
2. 从中心观察开始，按期望更新信念。每步随机抽取 STOP 或继续。若继续则抽取下一注视并更新信念，若停止则按八条路径的条件概率抽取选择。保留零次注视和连续重复注视。达到 128 次后仍继续会中止生成并报错，防止伪造一个终点。
3. 每份回拟用项目的随机初始化，独立估计观测、记忆、注视、STOP、choice 的全部自由参数。正式模型的初始值约束和固定参数不变。优化器只接收模拟行为及任务数据。各低对比度条件各有一个衰减参数和四个 STOP 参数，三个条件共享记忆、注视和 choice。低对比度为 0.25、0.125、0.0625。
4. 训练 1,000 轮，Adam，学习率 0.001，每个条件每步 128 个 trial，梯度范数上限 5。每个条件的目标为按 TRAIN 平均注视次数归一化的注视 NLL 加完整停止时刻 NLL、终点选择 NLL，后两项权重均为 1。低对比度各条件等权。第 1 轮及每隔 5 轮验证，按条件等权的验证分数最低点选轮。所有报告使用选中权重，另保留末轮训练状态。
5. 在同一批模拟验证历史上回放生成模型和恢复模型，复核训练记录、输入指纹与逐 trial 缓存。没有读取正式 TEST。模拟验证集参与选轮，预测对比可能略乐观。

## 判断恢复质量

每个条件固定一套真值，重复 10 次。标量误差定义为估计值减真值。表中报告偏差、样本标准差、平均绝对误差和均方根误差。不要在固定真值的 10 次重复上求真值与估计值的相关。跨低对比度共享的系数只记一次。

1. **观测与记忆**。报告衰减指数、距离为一个树枝长度时的正确观测概率和记忆保持率。q(d) = 1/6 + 5/6 × (1 − d/D)^γ，D 为任务几何中的最大距离。曲线按每次估计先计算概率，再求均值和样本标准差。固定端点 q_near = 1、a_far = 0 不参与恢复评分。另在同一次联合回拟内两两比较低对比度条件，统计 q(1) 差值以及 10 次中恢复出正确大小顺序的次数。
2. **注视**。将权重转成 43 行特征乘 14 列候选位置。每行减去该行均值，消除 softmax 对公共平移的不敏感性。按节点价值、熵、上一位置和全矩阵计算元素相关及相对 Frobenius 误差 ‖估计 − 真值‖ / ‖真值‖。热图分别给出真值、回拟均值、逐元素平均绝对误差和重复间标准差。最后给两个读出相同的生成信念与上一位置，逐个继续状态计算注视概率总变差距离 TV = ½ Σ|p − q|、KL 和首选位置一致率。
3. **选择**。按深度对比三项节点价值权重与三项熵惩罚。图中的熵权重带负号，CSV 的 penalty 保留模型实际存储的正幅度。比较时不跨三个低对比度重复计数。
4. **停止**。按条件比较偏置、策略加权节点确定性、路径最大确定性、时间系数。另在条件内部计算估计误差之间的 Pearson 相关。时间系数下限为 0.000001。接近零的系数用绝对误差。每格只有 10 次重复，相关图只用于提示可能的参数补偿。零方差时相关未定义。另按训练轮次检查时间系数的变化，横轴为训练 epoch，橙点对应验证集选中轮次。
5. **预测**。分别用各自的观测和记忆参数重建模拟历史下的信念。比较注视、选择、整体 STOP、终点 STOP 准确率以及三项 NLL 和总分。整体 STOP 的分母为所有有效决策状态，终点 STOP 分母为 trial 数。图中每个差值均先在同一份验证数据上相减，单位为百分点。gaze_policy.csv 中 tv 表示固定相同信念后的注视分布距离，fixation_tv、choice_tv、stop_tv、terminal_tv 允许两套模型各自更新信念。

## 复现

在项目根目录使用 BayesianBrain 环境。生成阶段拒绝覆盖既有目录。若要另跑一份，在所有命令上指定同一个新 `--root`，报告命令同时指定新的 `--figures`。

```bash
export PYTHONPATH=src:.
python -m scripts.additional.parameter_recovery.data --device cuda --seed 1234
python -m scripts.additional.parameter_recovery.data --verify
python -m scripts.additional.parameter_recovery.fit --device cuda --smoke-test
python -m scripts.additional.parameter_recovery.fit --device cuda --workers 3 --stage first
python -m scripts.additional.parameter_recovery.report --device cpu --first
python -m scripts.additional.parameter_recovery.fit --device cuda --workers 3 --stage remaining
python -m scripts.additional.parameter_recovery.report --device cpu
```

数据与权重在 `data/parameter_recovery/experiment_a/`，图在 `figures/parameter_recovery/experiment_a/`。每个 job 的模拟种子、各划分样本量和异常计数见 diagnostics.csv，拟合种子与哈希见 manifest.csv。pilot 保存第一批核查，正式结论从 summary 的 60 次汇总读取。只重画图可执行 `python -m scripts.additional.parameter_recovery.report --plot-only`。

执行队列会检查已完成任务的输入和权重并跳过，遇到有效 progress.pt 时续训。已有真实模型保持只读。临时停止某次拟合时，在本实验的 fits/任务名 下创建 STOP，恢复前移除该标记并重启相应阶段。处理意外退出时保持种子、设备、轮数、代码与协议不变。
