# 观察收益—成本模型：2026-09-30 实验

目标：检验停止能否由继续观察的预期收益解释，尤其是真实 0–3 次注视的短 trial。
现有最佳 `HistoryCommitmentModel`（固定泄漏）保持不变，作为参考。

## 数学定义

`ObservationValueModel` 使用现有完整视野的 belief 更新。令

\[
u_p(b)=\sum_{j\in p}\mathbb E_b[V_j]+\beta_p-\bar\beta,
\quad S(b)=\max_p u_p(b),\quad V_0(b,s)=S(b).
\]

路径偏置表示固定的路径偏好，与真实路径奖励无关。观察成本为

\[
c_j(s)=\operatorname{softplus}(a)+\operatorname{softplus}(d)D_{sj}/D_{\max}.
\]

前瞻深度 H=1 或 2，按以下递归计算：

\[
Q_{H,j}(b,s)=-c_j(s)+\sum_{o=1}^6P(o\mid b_j) V_{H-1}(b^{j,o},j),
\qquad V_H(b,s)=\max\{S(b),\max_jQ_{H,j}(b,s)\}.
\]

每个真实决策步重新规划 H 步，不使用真实剩余注视数。H 不是探索截止时间。
预测观测由当前节点 belief 与当前可学习 foveal kernel 计算；不读取真实奖励。
两步规划允许第二步自适应选择节点和提前停止。数据是去重后的注视事件，因此训练读出、
规划和模拟都排除紧邻重复节点；隔着其他节点后允许返回。
实际回放和模拟仍使用完整视野核；假想规划仅考虑中心节点。这是受限前瞻近似，
不是完整视野上的精确最优策略，也不是精确无限期 Bellman 解。

行为概率为

\[
h=\sigma((S-\max_jQ_{H,j})/\tau_s),\quad
\pi_f=\operatorname{softmax}(Q_H/\tau_f),\quad
\pi_c=\operatorname{softmax}(u/\tau_c).
\]

温度均为 exp 参数化。初始固定观察成本 0.1、距离成本 0.05，温度分别 0.1、0.1、1。
没有额外时间驱动项、终点标签加权、累计证据阈值或可接受度特征。

第三候选 `lookahead2_mlp` 在 fixation logits 上加入 72→16(tanh)→14 网络，
输入为规范化节点均值、节点熵、上次位置、已访问、历史访问比例和 log(1+已完成次数)。
STOP 和 choice 仍受上述价值计算约束。这是眼动习惯残差消融；因为实际 fixation
不再完全按规划价值选择，不能称其为规范最优行为模型。

两步实现使用包含/不包含第二个节点的最佳路径价值来合并分支，避免显式展开
14×6×14×6×8 的路径组合；第二个目标与第一个不同，因此其节点 belief 在中心近似下不变，可共享计算。
全部 float64，可微；max 在并列处采用 PyTorch 子梯度。有效 state 按 256 分块。

## 拟合与选择

- 数据：Xixi_mask_bhv-c0.0625_dedup，合法路径 trial，几何为 bhv。
- 相同 session 70/15/15 划分，batch 128，Adam 0.001，最多 1500 epoch，patience 100。
- loss：fixation CE/(batch × 训练集平均次数) + 每 trial 完整停止时间 NLL
  + choice CE/trial + 0.01 gamma。所有参数联合优化。
- 第一轮三个候选 seed 1234，并行 3 个 GPU 进程。若候选通过验证门槛，再做
  seed 2345、3456 的重复验证。基准复用同 seed 的现有 checkpoint，不重调参数。
- 只在验证集选择 epoch/模型。候选必须 TV ≤ 参考模型+0.02，且 fixation、terminal
  STOP、choice 准确率分别不低于参考模型超过 1 个百分点；合格者按验证 NLL 选择。
  没有候选超过基准时保留基准，报告负结果，不通过测试集继续挑参数。
- 固定 checkpoint 哈希后才评估测试集。测试集已被历史实验使用，不宣称全新独立验证。
- 闭环随机模拟重复 10 次，公共随机数 seed 20260930..20260939，上限 30。
  终止时间、注视和选择均由模型生成。确定性模拟另外保存。
- 指标：三类准确率、联合预测损失、次数 TV/均值/尾部/截断、短 trial 终点准确率。
  按真实次数分组只用于事后诊断，不能作为模型或模拟输入。

## 运行

使用包含 PyTorch/CUDA 的 `BayesianBrain` 环境，PYTHONPATH=src:.

```bash
python scripts/descriptive/bayesian_dynamic_decision/optimization/fit.py --variants lookahead1 lookahead2 lookahead2_mlp --seeds 1234 --device cuda --max-workers 3 --output-dir exploration/bayesian_dynamic_decision_planning
python scripts/descriptive/bayesian_dynamic_decision/optimization/analyze.py --variants leaky lookahead1 lookahead2 lookahead2_mlp --reference leaky --subset validation --seed 1234 --output-dir exploration/bayesian_dynamic_decision_planning
python scripts/descriptive/bayesian_dynamic_decision/optimization/summarize.py --variants leaky lookahead1 lookahead2 lookahead2_mlp --reference leaky --accuracy-tolerance .01 --subset validation --seeds 1234 --freeze --output-dir exploration/bayesian_dynamic_decision_planning
```

参考：[Tajima et al., 2016](https://www.nature.com/articles/ncomms12400)，
[Jang et al., 2021](https://elifesciences.org/articles/63436.pdf)。文献提供成本—收益框架的依据，
不证明本任务中的有限前瞻模型必然优于经验读出模型。

实现检查发现去重事件应排除紧邻重复，初始三个尚未完成的拟合已终止并重启。
旧日志保留在 pilot_before_action_mask.log，不作为候选结果；这一修正依据预处理定义，
没有使用测试集结果。训练/验证均确认没有紧邻重复。

为区分机制与动作约束的贡献，另拟合 `leaky_mask` 对照：原固定泄漏模型仅增加紧邻重复
动作 mask，其他网络、loss 和参数设置不变。旧基准 `leaky` 不加 mask。四个候选使用
同一个验证选择规则，均从 seed 1234 开始；符合门槛且优于基准才做两次重复。


## 补充：风险敏感的路径满意化候选

`PathUtilityModel` 在 `utility.py` 中独立实现。它检验较弱的停止机制：某条路径
已经足够好即可停止，不要求后续观察的收益低于成本。对路径计算指数效用下的
确定性等价奖励：

\[
CE_p(b)=-\frac1\rho\log\mathbb E_b[e^{-\rho R_p}]
       =-\frac1\rho\sum_{j\in p}\log\sum_{v=1}^6 b_j(v)e^{-\rho v}.
\]

节点 belief 独立时上式精确，不需要采样。rho=softplus(raw_risk)>0，初值 0.2；
确定奖励时 CE 等于实际奖励，风险参数提高时 CE 不增加。令
U_p=CE_p+beta_p-mean(beta)，stop=sigmoid((max U-aspiration)/tau_stop)，
choice=softmax(U/tau_choice)。共享 aspiration 初值 11，连续联合拟合；正温度初值
分别 0.5 和 1。固定路径偏好中心化。停止不能借助自由的 state-level MLP 改变。

fixation 使用相同的 72→16(tanh)→14 因果特征 MLP，并排除紧邻重复节点。
loss、划分、早停上限、seed 和验证门槛不变。该模型是风险敏感满意化假设，
不是 Bellman 最优停止。其固定 aspiration 对所有路径都很差的任务可能导致
过长探索，因此必须同时检查尾部和截断比例。

三个 GPU 拟合占满时，此轻量候选先在空闲 CPU 上拟合（float64、单线程）；
实测每个完整训练 epoch 约 2.35 秒。设备记录在 checkpoint 中；模拟/评估仍可在
GPU 进行。不通过挑选 CPU/GPU 或训练 seed 的最好结果进行模型选择。


## 训练先验检查及追加的机制检验

仅检查训练集 3357 个 trial 的任务奖励：节点均值为 2.70686（原模型均匀先验
对应 3.5）；三层均值分别为 3.23205、2.73354、2.56222。原模型可能过度乐观地
估计尚未观察的节点。这个检查不使用测试集，也没有按行为正确与否过滤 trial。

增加三个候选：`leaky_prior`（动作约束+原记忆模型）、`lookahead2_prior`
（两步规划+眼动 MLP）、`path_utility_prior`（路径满意化）。仅将 belief 的先验
改为三层各一组六类可学习概率。用训练集各层全部节点的类别频数加 1 伪计数
初始化，再以 softmax 参数化并与全部决策和观测参数联合拟合。不按 trial 自由
拟合先验，不使用测试/验证奖励分布。先验共 18 个 logits，15 个有效自由度。

历史配置仍使用固定六类先验；`initial_prior()` 在回放与模拟中返回同一组当前
先验，并按已知树层级映射到 14 个节点。通过 prior 梯度、checkpoint、prefix
和闭环回放检查。追加候选继续使用 seed 1234、相同训练预算与验证门槛，GPU
三个并行。原计划仅对通过门槛的候选追加两个 seed。首轮 `leaky_prior` 的 NLL 改善而终点
准确率下降，因此在查看本轮测试预测前，追加预先指定的 2345、3456 两个 seed，
检查这一取舍是否稳定。仅放宽重复实验的触发条件，最终仍按三个 seed 的均值
应用原有准确率和 TV 门槛，不选择表现最好的 seed。全部候选及变更都在本轮
查看测试预测之前确定。


## 最后候选：路径注意偏向

在 `path_utility_prior` 上增加两项共享非负注意权重（softplus 参数化，均初值 0.5）：

\[
U_p=CE_p+\beta_p-\bar\beta
+a_v\frac{\sum_{j\in p}\mathbf1[n_j>0]}3
+a_r\mathbf1[s\in p].
\]

前一项表示路径已检查的节点比例，后一项表示当前正在注视这条路径。
仍由 max U 与共享 aspiration 比较来停止，softmax U 选择路径。已检查比例
只计不同节点，再次访问已看过节点不会增加该项；初始中心不属于任何路径。
这些量从历史注视计算，绝不读取真实终点或实际选择。回放和模拟使用同一状态更新。

这是对注意影响价值和路径偏好的有限参数假设，不声称 Bellman 最优或已证明的
生物机制。它保留原眼动 MLP、可学习先验和完整停止时间 likelihood。命名为
`path_attention`，是本轮最后增加的机制候选；之后只允许既定验证、必要重复拟合、
冻结与测试，不基于测试结果修改模型。首轮已发现 `leaky_prior` 的终点准确率下降
1.77 个百分点，未通过首轮 1 个百分点门槛；是否升级将按三个固定 seed 的
验证均值应用相同门槛，不能仅凭 NLL 改善决定。


## 本轮完成结果

9 个新设置共 11 次完整拟合；参考 leaky 的三个既有 checkpoint 保持原样。
验证集只有分层先验候选降低 NLL；三个固定 seed 均值满足原定 1 个百分点
准确率容忍和 TV+0.02 门槛。冻结后测试结果如下（均为三个 seed 均值）：

| 指标 | 原 leaky | leaky + 可学习先验 |
|---|---:|---:|
| 眼动 top1 | 64.35% | 64.47% |
| 终点 STOP top1 | 60.02% | 59.22% |
| 路径 top1 | 57.46% | 57.46% |
| 可比预测损失 | 3.5326 | 3.5208 |
| 次数分布 TV | 0.0609 | 0.0564 |

这是小幅取舍，不是三项准确率同时提升，也未达到终点 80% 的目标。原基准
与候选分别保留。其他规划／满意化候选未进入测试比较，不能以它们的验证失败
否定整个 normative 模型类别。先验候选同时启用去重动作约束；单独动作约束的
首 seed 对照无 NLL 改善，多 seed 完整因子消融未做。

测试仅含三个 session，且此前实验已经查看过同一测试集；本轮未根据新测试结果
修改模型，但结果仍属探索性证据。三个训练 seed 的误差条不是独立数据置信区间。

完整结果、验证候选表、模拟数据和图见
`exploration/bayesian_dynamic_decision_planning/REPORT.md`。
全部 4981 合法任务、fit seed=1234 的描述性模拟 TV 从 0.0341 降至 0.0206，
包括训练任务，不能当作测试泛化结果。原始与处理后的数据未改写。

复现实验（使用安装 PyTorch 的环境）：

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimization/fit.py \
  --variants leaky_mask lookahead1 lookahead2 lookahead2_mlp path_utility \
  leaky_prior lookahead2_prior path_utility_prior path_attention \
  --seeds 1234 --max-workers 3 --device cuda \
  --output-dir exploration/bayesian_dynamic_decision_planning
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/optimization/fit.py \
  --variants leaky_prior --seeds 2345 3456 --max-workers 2 --device cuda \
  --output-dir exploration/bayesian_dynamic_decision_planning
```

脚本已有结果时直接读取，不覆盖 checkpoint。本轮轻量 `path_utility` 在 CPU 完成，
复现时若更换设备需把这种差异记录在结果中。正式三 seed 比较的 checkpoint 副本、
验证选择和测试统计位于 `robustness/`；使用 `analyze.py`、`summarize.py --freeze`
和 `simulate_selected.py` 分别评估、在验证集冻结及生成全任务模拟。
