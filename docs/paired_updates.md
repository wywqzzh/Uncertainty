# 采样更新和期望更新的配对实验

比较同一眼动、停止和选择策略下两种贝叶斯更新方法。Xixi 使用 Xixi5 和 BHV，Yaya 使用 Yaya20 和 MVB。每只猴子的 No mask、contrast 1 分别拟合，0.25、0.125、0.0625 一起拟合。每个设置在每只猴子上保存三份权重。模型 7–16 共 60 份。使用统一任务配置与固定的训练、验证划分，从相同随机初值训练，模型之间不需要先拟合其他条件或其他模型。

## 按编号运行

[实验表](../configs/experiments/registry.yaml)定义编号、选择读出、更新方式、损失权重和结果目录。`--model-id` 与原来的手工配置参数互斥。模型 7 为期望更新加双倍终点权重。模型 8–10、11–13、14–16 依次为双倍权重采样、等权采样、等权期望，每组三个编号分别使用路径、深度、节点读出。

```bash
export PYTHONPATH=src:.
# 小批量运行，临时权重不保存
python scripts/fit.py --model-id 13 --monkey xixi --group low --device cuda --smoke-test
# 只读核对已有权重、配置、训练与验证 ID、缓存指标
python scripts/verify.py --model-id 13 16
# 原设备重新生成验证预测和模拟，在内存中逐项比对
python scripts/verify.py --model-id 13 16 --replay
```

正式训练可用 `python scripts/run.py --model-id 13` 调度六份拟合，最多三个进程。已有完整拟合先检查设置再跳过。新实验使用新的 `--output` 目录。新训练的默认目录见 [结果目录](../data/fits/README.md)。以下参数图和对比命令仍以已有归档为输入。

[配置](../src/uncertainty/experiments/paired.py)生成初值和独立于历史权重的划分。[训练](../src/uncertainty/training/cuda_graph.py)管理 CUDA 图、批次容量、优化器与随机流恢复。[验证](../src/uncertainty/evaluation/validation.py)过滤感知历史、计算分数并核查缓存。[检查入口](../scripts/verify.py)不调用优化器，完整回放需要与保存结果一致的随机数生成设备和数值环境。它会逐项对比预测、有效样本数和每次模拟的注视序列、长度、选择与截断标记。

## 观测和记忆

每个节点的信念为 6 类分布。中心观察后的状态记作 t=0，之后每次有效注视递增 1。有效位置为 1 到 14。初始均匀分布为 U，记忆保持率为 r，更新前先取 b⁻ = r b + (1−r) U。D 为任务几何中的最远距离。给定真实节点值 v，观测到 o 的概率为

\[
 w_c(d)=(1-d/D)^{\gamma_c},\qquad Q_c(o\mid v,d)=(1-w_c)/6+w_c\mathbf1[o=v].
\]

全部条件固定 q_near=1、a_far=0。最远距离的正确概率为 1/6。图中 q(1) 表示相距一条树边时观测正确的概率。对每个可能的 o，后验为
\(b^o(v)\propto b^-(v)Q_c(o\mid v,d)\)。

- **采样更新**。训练时每个 trial 使用 8 条独立的感知历史。每条历史在每一眼对每个节点抽取一个 o，继承本条历史的后验。每个 epoch 重新抽样。离散抽样的梯度使用得分函数估计和排除本条历史的基线。
- **期望更新**。每一步对六个后验按 \(Q_c(o\mid v_{true},d)\) 加权得到一个后验向量，传给下一步。先平均后验，再计算熵。该方法不对随机历史的行为概率取平均。

## 共同的决策读出

节点和路径熵分别除以 log(6) 和 log(16)。路径分布由同一路径三个节点的分布卷积得到。注视策略为 14 个节点均值 (μ−3.5)/2.5、14 个节点熵、15 维当前位置 one-hot 输入的无偏置线性层和 softmax。路径选择 logits 为 α(μ_path−10.5)/7.5 − λH_path，α、λ 为正。停止概率为

\[
 h_t=\sigma\left(b_c+\eta_{N,c}\left[\sum_j\pi_t(j)(1-H_{t,j})-.5\right]
 +\eta_{P,c}\left[1-\min_p H_{t,p}-.5\right]+\beta_c t\right).
\]

π 为预测的注视策略。两项确定性系数为正，时间斜率 β 下限为 0.000001。三个低 contrast 各自使用一套 γ 和四项 STOP 参数，记忆、眼动和选择参数共享。独立组 610 个参数，联合组 620 个。

## 拟合和验证

每条历史的初始权重相同。每一步先混合停止概率。若行为为继续，则按各历史的继续概率更新权重，再混合注视概率，并按实际注视的概率推进权重。终点先按停止概率更新权重，再混合路径概率。以下 h、π、P 均为如此得到的条件概率。对长度 T、选择 y 的 trial，训练损失为

\[
 -\sum_{t<T}\left[\log(1-h_t)+\log\pi_t(i_{t+1})/\bar T_{train,c}\right]
 -2\log h_T-2\log P(y\mid\mathrm{STOP},T).
\]

零次注视只计终点两项。忽略 padding。每个条件每步 128 条，条件等权，按最大训练集计算每轮步数。Adam 学习率 0.001，梯度范数上限 5，seed 1234，训练 1000 轮。第 1 轮、之后每 5 轮以注视 NLL/事件、停止时刻 NLL/trial 和选择 NLL/trial 的和选最小值，条件等权。采样模型选轮使用固定 64 条历史，最终验证使用两个独立随机种子各 1024 条历史，合并后再条件化。两次评估的分数可能有差异。

闭环模拟只提供每个验证 trial 的奖励布局。每个布局模拟 128 次，每次按模型生成一条历史，先判断停止，再决定下一眼或选择路径。到第 30 次注视仍未停止时标为截断，计数为 30。注视次数分布的总变差距离为真实与模拟各次数概率之差的绝对值之和的一半。均值汇总对五个条件等权。

## 运行

在项目根目录启用 BayesianBrain 环境。拟合队列并行上限为 3，跳过已完成的相同配置，自动从 progress.pt 恢复。断点含模型、优化器、训练批次和感知抽样随机数状态。报告在全部拟合完成后运行。

```bash
export PYTHONPATH=src:.
python -m unittest tests.models.test_paired
python -m uncertainty.training.paired --method sampled --monkey xixi --group low --smoke-test
python -m uncertainty.training.paired --method expected --monkey xixi --group low --smoke-test
python -m analysis.comparison.paired --device cpu --smoke-test
python -m uncertainty.experiments.queue --epochs 1000
python -m analysis.comparison.paired --device cuda
```

原实验归档位于 `exploration/paired_belief_updates/{expected,sampled}/{xixi,yaya}/{no_mask,c1,low}`。fit.joblib 保存验证选中权重和训练历史，last.pt 保存最后一轮完整状态，validation 子目录保存条件预测和模拟。summary 目录汇总逐条件指标、等权均值、历史及图片。

采样模型的 terminal_ess 为给定历史和终点 STOP 后、看实际 choice 之前的有效历史数，按 1/Σw² 计算。表中报告第 10 百分位和中位数，上限 2048。期望模型不适用。收敛图下排圆点对应选中的验证轮数。

## 参数图

运行 `python -m analysis.parameters.paired`，从 12 份 fit.joblib 读取验证集选中轮次的权重。三个文件均有 PNG 和 PDF，上排期望更新，下排采样更新。

- `parameters_fixation` 展示 43 行输入、14 列下一注视目标的原始系数。输入依次为 14 个节点均值、14 个节点熵、中心和 14 个节点的位置指示变量。共用以零为中心的 asinh 色标，正红负蓝。每幅下方标记保持率和衰减参数，低 contrast 的 γ 顺序为 0.25、0.125、0.0625。
- `parameters_stop` 展示每个条件的偏置、策略加权节点确定性、路径最大确定性和注视次数系数。
- `parameters_choice` 展示归一化路径均值系数和带负号的路径熵系数。低 contrast 共用一组选择权重。

## K=8 选择权重比较

保留原始路径均值与路径熵版本 `sampled`。新增 `sampled_depth` 和 `sampled_node`。两者用节点的归一化价值与节点熵计算每条历史的路径分数，再对八条路径取 softmax。

\[
S_p=\sum_{j\in p}\left[\alpha_{g(j)}(\mu_j-3.5)/2.5-\lambda_{g(j)}H_j\right].
\]

按深度共享时 g(j) 为节点所在的层，共 6 个正参数。按位置学习时 g(j) 为节点编号，共 28 个正参数。每个系数沿用原路径读出随机初始化值的三分之一，因此两种新读出的初始分数一致。原模型的路径熵与节点熵的平均值有区别。其余模块、初始化、划分、采样随机种子、优化和验证均沿用上面的设置。所有参数联合训练，每份 1000 轮。

```bash
export PYTHONPATH=src:.
python -m uncertainty.experiments.queue --sampled-choices --epochs 1000
python -m analysis.comparison.compare_choices --device cuda
```

结果位于 `exploration/paired_belief_updates/choice_comparison`。按条件等权汇总到 overall、subjects、groups，逐条件结果见 validation，逐拟合的带符号选择权重见 weights。score 沿用选轮时的综合评分，full_trial_nll 对每个 trial 的所有注视、停止和选择 NLL 求和后平均。模拟 TV 使用每个验证布局 128 次抽样，原路径模型只读取已有模拟。所有结果限验证集。

## 固定其他模块的 STOP 筛选

使用两种更新各自的验证选中权重，固定观测、记忆、眼动和选择。每只猴子的每个条件都独立估计 STOP。N1、N2、N3 对节点确定性 1−H 分别取平均、最大值、预测注视概率加权平均。P1、P2、P3 对路径确定性分别取平均、最大值、预测选择概率加权平均。两类策略均来自同一条历史，未使用真实下一注视或真实路径选择。所有子集含截距与正的注视次数系数，确定性减 0.5 后乘以非负系数。每次注视后 N2 恒为 1，因而只在初始状态提供额外变化。

每个条件遍历全部 64 个子集，L-BFGS-B 在训练集上最小化停止损失。仅计继续与终点事件，主分析终点权重 2，复核权重 1。采样模型固定一批训练随机数，每个 trial 8 条感知历史，各候选共用。各历史权重随过去的继续概率与实际注视的概率更新。验证使用原有 2048 条历史和无权重的停止时刻 NLL，每 trial 求和后平均。Original 为冻结前的联合模型，N3+P2 为同一公式单独重估 STOP。主分析每个验证布局闭环模拟 128 次，候选共享感知和动作随机数，在各自首次停止处截断。上限为 30，另记超限率。

```bash
export PYTHONPATH=src:.
python -m unittest tests.evaluation.test_static_stop
python -m analysis.behavior.static_stop --smoke-test
python -m analysis.behavior.static_stop
python -m analysis.behavior.static_stop --terminal-weight 1
python -m analysis.behavior.static_stop_report
```

输出位于 `exploration/paired_belief_updates/static_stop`。conditions 和 unweighted 保存逐条件拟合与逐 trial 验证损失。运行时跳过已有 CSV 的条件。summary.csv 为十个条件等权均值，by_condition.csv 含逐条件系数与模拟指标。all_subsets 横向偏移仅用于区分点，single_and_pair 的对角线为单项，非对角线为双项。paired_intervals 对每个条件按 trial 配对重采样 3000 次，汇总 NLL 差的 95% 百分位区间，仅描述给定参数下的验证样本波动。unweighted_summary 中 AIC、BIC 用未加权的训练停止似然、名义 STOP 参数量及各条件训练 trial 数计算，再对条件求和。未考虑约束边界、历史抽样、前置联合选模和多重筛选，作为描述性指标。验证集已用于原模型选轮，试验无法证明行为因果性或独立泛化。未使用 TEST。

## K=8 三种选择读出的等权复核

`run --unit-weights` 将终点 STOP 和选择的权重同时改为 1，保留每步继续权重 1 及原有的注视归一化。对条件 c 内的一个 trial，令 h、π、P 分别为按过去事件过滤各链后得到的停止、下一注视和终点选择概率。单 trial 的损失为

\[
-\frac{1}{\bar T_{\mathrm{train},c}}\sum_{t<T}\log\pi_t(i_{t+1})
-\sum_{t<T}\log(1-h_t)-\log h_T-\log P_T(y).
\]

先对 batch 求均值，再对条件等权平均。只改变训练目标中的这两个系数，保留每个条件的时间项、三个低 contrast 联合拟合及同一初值、划分、抽样种子和选轮方法。没有人为平衡继续与停止的数量。原训练入口仍保留两项权重 2。两组训练损失数值不能直接比较，验证评分用同一公式。

等权 CUDA Graph 训练和选轮用 Triton 加速双精度递推和离散卷积，反向传播对共享节点累加各路径梯度。可在单次 fit 使用 `--reference-kernels` 强制原 PyTorch 实现。最终验证及闭环模拟均使用原 PyTorch。每个验证布局重复模拟 128 次。新旧结果保存在独立根目录。

```bash
export PYTHONPATH=src:.
root=exploration/paired_belief_updates_unit
python -m unittest tests.models.test_paired
python -m uncertainty.training.paired --unit-weights --method sampled --choice node --monkey xixi --group low --device cuda --smoke-test
python -m uncertainty.experiments.queue --unit-weights --epochs 1000
python -m analysis.comparison.compare_choices --output "$root"
python -m analysis.parameters.sampled_choices --output "$root"
```

运行 `python -m analysis.comparison.compare_weights` 核对新旧 18 对初值、划分、训练配置、随机种子。输出位于新目录的 choice_comparison。loss_comparison.csv 汇总各条件等权均值，change_unit_minus_double.csv 为新减旧，timing.csv 记录训练及选轮耗时。node_vs_model6 对比两套 14 节点采样模型和原 14 节点期望更新模型，node_counts 的显示尾箱包含 20 次及以上，TV 计算仍保留完整离散分布。

## 等权期望更新与 K=8 配对比较

模型 14、15、16 分别对应等权 K=8 模型 11、12、13 的路径均值−熵、三层、14 节点选择结构。沿用相同随机初值、注视读出、记忆、条件专属 STOP 和观测参数设置。只将感知历史的抽样和过滤替换为上文的逐步期望更新。每眼对六个观测的后验按观测概率求平均，再计算均值和熵。期望更新不需要抽样链或估计抽样分布的梯度。拟合和选轮使用双精度 CUDA 加速，最终验证回到 PyTorch 实现。模拟时仍随机生成注视、停止和路径，使用同一批验证任务及 128 次重复。

```bash
export PYTHONPATH=src:.
python -m uncertainty.experiments.queue --expected-unit
python -m analysis.comparison.compare_choices --expected-unit
python -m analysis.parameters.sampled_choices --expected-unit
python -m analysis.comparison.compare_updates
```

输出根目录为 `exploration/paired_belief_updates_expected_unit`。在 choice_comparison 下查看 update_comparison.csv 以及按条件统计的 expected_minus_sampled.csv。综合评分对三项 NLL 求和，其中注视按事件，停止时刻及选择按 trial 计。每个条件等权。
