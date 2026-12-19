# 没有停止损失时，注视策略能否预测停止？

在四个 Mask 条件中，只用注视和选择训练的模型也能预测猴子何时停止。两只猴子的策略加权节点不确定性越高，控制其他变量后的停止倾向越低。No mask 未显示稳定的额外预测增益。限定为已找到高价值、低熵路径后，只有 Yaya 的分箱结果显示清楚的梯度。

[实验设计](../../../../../docs/methods.md#no-stop) · [迁移检验](../../../../../docs/methods.md#transfer) · [直接排序](../../../../../figures/analysis/stop_without_stop_loss/a_direct.png) · [增量预测](../../../../../figures/analysis/stop_without_stop_loss/b_increment.png) · [高价值路径](../../../../../figures/analysis/stop_without_stop_loss/c_high_value.png)

## 如何解读

**第一阶段**从新的初始化开始训练 Belief Search 的期望更新、注视和三层选择权重。模型没有停止参数。训练目标为每次注视的负对数似然与每个试次的选择负对数似然之和。每只猴子的 No mask、c = 1、其余三个对比度各一份拟合，低对比度内部等权。固定第 1,000 轮，没有按停止表现选择参数。

**第二阶段**冻结权重，按真实注视前缀计算 14 个候选节点的下一眼策略。对每个已注视至少一次的决策点，计算

\[
U_t=\sum_{j=1}^{14}\pi_t(j) H_{t,j},\qquad
H_{t,j}=-\sum_{r=1}^{6}b_{t,j}(r)\log b_{t,j}(r)/\log 6.
\]

包括最后一眼后的假想继续策略。每次仅使用当前及之前的注视。直接排序用负的 U，不估计停止参数。增量检验单独在训练集上估计停止回归，不向第一阶段传递梯度。

主种子为 1234。5,116 个 Mask 验证试次中，4 个零注视试次仅参加选择评估。停止分析共含 5,112 个试次、41,619 个决策点。No mask 另有 3,720 个非零注视验证试次。全部统计限于原训练集与验证集。

## 1. 直接排序

| 验证条件 | Xixi ROC-AUC | Xixi I/D AUC | Yaya ROC-AUC | Yaya I/D AUC |
|---|---:|---:|---:|---:|
| No mask | 0.820 | 0.575 | 0.817 | 0.505 |
| 1 | 0.843 | 0.639 | 0.898 | 0.659 |
| 0.25 | 0.847 | 0.665 | 0.876 | 0.712 |
| 0.125 | 0.865 | 0.727 | 0.884 | 0.718 |
| 0.0625 | 0.864 | 0.725 | 0.894 | 0.755 |
| 四个 Mask 合并 | 0.855 | 0.691 | 0.888 | 0.709 |

合并时只在同一对比度内比较。I/D AUC 还要求注视次数相同，按可比样本对数加权，平局计半。Xixi 的 Mask I/D AUC 95% 区间为 [0.680, 0.702]，Yaya 为 [0.690, 0.728]。No mask 在相同步数下，Xixi 的 I/D AUC 为 0.575，Yaya 接近 0.5。

## 2. 增量预测

基准回归包括图 5 补充分析中的 14 组控制变量，覆盖进度、注视历史、价值和其他确定性信号。所有连续信念特征按训练集标准化。添加 U 后重新估计全部回归系数。验证时以每个试次全部继续与停止事件的 NLL 求和，再取试次均值。正的差值表示加入 U 后误差降低。

| 个体 | β_U | 基准 NLL | 加入 U | 改善及 97.5% 配对区间 | 相对下降 |
|---|---:|---:|---:|---:|---:|
| Xixi | −0.456 | 1.5095 | 1.4800 | 0.0296 [0.0223, 0.0371] | 1.96% |
| Yaya | −0.657 | 1.6725 | 1.6042 | 0.0683 [0.0524, 0.0833] | 4.08% |

- 进一步控制同条件、同当前位置的训练平均注视策略加权熵后，加入动态 U 仍使 NLL 下降。Xixi 下降 0.0184 [0.0107, 0.0267]，Yaya 下降 0.0351 [0.0214, 0.0484]。区间均为 97.5%。
- 用原三阶段模型的信念和策略重复图 5 补充回归，得到原有的 5.36% 和 13.81%。两种训练的信念、策略和选轮规则均有差异，不能把差值直接解释为 STOP 监督的因果效应。
- No mask 的增益为 Xixi 0.0006 [−0.0019, 0.0032] 和 Yaya 0.0055 [−0.0013, 0.0122]。两只猴子均按场次重采样。

Mask 按 Xixi 19 个、Yaya 24 个场次做 10,000 次配对重采样。97.5% 区间用于两只猴子的两个主要比较。其他区间默认为 95%，条件于已拟合模型。验证划分按试次进行，场次可能同时出现在训练和验证中。

## 3. 找到好路径之后

要求当前最高期望路径价值至少为 11.5、该路径归一化熵不超过 0.5。按对比度、精确注视步数和价值档匹配，只保留三档 U 均有支持的层。按保留决策点在各层的占比标准化。使用 10,000 次场次级正指数权重重采样估计区间。

| 个体 | 匹配后 / 符合条件的决策点 | U < 0.4 | 0.4 ≤ U < 0.6 | U ≥ 0.6 | 低减高，百分点及 95% 区间 |
|---|---:|---:|---:|---:|---:|
| Xixi | 918 / 2,009 | 37.1% | 28.8% | 33.0% | 4.1 [−2.3, 10.2] |
| Yaya | 2,581 / 3,987 | 38.0% | 26.2% | 16.2% | 21.8 [15.9, 28.0] |

图中两条线均来自猴子的真实停止行为，各自用对应拟合定义合格决策点和 U。进一步限定为两种拟合共同合格、按两套价值档交叉匹配，Xixi 的差为 3.8 个百分点 [−3.9, 10.5]，Yaya 为 23.5 个百分点 [17.1, 29.8]。两只猴子的区间分别估计，未进行个体间差异检验。

## 4. 第一阶段与原模型的对照

为排除选轮差异，下面比较两套模型各自第 1,000 轮的验证 NLL，按条件等权。每个格内依次为去掉 STOP 损失、原三阶段训练。两个数越小表示预测越好。

| 个体 | 条件 | 每眼注视 NLL | 每试次选择 NLL |
|---|---|---:|---:|
| Xixi | No mask | 0.854 / 0.923 | 0.609 / 0.611 |
| Xixi | c = 1 | 1.033 / 1.150 | 1.104 / 1.106 |
| Xixi | 低对比度 | 0.987 / 1.070 | 1.206 / 1.221 |
| Yaya | No mask | 1.407 / 1.514 | 0.770 / 0.767 |
| Yaya | c = 1 | 1.319 / 1.465 | 1.184 / 1.191 |
| Yaya | 低对比度 | 1.147 / 1.299 | 1.319 / 1.367 |

去掉 STOP 后，六组注视 NLL 均下降。四组 Mask 和 Xixi No mask 的选择 NLL 也下降，Yaya No mask 的选择 NLL 略有上升。主种子末轮的两项 NLL 之和与历史最低值相差最多 0.0051。Yaya No mask 的保持率达到上限 1，不能据此推断其记忆完全无损。

## 5. 初始化稳健性

保持划分不变，另用 1235、1236 各重拟合四组 Mask。每组拟合 1,000 轮，连同 No mask 共 14 份。下表报告三个种子的范围。

| 个体 | I/D AUC | 每试次 NLL 改善 | 额外控制静态策略后的改善 | 高价值子集低减高，百分点 |
|---|---:|---:|---:|---:|
| Xixi | 0.690–0.691 | 0.0292–0.0296 | 0.0183–0.0185 | 2.7–4.1 |
| Yaya | 0.708–0.709 | 0.0679–0.0684 | 0.0343–0.0351 | 21.4–21.8 |

每次复核与主种子在验证决策点上的 U 秩相关均超过 0.999。两个个体的主检验在三个种子中方向一致，97.5% 配对区间均高于零。高价值子集的低减高 95% 区间在 Xixi 均跨零，在 Yaya 均为正。重复种子使用同一批行为数据，不能增加独立样本数。

## 6. 四个 Mask 条件的 15 组 CPD

[无 STOP 监督的结果](../../../../../figures/analysis/stop_without_stop_loss/d_cpd.png) · [与原模型比较](../../../../../figures/analysis/stop_without_stop_loss/d_cpd_comparison.png) · [三个随机种子的统计表](../../../../../data/analysis/stop_without_stop_loss/cpd_15.csv)

冻结特征后，复用图 5 补充回归，按个体在训练集上分别拟合完整回归及 15 个各删一组变量的回归。所有回归均学习真实停止标签。CPD 衡量加入这一组变量时验证 NLL 相对减少的百分比。为匹配原图，采用 5,000 次场次配对重采样，95% 区间为逐项区间，未对 15 组做多重比较校正。代码采用确定性 1−U，其标准化只改变回归系数符号，CPD 与使用 U 一致。

| 个体与训练方式 | 当前注视节点 | 策略加权节点不确定性 | 对比度 × 注视次数 |
|---|---:|---:|---:|
| Xixi 无 STOP 损失 | 7.39% | 1.96% | 1.13% |
| Xixi 三阶段 | 1.23% | 5.36% | 1.27% |
| Yaya 无 STOP 损失 | 19.09% | 4.08% | 2.29% |
| Yaya 三阶段 | 2.05% | 13.81% | 0.87% |

无 STOP 损失时，两只猴子的三个种子均呈现表头的排名。当前位置由 13 个指示变量共同表示，U 是单个连续变量。各组 CPD 取决于其他变量已经包含的信息，不能相加或直接当作认知权重。两种训练改变了策略和信念，尚无法据此区分位置偏好和模型学到的停止信号。

## 7. 时间与当前位置的交互

[严格匹配](../../../../../data/analysis/stop_without_stop_loss/matched_time_node.csv) · [回归比较](../../../../../data/analysis/stop_without_stop_loss/time_node_regression.csv)

在同一猴子的验证集内，精确匹配对比度、注视步数、当前节点，再比较停止与继续。使用 −U 的配对 AUC 为 Xixi 0.637 [0.617, 0.657]、Yaya 0.693 [0.673, 0.713]。各有 103,986 和 64,291 个可比对，覆盖 2,832/2,882 和 2,153/2,230 个停止事件。按场次重采样 10,000 次，区间为 95%。三个随机种子结论一致。

主种子的回归对照保留原有对比度与步数基线（第 15 步起合并）和节点主效应，另加精确步数与 14 个节点的分类交互。加入交互项本身的验证增益区间跨零。在原 14 组控制变量及此交互项上再加 U，Xixi 和 Yaya 的验证 NLL 每试次分别下降 0.0303 和 0.0635。再加对比度与步数、节点的三重交互后，U 的增益仍为正。此为探索性验证，时间指注视序号，未检验实际经过的毫秒数。

## 8. 复现

从仓库根目录使用 BayesianBrain 环境运行。拟合脚本最多并行三个进程，完整结果经核验后跳过，未完成的任务从同设备检查点继续。在对应种子目录创建 STOP 文件可在本轮结束时暂停，继续前移除该文件。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m unittest tests.training.test_no_stop_experiment
python scripts/fit/step5_fit_belief_without_stop.py --batch primary
python scripts/fit/step5_fit_belief_without_stop.py --batch replicate
for seed in 1234 1235 1236; do
    python -m scripts.analysis.figure5.supp.without_stop_loss.replay --seed "$seed"
    python -m scripts.analysis.figure5.supp.without_stop_loss.analyze --seed "$seed"
done
python -m scripts.analysis.figure5.supp.without_stop_loss.audit
python -m scripts.analysis.figure5.supp.without_stop_loss.cpd
python -m scripts.analysis.figure5.supp.without_stop_loss.position
python -m scripts.analysis.figure5.supp.without_stop_loss.time_position
python -m scripts.analysis.figure5.supp.stop_transfer

# 以下只读取已经生成的统计表
python -m scripts.plot.figure5.supp.without_stop_loss.diagnostics
python -m scripts.plot.figure5.supp.without_stop_loss.cpd
python -m scripts.plot.figure5.supp.without_stop_loss.position
python -m scripts.plot.figure5.supp.stop_transfer
```

[第 5 步](../../../../../scripts/fit/step5_fit_belief_without_stop.py)调用[无 STOP 训练模块](../../../../../src/uncertainty/training/belief_without_stop.py)，使用 `--verify-only` 可只读核查全部 14 份拟合。复用核心模型计算与图 5 的特征定义。正式拟合只用于回放时核对划分、报告差异与复现原回归。正式图、幻灯和权重均不改写。

- [新权重和训练轨迹](../../../../../data/fits/belief_search_no_stop/)按拟合组与随机种子保存。
- [验证表](../../../../../data/analysis/stop_without_stop_loss/seed_1234/validation.csv)包含逐条件准确率、观测参数和训练诊断。带 group 的损失是对应拟合组的等权汇总，在各条件行重复。
- [排序](../../../../../data/analysis/stop_without_stop_loss/seed_1234/ranking.csv)、[回归](../../../../../data/analysis/stop_without_stop_loss/seed_1234/regression.csv)、[高价值路径](../../../../../data/analysis/stop_without_stop_loss/seed_1234/high_value.csv)、[种子对照](../../../../../data/analysis/stop_without_stop_loss/robustness.csv)保留完整精度。每个种子另存决策点、变量诊断、回归系数及逐试次损失。
- 验证集已参与假设形成。第一阶段用序列边界处理填充和定位最终选择，故仍有隐含的时间信息。此实验检验去掉显式停止监督后的预测能力，不能推断因果关系或独立新场次泛化。未读取 TEST。
