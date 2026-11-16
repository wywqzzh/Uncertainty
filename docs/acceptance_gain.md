# 路径可接受度、探索收益与均值−路径熵选择

## 保留的设置

`AcceptanceGainModel`是简洁的贝叶斯决策模型，不是DDM。保留共享可学习
奖励阈值A、共享可学习平滑参数delta和局部确认项；探索43→14线性。
Non-DDM基准和F8-8 DDM不受此清理影响。旧固定delta、时间进程、确认差值及旧探针已删除。

### Belief与观测

节点价值为1..6，14个独立分类belief。中心观察后的状态为b0。
每次更新前先遗忘：

\[
b^-_{t,j}=r b_{t-1,j}+(1-r)b_{prior},\qquad b_{prior}(v)=1/6.
\]

沿用原观测核，对观测条件后验加权得到bt；实际更新包含周边视觉。
q_near和a_far共享，各条件gamma独立，r共享。模型用原任务的真实BHV几何。
探索输入为14均值、14归一化熵、15维上一位置one-hot；softmax(Wx+b)给出14节点策略pi。

### 路径可接受度和choice

对路径的三个节点分类分布精确卷积，得到16类总奖励R=3..18的PMF Dtp：

\[
u(R)=\sigma((R-A)/\delta),\quad q_{tp}=\sum_R D_{tp}(R)u(R),\quad
 a_{tp}=\log q_{tp}-\log\bar q_{tp}.
\]

补数单独计算bar(q)=sum D sigma((A-R)/delta)，避免1-q的浮点消减误差。
A=3+15 sigmoid(raw_A)，delta=.05+softplus(raw_delta)，二者联合学习。
q是软奖励标准下的期望效用，不是路径获胜概率；八条路径q之和无需为1。

\[
P(p\mid stop,t)=\operatorname{softmax}(a_t/\tau_c)_p,\qquad \tau_c>0.
\]

### 探索收益与STOP

规划先对bt执行一次遗忘。假想观测概率从该belief和中心观测核计算，
枚举14个候选节点×6个观测；每次仅更新假想中心节点，不读取真实隐藏奖励。

\[
G_{t,j}=\sum_o P(o\mid b^-_t,j)\max_p q_p(b_t^{j,o})-\max_p q_{tp},\qquad
G_t=\sum_j\pi_{t,j}G_{t,j}.
\]

G考虑遗忘后可能为负；实现不做截零。
令H为节点归一化熵、C=1-min_j H_j：

\[
z_t=b_c+\alpha\max_p a_{tp}-\beta G_t+\eta(C_t-.5),\quad
h_t=\sigma(z_t),\quad P(continue)=1-h_t.
\]

alpha、beta、eta通过exp为正；C衡量最确定节点，不是完整路径的确定性。
C-.5只是中心化，等价未中心化偏置b=b_c-.5eta。没有显式时间项、STOP网络或扩散噪声。
联合停止并选择p的概率为h_t softmax(a_t/tau_c)_p，八个联合概率加continue恰为1。

### 联合拟合与损失

Xixi五条件：Xixi5_dedup（未遮罩）、c1、c.25、c.125、c.0625。
默认共享A/delta/决策参数/保持率/q_near/a_far，仅五个gamma独立，共631参数。
每个Adam更新等权汇总各条件128个TRAIN trial；每个条件使用自己TRAIN平均次数归一化。

\[
L_c=\frac{CE_{fix,c}}{M_c\bar T_{train,c}}
-\frac1{M_c}\sum_i\left[\sum_{t<T_i}\log(1-h_{it})+\log h_{iT_i}
+\log P(y_i\mid stop,T_i)\right],\quad
L=\frac15\sum_c L_c+.01\operatorname{mean}(\gamma_c).
\]

padding不参与；零注视trial只包含STOP和choice。训练用真实注视历史，模拟闭环采样
STOP、fixation及choice。最长30眼，截断单独标记。模拟使用相同合法验证任务，
seed1234/1235/1236；三seed不是独立任务。分布阴影显示seed范围，不是trial置信区间。

## 保留结果

结果目录：`exploration/bayesian_dynamic_decision_acceptance_gain/xixi_bhv/forgetting/`。
`joint_seed-1234.joblib`为验证最佳参数（500轮）；`training_state.pt`为最后训练状态，
包含Adam和RNG；`validation/`含回放、指标、图及`simulation/<dataset>/`的三seed结果。
清理仅搬迁；checkpoint、训练状态、原回放和模拟保持原字节，schema仍为
`bayesian-dynamic-decision-acceptance-gain-refinement-v1`。

五条件等权验证：注视59.82%，整体STOP88.90%，终点STOP57.35%，choice52.17%，
预测NLL4.20096。A4.01424，delta.85902，r.99948；次数Wasserstein三seed条件均值.28897，
无截断。最佳epoch500，达到500上限而非自然收敛。TEST未评估，不作为最终测试结论。

训练seed1234，原70/15/15 trial划分，lr.001，batch128/条件，patience100，
验证每5轮，梯度裁剪5，float64。验证选模为五条件预测NLL等权均值，不含正则。

## 条件阈值设置

用户授权在保留模型上学习五个A_c，同时继续学习一个共享delta，只多4参数，共635。
同一条件A_c同时用于当前路径效用与假想收益。没有按真实choice、trial长度或未来信息选择A。
从头拟合1000轮上限，patience100，其余设置不变；结果独立保存到
`exploration/bayesian_dynamic_decision_acceptance_gain_condition_threshold/`。
共享A的500轮结果保留。两者训练预算不同，最终比较需注明，另比较条件A第500轮验证指标。
验证独立NumPy检查通过后生成三seed配对模拟，不打开TEST。

### 条件阈值结果（2026-11-15）

完成1000轮，61.67分钟，最佳995；达到上限而非自然早停。五条件全验证NumPy审查通过，
最大概率误差1.41e-14，TEST未打开。635参数对631参数，三seed任务相同且均无截断。

| 指标（五条件等权） | 共享A，500轮 | 条件A，1000轮、最佳995 |
|---|---:|---:|
| 注视Top1 | 59.82% | 59.97% |
| 整体STOP | 88.90% | 88.41% |
| 终点STOP | 57.35% | 56.21% |
| choice Top1 | 52.17% | 53.35% |
| 总预测NLL | 4.20096 | 4.16586 |
| STOP NLL/trial | 1.79494 | 1.79616 |
| 次数Wasserstein，三seed条件均值 | .28897 | .26473 |
| 次数分布total variation | .09923 | .09973 |

相同500轮时，条件A的NLL4.19634、choice52.74%、终点57.50%、注视59.67%；
同预算差异较小，不能把1000轮与500轮的全部差异归因于条件阈值。
条件A的最终choice在五个条件均略高，其中未遮罩提升最多（78.79%到81.92%）。
终点STOP的退步主要在c1和c.25；STOP NLL没有改善。
次数W四条件改善、c1退步，故不宣称全面更好，也不自动替换共享A结果。

A_c按未遮罩、1、.25、.125、.0625依次为5.71271、3.81009、3.63319、3.12881、3.32499；
共享delta=.83590，r=.99975，q_near=.88546。部分A接近奖励下界3，不将这些值直接等同
于已证实的心理期望奖励。参数只来自一次训练seed及反复使用的验证集。

新目录comparison/包含validation_metrics.csv、budget_comparison.csv、fitted_parameters.csv、
simulation_counts.csv和三张综合图；每条件诊断图位于xixi_bhv/forgetting/validation/figs/。
共享结果、Adam/RNG、原回放及固定seed模拟清理前后精确一致；2016份原Non-DDM/DDM结果
hash不变，23项简化模型测试、49项race测试、16项基准测试通过。

## 运行

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --device cuda --max-epochs 500
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --condition-threshold --device cuda --max-epochs 1000
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/analyze.py --validation-only --device cuda --output exploration/bayesian_dynamic_decision_acceptance_gain_condition_threshold
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py --condition-threshold --device cuda --smoke-test
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_acceptance_gain*.py'
```

已有正式结果禁止默认覆盖；续训显式--resume并恢复模型/Adam/RNG。
`validation_simulation.py --checkpoints ... --output ... --labels ...`比较冻结结果并复用匹配模拟缓存。
`chosen_reward.py`只做真实奖励描述统计，不用它选参数。只有未来明确需要终版测试时才调用
`analyze.py`非validation模式，它先检查概率数值正确性，再评估TEST。

## 均值−路径熵选择模型

保留 `choice_mode=acceptance` 与 `choice_mode=mean_entropy` 两种选择规则。
原可接受度模型保留共享A与条件A两份结果；均值−路径熵采用条件A、共享delta。
其他选择与STOP尝试、冻结belief读出诊断及专用脚本已清理。
清理后42项相关测试通过；2638份保留文件hash不变，三份checkpoint各五条件回放
完全一致，256个GPU模拟trial也精确复现原有注视、停止和choice。未重拟合或打开TEST。

从同一份精确路径奖励分布计算：

\[
\mu_{t,p}=\sum_{r=3}^{18}rD_{t,p}(r),\qquad
H_{t,p}=-\frac{\sum_{r=3}^{18}D_{t,p}(r)\log D_{t,p}(r)}{\log16},
\]
\[
P(p\mid stop,t)=\operatorname{softmax}_p\left(
\frac{\mu_{t,p}-\lambda_H H_{t,p}}{\tau_c}\right).
\]

lambda_H以softplus参数化，初始1，跨条件、路径和trial共享；tau_c为正温度。
不新增卷积、不读取真实路径奖励或未来行为。原belief、遗忘、43→14注视、STOP及探索
收益公式不变，全部参数仍联合学习。STOP中的C依然是最确定节点的确定度，
即 `1-min_j H(node_j)/log(6)`；不是路径熵。A_c仍用于STOP中的可接受度和假想探索收益。

共636参数，从头seed1234、原trial划分、float64、每条件batch128、Adam .001，
max_epochs=patience=1000，每5轮验证，以五条件等权预测NLL选第995轮。
保留原schema `bayesian-dynamic-decision-acceptance-choice-v1` 及state键。
结果目录为 `exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy/`。
其 `xixi_bhv/forgetting/` 下保留参数、Adam/RNG、验证回放、三seed模拟及每条件图。

| 验证指标，五条件等权 | 原可接受度，条件A | 均值−路径熵 |
|---|---:|---:|
| 注视Top1 | 59.97% | 60.03% |
| 整体STOP | 88.41% | 89.16% |
| 终点STOP | 56.21% | 57.16% |
| choice Top1 | 53.35% | 59.18% |
| 预测NLL | 4.16586 | 3.99848 |
| 模拟次数Wasserstein | .26473 | .23429 |
| 模拟次数total variation | .09973 | .08810 |

两者均1000轮，验证最佳995。路径熵模型五条件choice依次为82.59%、59.26%、55.57%、
52.29%、46.18%；相对原模型提高5.83个百分点，固定参数的配对trial bootstrap95%区间
[4.58,7.08]个百分点。只用了一个训练seed，且验证集多次用于探索；TEST尚未打开。
不能据此声称所有指标都最优，或已经获得最终泛化结论。

lambda_H=9.09476、tau_c=.85037。未遮罩A约17.99745，接近奖励上界；选择不再由A直接
决定，A主要由STOP和规划目标约束，因此不把它直接解释为被试期望奖励。
模拟最优路径比例.39831，真实.44286；平均选择奖励10.244，真实10.250。
总体均值接近仍掩盖条件偏差，尤其未遮罩的模拟最优选择比例偏低。

`exploration/bayesian_dynamic_decision_acceptance_gain_choice/comparison/`只汇总保留结果：
1.4为准确率、2.1为可接受效用、3.1为三seed次数分布、3.2为模拟选择质量。
1.5为原模型、均值−路径熵及已有GRU验证参考的choice比较；GRU完整奖励可见，
不是感知信息匹配的模型。三seed重复同一任务，不当作独立trial。

### 复现入口

已有拟合不默认覆盖。以下命令供复现；清理本身不重新训练或打开TEST。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/fit.py \
  --choice-mode mean_entropy --condition-threshold --max-epochs 1000 --patience 1000 --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/analyze.py \
  --output exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy --validation-only --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/validation_simulation.py \
  --checkpoints exploration/bayesian_dynamic_decision_acceptance_gain_condition_threshold/xixi_bhv/forgetting/joint_seed-1234.joblib \
  exploration/bayesian_dynamic_decision_acceptance_gain_choice/mean_entropy/xixi_bhv/forgetting/joint_seed-1234.joblib \
  --labels 'Original acceptance' 'Mean - entropy' \
  --output exploration/bayesian_dynamic_decision_acceptance_gain_choice/comparison --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/acceptance_gain/choice_report.py
```
