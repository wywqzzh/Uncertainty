# 原始后验概率＋两项确定性STOP

当前保留后验概率选择与两项确定性STOP的完整模型。
选择概率仍为原始belief下的最优路径后验概率，注视仍为43→14线性映射。

## 决策公式

节点belief为\(b_{t,j}(v)\)，路径奖励为\(R_p=\sum_{j\in p}V_j\)。
精确树递推处理路径共享节点；并列最优均分概率：

\[
q_{t,p}=\mathbb E_{b_t}\left[
\frac{\mathbf1(R_p=\max_k R_k)}{N_{\mathrm{tie}}}\right],\qquad
\pi_{t,p}=q_{t,p}.
\]

不再对q使用温度或额外选择权重。log(q)仅用于既有CE接口。

节点熵与路径熵分别归一化：

\[
H^N_{t,j}=-\frac{\sum_{v=1}^6b_{t,j}(v)\log b_{t,j}(v)}{\log6},\qquad
H^P_{t,p}=-\frac{\sum_{r=3}^{18}D_{t,p}(r)\log D_{t,p}(r)}{\log16}.
\]

\(D_{t,p}\)由路径内三个节点的分类分布精确卷积得到。
定义预测注视策略\(f_t=\mathrm{softmax}(W x_t+b_f)\)，两项确定性为

\[
C^N_t=\sum_{j=1}^{14}f_{t,j}(1-H^N_{t,j}),\qquad
C^P_t=1-\min_{p=1}^{8}H^P_{t,p}.
\]

前者是探索策略加权的节点确定性，后者是最确定路径的确定性，
不要求该路径同时具有最高奖励。两项都只读取当前belief和预测策略；不读取真实下一眼。

\[
z_t=b+w\operatorname{logit}(\max_pq_{t,p})
    +\eta_N(C^N_t-0.5)+\eta_P(C^P_t-0.5),
\qquad w,\eta_N,\eta_P>0.
\]

\[
P(\mathrm{continue}_t)=1-\sigma(z_t),\qquad
P(\mathrm{stop}_t, p)=\sigma(z_t)q_{t,p}.
\]

九种行为概率之和为1。确定性项不使用detach，STOP梯度也通过预测注视策略
回传到注视权重。因此，虽然注视和choice公式未改，联合拟合后的参数可能改变。

没有接受度、探索收益、时间项、STOP神经网络或扩散。

## 新试验：两项确定性STOP、mask/No mask分开（2026-11-26）

旧五条件联合、含最大后验概率STOP的两份结果保留。本次用户授权增加
`include_confidence=False`，schema为`bayesian-dynamic-decision-posterior-two-confirmation-stop-v1`。
不注册概率项参数；choice仍精确计算原belief下成为最优路径的概率（共享节点、并列均分），pi=q。
STOP仅为`b+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)`，两系数正值可学习。
原43→14注视、belief/遗忘、choice计算保持不变；沿用原后验模型的节点均值尺度。

两猴各做mask四条件联合和No mask独立，共四份，从头500轮；mask内共享q_near/a_far、
遗忘、注视与STOP参数，gamma条件专属；No mask独立全套参数。
使用原完整TRAIN，Yaya20为9219条、Xixi5为2088条；不再对Yaya No mask降采样。
gamma惩罚0；seed1234、float64、batch128/条件、Adam .001、clip5、patience501、每5轮验证。
完整停止时刻NLL、choice CE及按TRAIN平均次数归一化的注视CE不变。
只按验证NLL选模，TEST不打开；mask参数626、No mask参数623。

入口`path_confidence/run_two_confirmation.py --run-all --parallel 3 --max-epochs 500 --device cuda`。
结果另存`exploration/bayesian_dynamic_decision_posterior_two_confirmation/{xixi,yaya}/{mask,no_mask}/`，
拟合后自动复用后验模型的NumPy概率审查、验证分析与三seed闭环随机模拟（max30）。
训练状态保存优化器与随机流，可恢复；每组有run.log，整体有status.json及summary。
旧schema、state键及默认行为不变。11项后验测试覆盖新STOP公式、无概率依赖、梯度、
padding/零长度、单步回放、模拟复现及checkpoint往返；CUDA小批量训练通过。

四组均完成500轮，总耗时约41.5分钟。以下为验证最优checkpoint结果，mask四条件等权，非TEST：

| 数据 | 选中epoch | 注视top1 | 整体STOP | 终点STOP | choice top1 | 预测NLL |
|---|---:|---:|---:|---:|---:|---:|
| Xixi mask | 495 | 58.24% | 92.26% | 58.87% | 33.10% | 4.38071 |
| Xixi No mask | 500 | 65.80% | 85.61% | 66.96% | 82.14% | 3.14445 |
| Yaya mask | 490 | 51.97% | 94.38% | 61.40% | 46.73% | 4.37402 |
| Yaya No mask | 475 | 47.52% | 85.07% | 73.84% | 71.15% | 3.72189 |

mask choice按c1/c0.25/c0.125/c0.0625：Xixi43.45/33.43/31.29/24.23%，
Yaya54.85/42.20/44.34/45.54%；弱点仍是Xixi较难条件的选择。
原五条件联合模型的mask choice均值32.89/46.29%，本轮相近；No mask有改善，
但分组、gamma惩罚和Yaya No mask TRAIN量同时改变，不能归因于单独删除概率项。
全部checkpoint已确认不含raw_confidence_weight参数；划分与原完整数据一致，TEST未打开。
30次三seed配对模拟无截断；Xixi mask/No mask平均次数6.607/2.783（真实6.512/2.754），
Yaya mask/No mask10.344/3.081（真实10.263/3.065）。54张PNG完成；代表性准确率、
STOP分解和次数图已检查。NumPy概率审查最大误差1.12e-15以内，旧模型回放指标保持不变。
summary含validation_groups.csv、validation_conditions.csv、choice_by_condition.csv和simulation_counts.csv。

## 原五条件联合的参数与训练

- 每猴五条件联合拟合：五个gamma条件专属，其余参数共享；保留belief遗忘。
- 628参数；初始化\(b=-1,w=0.1,\eta_N=\eta_P=1\)。
- 从头拟合，seed1234，float64，Adam .001，batch128/条件，clip5，500轮，patience500，每5轮验证。
- 沿用原合法trial及70/15/15随机划分；Yaya No mask的TRAIN仍为原2088条，其他条件及VALIDATION/TEST不变。
- loss保持注视CE/(batch大小×TRAIN平均次数)＋完整停止时刻NLL/trial＋choice CE/trial＋.01mean(gamma)。
- 每次更新五条件等权；按五条件等权验证预测NLL选epoch。TEST不打开。
- 验证任务三seed随机模拟1234/1235/1236，max_fixations=30，保留截断统计。

结果目录：`exploration/bayesian_dynamic_decision_posterior_confirmation/`。
其他保留模型不被覆盖。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/run_posterior_confirmation.py --max-epochs 500 --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/run_posterior_confirmation.py --report-only
```

第二条命令仅汇总当前保存的验证结果，不拟合、不模拟、不打开TEST。
准确率为五条件等权汇总；次数分布阴影为三个模拟seed的最小值至最大值，不是trial均值标准误。

`PosteriorConfirmationModel`的类路径、state键与schema
`bayesian-dynamic-decision-posterior-confirmation-v1`保持不变。
直接继承`CategoricalModel`的状态特征与loss，回放接口保存在本类内，
不再依赖已删除的旧版去接受度模型。初始化只读取正式基准的配置和划分，不读取拟合权重。
`PathComparison`保留精确树递推：共享节点在子树内部比较时抵消，
并列路径用四点Gauss积分精确计算均分概率，不把八条路径假设成独立变量。
路径奖励分布的卷积由`path_rewards.py`提供。
单元测试覆盖公式、628参数、策略梯度、padding、零长度、模拟复现和checkpoint往返；
分析另用独立NumPy卷积与树递推审查概率，不重新拟合或打开TEST。

## 500轮结果

两组均完成500轮并选中第500轮，属于预算结束，不代表自然收敛。
Xixi、Yaya训练耗时分别为47.36、42.74分钟，两个进程并行。
下表为五条件等权的VALIDATION准确率（%），不是TEST准确率。

| 被试 | 模型 | 注视 | 整体STOP | 终点STOP | choice | 预测NLL |
|---|---|---:|---:|---:|---:|---:|
| Xixi | 后验概率＋确定性 | 56.25 | 90.60 | 60.84 | 42.12 | 4.37307 |
| Yaya | 后验概率＋确定性 | 46.39 | 92.43 | 61.49 | 50.24 | 4.43672 |

三seed配对随机模拟的次数分布Wasserstein距离（五条件、三个seed等权）
为Xixi 0.205、Yaya 0.441；全部模拟无截断。
低contrast下仍有轻微提前停止和分布偏窄：c0.0625真实/模拟次数均值
为Xixi 6.72/6.48、Yaya 10.77/10.14；标准差为2.38/2.06、2.82/2.43。

选中参数如下，各项系数对应不同范围的特征，不能仅凭系数大小判断独立贡献：

| 被试 | bias | max-q系数w | 策略节点确定性系数eta_N | 路径最大确定性系数eta_P | 记忆保持率 |
|---|---:|---:|---:|---:|---:|
| Xixi | -1.20979 | 0.00592 | 18.60936 | 0.11404 | 0.96356 |
| Yaya | -3.37890 | 0.05610 | 18.79025 | 0.29312 | 0.97505 |

输出包括两猴各21张图、三seed模拟、概率审查及summary下的准确率汇总图。
对应数值在`summary/validation.csv`和`summary/conditions.csv`。
`summary/choice_diagnostic_xixi_bhv/`保留当前模型与正式非DDM基准的诊断。
引用旧版去接受度模型的`choice_trials_xixi_bhv/`双模型trial图及专属脚本已删除。
独立概率审查最大误差1.44e-15。删除旧模型对照不会改写当前预测或模拟数据。
