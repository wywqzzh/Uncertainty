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
z_t=b
    +\eta_N(C^N_t-0.5)+\eta_P(C^P_t-0.5),
\qquad \eta_N,\eta_P>0.
\]

\[
P(\mathrm{continue}_t)=1-\sigma(z_t),\qquad
P(\mathrm{stop}_t, p)=\sigma(z_t)q_{t,p}.
\]

九种行为概率之和为1。确定性项不使用detach，STOP梯度也通过预测注视策略
回传到注视权重。因此，虽然注视和choice公式未改，联合拟合后的参数可能改变。

没有接受度、探索收益、时间项、STOP神经网络或扩散。

## 两项确定性STOP、mask/No mask分开

当前唯一保留的后验模型配置为`include_confidence=False`，schema为`bayesian-dynamic-decision-posterior-two-confirmation-stop-v1`。
不注册概率项参数；choice仍精确计算原belief下成为最优路径的概率（共享节点、并列均分），pi=q。
STOP仅为`b+eta_N*(C_N_policy-.5)+eta_P*(C_P_max-.5)`，两系数正值可学习。
原43→14注视、belief/遗忘、choice计算保持不变；沿用原后验模型的节点均值尺度。

两猴各做mask四条件联合和No mask独立，共四份，从头500轮；mask内共享q_near/a_far、
遗忘、注视与STOP参数，gamma条件专属；No mask独立全套参数。
使用原完整TRAIN，Yaya20为9219条、Xixi5为2088条；不再对Yaya No mask降采样。
gamma惩罚0；seed1234、float64、batch128/条件、Adam .001、clip5、patience501、每5轮验证。
完整停止时刻NLL、choice CE及按TRAIN平均次数归一化的注视CE不变。
只按验证NLL选模，TEST不打开；mask参数626、No mask参数623。

完整入口为 `python -m analysis.comparison.posterior_pipeline --run-all --parallel 3 --max-epochs 500 --device cuda`。
新训练默认写入 `data/fits/posterior/`。已有结果归档在 `exploration/bayesian_dynamic_decision_posterior_two_confirmation/{xixi,yaya}/{mask,no_mask}/`，
拟合后自动复用后验模型的NumPy概率审查、验证分析与三seed闭环随机模拟（max30）。
训练状态保存优化器与随机流，可恢复；每组有run.log，整体有status.json及summary。
保留schema和state键不变。后验测试覆盖STOP公式、无概率依赖、梯度、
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
全部checkpoint已确认不含raw_confidence_weight参数；划分与原完整数据一致，TEST未打开。
30次三seed配对模拟无截断；Xixi mask/No mask平均次数6.607/2.783（真实6.512/2.754），
Yaya mask/No mask10.344/3.081（真实10.263/3.065）。54张PNG完成；代表性准确率、
STOP分解和次数图已检查。NumPy概率审查最大误差1.12e-15以内。
summary含validation_groups.csv、validation_conditions.csv、choice_by_condition.csv和simulation_counts.csv。


## 清理约定（2026-11-28）

旧五条件联合、含最大概率STOP项的2份拟合及其专属入口、诊断、分析输出已删除。
不保留该概率项参数或可运行分支；保存配置中的`include_confidence=False`仅用于校验。
保留`PosteriorConfirmationModel`类路径、精确共享节点概率算法和独立NumPy审查。
四份保留结果不重拟合、不改写、不重新读取TEST。
