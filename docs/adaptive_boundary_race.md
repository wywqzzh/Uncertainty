# 保留的八路径DDM / Retained eight-path diffusion race

本实验只保留验证集选中的`history`模型，不替换正式1339参数基准。
模型代码为`src/uncertainty/bayesian_dynamic_decision/adaptive_race.py`，公共首次越界
求解器为`race.py`，区间采样为`race_simulation.py`。其他DDM尝试及其输出已清理。
这次清理不改变边界、漂移、loss、拟合参数或模拟行为。

## 生成机制

保持原有无遗忘节点belief、实际BHV几何和43→14线性注视读出。
令z_t为14个节点均值及14个归一化熵，t=0表示初始中心观察后。
每个决策区间固定长度1，不解释为真实一秒，不读取实际注视时长。

当前路径分数、漂移和共享历史扣除系数为：

\[
s_t=W_vz_t+b_v,\qquad
v_0=s_0,\qquad v_t=s_t-\rho s_{t-1},\qquad
\rho=\sigma(\rho_{raw}).
\]

s_t是28→8线性读出的隐变量，不是概率，也没有被约束为路径奖励或对数似然比。
八条证据从零开始，在每个区间内满足：

\[
dE_p=v_{t,p}du+dW_p(u),\qquad 0\le u\le1.
\]

扩散尺度固定1，八条Brownian噪声相互独立。证据及先前噪声跨注视保留，无泄漏。
同一belief还通过独立28→16(tanh)→1网络计算边界准备度：

\[
g_t=w_g^\top\tanh(W_gz_t+b_h),\quad
C_t=\operatorname{softplus}(\beta-g_t),\quad B_0=\operatorname{softplus}(\beta).
\]

隐藏层有bias，输出层无bias；beta同时控制目标边界截距和初始边界。
当前区间起点S0=B0，之后St=C(t-1)，区间内边界为：

\[
B_t(u)=S_t+u(C_t-S_t).
\]

八条路径共享边界。任一路径首次越界立即停止，最先越界路径决定choice。
整个区间均未越界时，生成下一注视，更新belief并进入下一区间。
没有独立STOP/choice分类器，不对证据做softmax。

## 概率求解与联合loss

距离a=B-E满足：

\[
da_p=-[v_{t,p}+S_t-C_t]du-dW_p(u).
\]

因此用有效漂移v+St-Ct精确调用恒定边界的吸收扩散核。
训练维护尚未越界的条件距离分布，而不是采样潜在证据轨迹。
当前数值设置为193点0–40空间网格、48点获胜时间积分。
模拟反演解析首次越界CDF，再从吸收核采样存活后的距离，使用同一数值定义。

设Q_tp(u)为路径p到区间内u仍未越界的概率，f_tp(u)为首次越界密度：

\[
h_t=1-\prod_pQ_{tp}(1),\qquad
\pi_{tp}=\int_0^1f_{tp}(u)\prod_{q\ne p}Q_{tq}(u)du,\qquad
c_{tp}=\pi_{tp}/h_t.
\]

h_t为停止概率，pi_tp为停止且选择p的联合概率，c_tp为条件选择概率。
获胜积分数值归一化后形成c，保证continue与八种停止选择合计概率为1。

真实注视T_i次、最终路径y_i的停止—选择likelihood为：

\[
P_i=\prod_{t<T_i}(1-h_{it})\,h_{iT_i}c_{iT_i,y_i}.
\]

总loss为：

\[
L=\frac{CE_{fix}}{M\bar T_{train}}
-\frac1M\sum_i\log P_i+0.01\gamma.
\]

全部观测、注视、漂移、边界及rho联合优化，没有类别权重、margin或时间特征。
训练沿真实注视历史更新belief；padding不计入loss，零注视trial只训练STOP与choice。
q_near使用平滑有界sigmoid坐标，a_far与log_gamma仍沿用原投影更新。

参数量为：观测3＋注视616＋漂移232＋边界网络480＋beta1＋rho1＝1333。

## 设置与保留结果

数据为Xixi_mask_bhv-c0.0625_dedup，seed1234；3486/747/748个合法trial随机划分。
TRAIN平均注视次数6.579747561675272。Adam0.001、batch128、clip5、patience100，
每5轮验证，运行1000轮，按验证NLL选中第975轮。所有决策权重从头初始化。
验证分数为注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial，不含正则。
TEST只在选模之后评估；此数据已有历史TEST报告，结果属于探索性研究。

原checkpoint、完整训练状态、回放预测和三组模拟文件保持不变：

```text
exploration/bayesian_dynamic_decision_race_adaptive_boundary/
  history/data/Xixi_mask_bhv-c0.0625_dedup/
    Xixi_mask_bhv-c0.0625_dedup_seed-1234.joblib
    training_state.pt
    test_prediction.joblib
    simulation/
  figs/Xixi_mask_bhv-c0.0625_dedup/
  figs/summary/1_training_history.png
  protocol.json
  selection.json
```

schema保持`bayesian-dynamic-decision-adaptive-boundary-race-v1`。
已保存配置中的实验标记仅作为历史元数据保留，不再对应可选模型分支。
清理没有实施后来讨论的固定边界重参数化，也没有缩小边界网络。

| 相同748个TEST trial | 正式基准 | 保留DDM |
|---|---:|---:|
| 参数量 | 1339 | 1333 |
| 注视top1 | 63.12% | 63.63% |
| 整体STOP/continue top1 | 90.91% | 91.81% |
| 终点STOP top1 | 53.74% | 59.49% |
| 路径选择top1 | 57.89% | 55.75% |
| 可比预测NLL | 3.76889 | 3.71362 |

rho=0.37989、B0=3.36161、q_near=0.94132、a_far=0、gamma=4.53067。
终点STOP相对基准提高5.75个百分点，配对trial bootstrap条件95%区间为
[3.21,8.29]个百分点，不包含训练seed及探索性选模的不确定性。
choice仍低2.14个百分点，短trial的terminal STOP也仍较差。

全4981个合法配对任务自主随机模拟，max_fixations30：

| 分布 | 均值 | 标准差 | P(T≥10) | Wasserstein |
|---|---:|---:|---:|---:|
| 真实 | 6.60189 | 2.27305 | 9.90% | 0 |
| 正式基准seed1234 | 6.85405 | 2.40344 | 13.27% | 0.25617 |
| DDM seed1234 | 6.62678 | 2.24897 | 10.70% | 0.04055 |
| DDM seed1235 | 6.65569 | 2.25126 | 11.12% | 0.07187 |
| DDM seed1236 | 6.66352 | 2.29636 | 11.14% | 0.07408 |

三组均无截断。模型只接收奖励设置，不接收真实动作、真实终点长度或未来时长。
该生成检验包含TRAIN任务，不能替代独立TEST评估。
全VALIDATION加密至769点0–80、96点积分：最大STOP概率差0.003490，choice差
0.000771，最大遗漏尾比例1.59e-10。information_criteria.csv只比较基准与保留DDM；
这些正则化、验证选中的checkpoint并非MLE，AIC/BIC仅作描述参考。

## 运行

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/fit.py --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/fit.py --device cuda --max-epochs 1000
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/race/adaptive/analyze.py --device cuda --finalize
```

已有结果默认跳过；从头拟合到其他位置使用`--output`指定新目录。
`--resume`恢复完整Adam/RNG状态，但禁止对已完成TEST评估的结果继续选模。
分析脚本复用已保存的预测和模拟，只在缺少模拟时生成，不重新拟合。

## 依据与限制

动态边界有相关理论先例，但当前网络及线性过渡不是从奖励与观察成本推导的最优
停止策略。行为likelihood通过有效漂移v+St-Ct看到边界运动，某些共同漂移变化
与边界变化在距离坐标中等价；轨迹分解不能独立识别真实神经机制。
当前只验证一个条件和一个训练seed，尚不能声称所有条件或各决策模块都优于基准。

- [Deneve (2012), Making Decisions with Unknown Sensory Reliability](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2012.00075/full).
- [Tajima et al. (2016), Optimal policy for value-based decision-making](https://www.nature.com/articles/ncomms12400).
- [Malhotra et al. (2018), Time-varying decision boundaries](https://link.springer.com/article/10.3758/s13423-017-1340-6).

The retained model has eight Brownian accumulators, one continuous belief-adaptive shared
boundary, and a jointly learned history-correction coefficient. First passage jointly determines
STOP and path choice. There is no separate STOP/choice classifier. Parameters, saved
predictions, simulator states and training state were preserved during cleanup. Only this
1333-parameter DDM remains; the formal categorical baseline remains a separate reference.
