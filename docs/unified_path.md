# 统一路径评分与两项确认 STOP

当前只保留一种结构：策略加权节点确定性与路径最大确定性决定STOP，统一路径评分决定choice。
Xixi与Yaya分别联合拟合五个条件，模型均为636个参数、float64。

## belief、注视与路径选择

沿用14节点、每点六类的贝叶斯belief和遗忘：每次观测前
\[
b_t^-=r b_{t-1}+(1-r)b_{\rm prior}.
\]
中心与周边观测核不变；初始中心观察后为$t=0$。注视读出为
\[
x_t=[\mu^N_{t,1:14},H^N_{t,1:14},\operatorname{onehot}_{15}(f_t)],\quad
\pi_t^f=\operatorname{softmax}(W_fx_t+b_f),
\]
其中节点熵除以$\log6$。三个节点belief精确卷积得到每条路径的16类奖励分布$D_{tp}(R)$，
$R=3,\ldots,18$；不采样，不使用真实路径奖励。

\[
\mu_{tp}=\sum_R RD_{tp}(R),\quad
H^P_{tp}=-\sum_R D_{tp}(R)\log D_{tp}(R)/\log16,
\]
\[
q_{tp}=\sum_R D_{tp}(R)\sigma((R-A_c)/\delta),\quad a_{tp}=\log\frac{q_{tp}}{1-q_{tp}},
\]
\[
S_{tp}=\mu_{tp}-\lambda_H H^P_{tp}+\lambda_A a_{tp},\qquad
\pi_{tp}=\operatorname{softmax}_p(S_t/\tau_c).
\]
计算$q$及补数时分别求和，避免消减误差。$A_c=3+15\sigma(\mathrm{raw}_A)$按条件学习，
$\delta=.05+\operatorname{softplus}(\mathrm{raw}_\delta)$共享；两个评分系数和温度为正。

## 两项 STOP

\[
C_{N,t}^{\pi}=\sum_j\pi_t^f(j)(1-H^N_{tj}),\qquad
C_{P,t}^{\max}=1-\min_p H^P_{tp},
\]
\[
z_t=b+\eta_N(C_{N,t}^{\pi}-.5)+\eta_P(C_{P,t}^{\max}-.5),\qquad h_t=\sigma(z_t).
\]
两个系数通过exp保证为正，bias自由学习。策略权重是模型当前的完整预测注视分布，
不用真实下一眼、终点或choice。路径确定性复用当前路径奖励PMF，不产生额外假想观测。
无探索收益G、时间项、独立STOP网络或扩散累积器。

\[
P_t(\mathrm{continue})=1-h_t,\quad P_t(\mathrm{STOP},p)=h_t\pi_{tp},\quad
(1-h_t)+\sum_p h_t\pi_{tp}=1.
\]

## 拟合与保留结果

seed1234，冻结trial划分，五条件等权各128trial/update，Adam lr.001、clip5，
最多500epoch、patience500、每5轮验证；从头联合学习全部参数。
只有五个gamma和五个$A_c$条件专属，其余跨条件共享。无类别加权、margin或准确率surrogate。

\[
L_c=\frac{CE_{f,c}}{M\bar T_{{\rm TRAIN},c}}
-\frac1M\sum_i\left[\sum_{t<T_i}\log(1-h_{it})+\log h_{iT_i}+\log\pi_{iT_i,y_i}\right],
\quad L=\frac15\sum_c L_c+.01\operatorname{mean}_c\gamma_c.
\]
验证NLL选epoch，不使用TEST。Xixi使用完整TRAIN；Yaya仅No mask TRAIN从9219均匀抽取2088，
四个mask及全部VALIDATION/TEST不变；mask仅reveal_radius=2.4。

| 五条件等权VALIDATION | Xixi | Yaya |
|---|---:|---:|
| best epoch / 总epoch | 485 / 500 | 500 / 500 |
| 注视top1 | 56.89% | 46.02% |
| 全部state STOP top1 | 90.92% | 92.50% |
| 终点STOP top1 | 61.50% | 63.51% |
| choice top1 | 56.89% | 58.60% |
| 预测NLL | 3.79976 | 4.16490 |
| 三seed模拟次数W | .19545 | .42489 |
| 三seed模拟次数TV | .08179 | .13829 |

均无模拟截断。当前仅一个训练seed及验证探索；Yaya达到训练上限，不能称自然收敛。
该结构的STOP和次数分布表现较好，不代表注视与choice全面优于其余保留模型。

保留原目录，checkpoint、训练状态、预测和模拟不移动：

```text
exploration/bayesian_dynamic_decision_unified_path/
  two_term/xixi_bhv/forgetting/
  stop_pruning/yaya_mvb/models/policy_node+path_max/yaya_mvb/forgetting/
```
Yaya目录沿用历史路径；其中只剩当前两项模型，不再提供删项搜索或其他候选。
每份含joint_seed-1234.joblib、training_state.pt和validation/；validation/中保存回放、三seed模拟、
机制CSV与缓存、62张PNG。schema仍为bayesian-dynamic-decision-unified-path-confirmation-v1。
模型类、已保存权重键及两个不参与计算的索引buffer保留以确保参数及优化器状态可加载。
加载器仅接受当前两项结构，旧候选不会加载成当前模型。

## 运行

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/fit.py --group xixi_bhv --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/fit.py --group yaya_mvb --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/fit.py --group xixi_bhv --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/analyze.py --group xixi_bhv --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/analyze.py --group yaya_mvb --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/mechanism.py --checkpoint <checkpoint>
```
fit默认跳过已有结果；另存实验使用--output。Yaya默认仅reference TRAIN抽2088，支持同seed复现。
--resume恢复已保存Adam与RNG；不重新选择划分。CLI不再暴露旧variant或STOP删项选项。

analyze仅VALIDATION，独立NumPy计算核查、真实历史回放、三seed随机闭环模拟，最多30次注视。
相同合法任务及奖励设置配对；模拟不提供真实行为。次数分布带为三seed范围，不是置信区间。
mechanism读取已有回放和seed1234模拟，生成客观与内部机制分析；默认复用已有缓存。
新均值轨迹区间为1000次session bootstrap的95%区间，终止后的trial不进入后续时点均值。
STOP贡献严格为bias、策略节点项和路径最大项；它是状态读出，不解释为DDM证据。

## 无接受度消融（2026-11-21）

用户授权在Xixi及reference TRAIN降采样2088的Yaya上，各从头联合拟合1000轮。
原两项模型和结果保留；新模型仅删除choice中的接受度：

\[
S_{tp}=\mu_{tp}-\lambda_H H^P_{tp},\qquad
\pi_{tp}=\operatorname{softmax}_p(S_t/\tau_c).
\]

STOP依然为bias＋策略加权节点确定性＋路径最大确定性。不注册五个A_c、共享delta及
接受度权重，共629参数。五gamma条件专属，其余共享。原loss、学习率、batch、clip、
seed及全部冻结划分不变；Yaya只沿用同一reference TRAIN降采样，四mask及验证/测试不变。
max_epochs=patience=1000确保完整预算；每5轮验证，验证NLL选择参数，TEST不打开。
无接受度配置为model.unified_path.use_acceptance=False；独立schema为
bayesian-dynamic-decision-mean-entropy-confirmation-v1。旧checkpoint默认接受度开启，
旧schema、state键、optimizer及回放保持不变。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/run_no_acceptance.py --device cuda --max-epochs 1000
# 单猴子入口（--group yaya_mvb默认仅reference TRAIN抽2088）
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/fit.py --no-acceptance --group xixi_bhv --device cuda --max-epochs 1000 --patience 1000
```

结果独立位于unified_path/no_acceptance/{xixi_bhv,yaya_mvb}/forgetting/，两组GPU并行。
batch/保存命令、划分一致性、旧结果hash及实时状态。完成后仅VALIDATION独立数值核查、
三seed配对随机模拟、原62张诊断及机制图；summary/汇总有/无接受度的准确率、NLL和次数W/TV。
原模型预算为500轮，新增1000轮；同时从新训练历史提取前500轮内NLL最佳指标，区分训练预算。
无接受度参数图显示熵惩罚，不显示接受函数；选择分解仅含均值和熵项。

两组均完成1000轮，按验证NLL选中Xixi第975轮、Yaya第985轮。以下为五条件等权
VALIDATION指标；整体STOP在每个条件内按全部有效state计算，终点STOP只用真实终点。

| 被试与模型 | 注视top1 | 整体STOP | 终点STOP | choice | 验证NLL | 次数W | 次数TV |
|---|---:|---:|---:|---:|---:|---:|---:|
| Xixi，原接受度，500轮 | 56.89% | 90.92% | 61.50% | 56.89% | 3.79976 | 0.19545 | 0.08179 |
| Xixi，无接受度，1000轮 | 57.46% | 90.97% | 62.30% | 56.23% | 3.79054 | 0.16921 | 0.07707 |
| Yaya，原接受度，500轮 | 46.02% | 92.50% | 63.51% | 58.60% | 4.16490 | 0.42489 | 0.13829 |
| Yaya，无接受度，1000轮 | 46.39% | 92.48% | 61.94% | 56.57% | 4.22899 | 0.38323 | 0.13029 |

W和TV为五条件、三模拟seed的均值，越小越好；两组均无截断。Xixi总体接近，Yaya主要损失
在choice（-2.03个百分点、choice NLL增加0.07280）。因此不能认为接受度在两只猴子上均可
无损删除。这是一个拟合seed的验证探索，原模型保持不变。

新训练前500轮内的最低NLL为Xixi 3.80140（485轮）、Yaya 4.23780（480轮），对应choice
56.45%和56.29%；原接受度模型对应3.79976和4.16490。预算相同时也未显示无接受度更优。
该历史摘录不是另存的checkpoint，不生成独立模拟或重开TEST。

同一验证trial上的F8-8有遗忘DDM注视准确率为Xixi 60.49%、Yaya 52.86%，高于本次的
57.46%和46.39%；逐条件数值见summary/fixation_vs_f8_ddm.csv。DDM的Yaya reference
TRAIN为9219，本实验为2088，训练预算也不同，不能把差距全归因于决策机制。

完成记录在batch/complete.json，旧结果的1629个受保护文件hash未改变；每猴62张PNG、
NumPy审查与三seed配对随机模拟已完成，TEST始终未打开。
