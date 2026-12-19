# 联合 F8-8 扩散决策模型

参考模型 2 保留[扩散模型](../src/uncertainty/models/diffusion.py)、[首次越界求解器](../src/uncertainty/models/first_passage.py)、[训练](../src/uncertainty/training/diffusion.py)和[验证网格检查](../src/uncertainty/evaluation/diffusion_audit.py)。重拟合命令见[脚本说明](../scripts/README.md)。

## 机制 / Mechanism

保留实际BHV几何、14节点六类categorical belief及中心初始观察；联合拟合包含可学习的记忆保持率r。
t=0表示中心观察之后，t为已完成注视次数。每个决策区间长度1，不表示真实一秒；
区间内belief固定，扩散证据及先前噪声跨区间保留。

输入为14个节点均值和14个归一化熵。驱动网络28→8(tanh)→8(tanh)→8，
每层有bias；隐藏单元不强制代表路径均值或不确定性：

\[
z_t=[\mu_{t,1:14},H_{t,1:14}/\log6],\qquad
s_t=W_3\tanh(W_2\tanh(W_1z_t+b_1)+b_2)+b_3.
\]

共享历史扣除系数及漂移为：

\[
\rho=\sigma(\rho_{raw}),\qquad
v_t=s_t-\rho s_{t-1},\qquad s_{-1}=0.
\]

八条证据从0开始，Brownian噪声独立、扩散尺度固定1、无泄漏：

\[
dE_p=v_{t,p}\,du+dW_p(u),\quad 0\le u\le1,\qquad
B=\operatorname{softplus}(\beta)>0.
\]

B跨所有trial、路径及区间共享。首个越界路径同时决定STOP和choice。
整个区间存活才生成下一注视；注视仍为43→14线性读出。
没有边界网络或独立STOP/choice分类器。q_near使用平滑有界坐标联合学习，
a_far和log_gamma沿原投影更新，全部float64。
五条件共享驱动和注视参数，只有gamma按条件区分，总参数1002（含共享记忆保持率r）。

## 概率及loss / Likelihood

训练不采样潜在轨迹，而是递推未越界的条件距离分布。Q为存活概率、f为首次越界密度：

\[
h_t=1-\prod_pQ_{tp}(1),\qquad
\pi_{tp}=\int_0^1f_{tp}(u)\prod_{q\ne p}Q_{tq}(u)\,du,\qquad
c_{tp}=\frac{\pi_{tp}}{\sum_q\pi_{tq}}.
\]

连续精确情况下获胜积分之和等于h；数值归一化保证continue与八种停止选择构成概率分布。
真实注视T次并选择y的trial及总loss为：

\[
P_i=\prod_{t<T_i}(1-h_{it})\,h_{iT_i}c_{iT_i,y_i},\qquad
L=\frac{CE_{fix}}{M\bar T_{train}}-\frac1M\sum_i\log P_i+0.01\gamma.
\]

全部参数联合优化，沿真实注视历史更新belief，padding不进loss；零注视trial仅训练停止及选择。
验证分数为注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial，不含正则，TEST不选epoch。

## 数值与模拟 / Numerics and simulation

训练默认193点0–40距离网格、48点获胜时间积分；完整VALIDATION以769点0–80、96点积分核查。
最大STOP/choice概率差须低于.005、尾部比例低于1e-6；必要时在首次TEST前统一加密一次，
不改变权重或重选epoch；仍失败则阻止TEST。各保留checkpoint记录实际网格和核查结果。

模拟反演解析首次越界CDF，取八条路径最早越界时间；存活证据从同一吸收核采样。
不以STOP概率0.5阈值代替随机首次越界。最多30次注视，未自主停止的trial标记截断，
并选择距离边界最近路径。只输入真实奖励设置，不读取真实动作、终点或choice。
轨迹图连线展示区间端点，不代表完整Brownian轨迹。


## 跨contrast联合拟合 / Joint fitting across contrasts

联合拟合与逐条件回放共用 `models/diffusion.py` 的 `DiffusionRace` 和 `models/belief.py` 的 `Belief`。当前只保留联合拟合，逐条件结果及拟合入口已删除。
每只猴子的五个条件共同拟合一次：Xixi使用Xixi15和BHV四个contrast，
Yaya使用Yaya20和MVB四个contrast。无contrast标注的数据作为独立reference条件，
排在c1、c0.25、c0.125、c0.0625之前，不与c1合并。两只猴子之间不共享参数。

| 参数 | 五个条件之间 |
|---|---|
| 注视43→14、路径分数28→8→8→8 | 共享全部权重与bias |
| 边界B、历史扣除rho、固定扩散尺度1 | 共享 |
| 中心精度q_near、远端比例a_far | 共享；前两者联合学习 |
| 记忆保持率r | 共享并联合学习 |
| 观测衰减gamma | 每个条件独立学习，共五个，包括reference |

条件c下的观测核正确分类概率为：

\[
q(d,c)=\frac16+\left(q_{\rm near}-\frac16\right)
\left[a_{\rm far}+(1-a_{\rm far})(1-d/d_{\max})^{\gamma_c}\right].
\]

因此中心点q(0,c)=q_near相同，contrast只通过周边信息的衰减改变belief。
gamma不强制单调，是否符合contrast排序由数据检验；网络不额外接收contrast标签。
共享q_near和a_far是一项机制假设，不由参数共享本身证明。
参数总数为1002，没有五份决策网络。

五个条件等权：令M_c为本次条件batch大小、Tbar_train,c为该条件TRAIN平均注视次数，
沿用原完整首次停止时刻及获胜路径似然P_i：

\[
L=\frac15\sum_c\left[
\frac{CE_{{\rm fix},c}}{M_c\bar T_{{\rm train},c}}
-\frac1{M_c}\sum_{i\in c}\log P_i+0.01\gamma_c\right].
\]

每次Adam更新取各条件128个trial，依次反传五份loss/5，最后统一裁剪梯度并更新一次。
这样不用同时保留五个扩散计算图。一个epoch执行ceil(max_c N_train,c/128)次更新；
较小条件用完一轮后重新洗牌继续，最后一批也补满，不按样本量改变条件权重。
训练平均长度只由TRAIN计算。验证分数是五个条件各自
“注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial”的算术平均，不包含gamma正则。

每个条件使用与正式基准相同的任务配置、合法 trial 和 Yaya r=2.4 筛选。由处理后数据按 seed 1234 重建划分，核对训练及验证 ID 摘要，初始化无需读取非 DDM 权重文件。
所有权重从头初始化，不加载其他模型参数。默认Adam0.001、最多1500轮、patience100、
每5轮验证、clip5。这里一次更新包含五个条件，epoch不能直接等同于独立拟合的计算量。
`--resume`恢复当前训练状态及Adam/RNG，不把best参数和最后一轮optimizer混用；
已评估TEST的checkpoint禁止续训。TEST不参与训练或选择gamma。

新实验写入 `data/fits/diffusion/`。训练入口只使用训练集和验证集。
