# 贝叶斯动态决策模型

当前基准设置为无遗忘节点 belief 更新、线性注视、独立节点 MLP 停止、线性路径选择。所有观测与决策参数联合优化，张量使用 `torch.float64`。

| 阶段 | 输入 | 读出 |
|---|---|---|
| 注视 | 14个节点均值＋14个归一化熵＋15维上一注视位置 one-hot | 43→14线性，有输出bias |
| 停止 | 14个节点均值＋14个归一化熵 | 独立28→16（tanh）→2，隐藏层有bias，输出层无bias |
| 选择 | 终点14个节点均值＋14个归一化熵 | 28→8线性，无输出bias |

STOP与choice只读取当前节点均值和归一化熵，不读取时间、注视位置或最终序列长度。三个阶段使用独立的读出参数。

## 任务与状态

任务包含14个节点、8条合法三节点路径，每个节点价值为1到6。节点编号为1..14，中心位置为几何索引0。路径顺序及坐标由 `TaskGeometry` 定义，预处理、拟合和模拟统一使用真实BHV布局；拟合配置为 `scale=1, layout="bhv"`。末端分支水平或垂直，节点7在3正上方，10在4正下方。距离按全图最大距离归一化，整体缩放不改变观测核。

历史结果使用了与实验不符的 `tilted` 坐标，须重新拟合；旧文件保留作历史记录，当前加载器拒绝该布局，不能仅修改checkpoint配置后沿用旧参数或距离buffer。修正几何不改变节点编号、路径顺序、读出结构或loss。

节点belief记为 \(b_{t,j}(v)\)。初始先验为六类均匀分布；先执行中心观察，得到 \(b_0\)，之后 \(b_t\) 对应已完成t次节点注视。真实序列可以不等长，长度为 \(T_i\) 的trial只有0..T_i是有效state，终点用于路径选择，padding不进入loss。

## 观测核与belief更新

固定混淆矩阵C按列归一化且对角为0；在注视中心的观测核为

\[
K_{\mathrm{near}}(o\mid v)=q_{\mathrm{near}}\mathbf1[o=v]+(1-q_{\mathrm{near}})C_{ov}.
\]

对源位置s和节点j，设任务最大距离为 \(d_{\max}\)：

\[
w_{sj}=a_{\mathrm{far}}+(1-a_{\mathrm{far}})
\left[\max\left(1-\frac{d_{sj}}{d_{\max}},0\right)\right]^\gamma,
\]
\[
K_{sj}(o\mid v)=w_{sj}K_{\mathrm{near}}(o\mid v)+(1-w_{sj})/6.
\]

实现枚举六种观测，对每种观测先更新后验，再用环境真实节点价值对应的观测核加权：

\[
b'_j(v)=\sum_o K_{sj}(o\mid V_j)
\frac{b_j(v)K_{sj}(o\mid v)}{\sum_u b_j(u)K_{sj}(o\mid u)}.
\]

真实节点价值只用于生成观测分布；决策读出只读取belief。这里不是抽样一个感觉观测，也不是用当前belief预测观测后再平均回原belief。belief递归更新，没有遗忘或重置。

| 参数 | 初值 | 边界 |
|---|---:|---|
| q_near | 0.894173534389064 | [0.2269980568787163, 1] |
| a_far | 0 | [0, 1] |
| gamma | 5.323548782078812 | [0.05, 100] |

gamma通过log_gamma优化。每次Adam更新后将三项投影到边界；具体初值、固定混淆矩阵和边界保存在 `common.py::BELIEF`。

对照实验可使用 `--fixed-q-near 1`：q_near作为固定buffer保存，不参与优化，a_far与gamma继续学习，自由参数总数为1338。此时被注视节点的观测核为单位矩阵，注视后该节点价值完全确定。该设置也会改变周边观测核中的共享near分量，并非仅替换中心分支；其余更新、读出和loss不变。checkpoint配置保存 `model.belief.fixed_q_near`，原有可学习q_near的checkpoint仍可加载。

训练在验证分数改善时原子写入 `<dataset>_seed-1234.progress.joblib`，其中没有测试集评价。创建对应数据集结果目录下的 `STOP` 文件可在当前epoch结束后安全停止，保存最优参数并评价一次测试集；完整checkpoint保存成功后移除progress文件。`--max-epochs`可指定本次训练上限。

## 特征与三套读出

\[
\mu_{t,j}=\sum_{v=1}^6 v b_{t,j}(v),\qquad
\nu_{t,j}=-\frac{\sum_v b_{t,j}(v)\log b_{t,j}(v)}{\log6}.
\]

记 \(u_t=[\mu_{t,1:14},\nu_{t,1:14}]\)，\(x_t=[u_t,\mathrm{onehot}_{15}(s_t)]\)。中心state的上一位置为0；后续state的上一位置为刚完成的注视节点。

\[
\pi_f(t)=\mathrm{softmax}(W_f x_t+b_f),\qquad
\pi_c(T)=\mathrm{softmax}(W_c u_T).
\]
\[
a_t=W_2\tanh(W_1u_t+b_1),\qquad
z_t=a_{t,\mathrm{stop}}-a_{t,\mathrm{continue}},\qquad
h_t=P(\mathrm{stop}\mid b_t)=\sigma(z_t).
\]

相同belief的STOP输出与时间、上一注视位置无关。网络不强制z随观察单调增加；新信息可以提高或降低停止倾向。隐藏层bias允许学习起始停止倾向，不另加可学习截距。

参数总数为1339：观测3、注视616、STOP496、选择224。choice权重和STOP输出权重从零初始化。固定混淆矩阵、几何、prior及逐trial的belief状态不计入参数。

## 联合loss与选模

一个batch有M个trial，训练集平均注视次数 \(\bar T_{\mathrm{train}}\) 固定；\(f_{i,t+1}\) 为下一注视，\(y_i\) 为最终路径：

\[
L_f=-\frac{1}{M\bar T_{\mathrm{train}}}
\sum_i\sum_{t<T_i}\log\pi_f(f_{i,t+1}\mid x_{i,t}),
\]
\[
L_s=-\frac1M\sum_i\left[\sum_{t<T_i}\log(1-h_{i,t})+\log h_{i,T_i}\right],
\qquad
L_c=-\frac1M\sum_i\log\pi_c(y_i\mid u_{i,T_i}),
\]
\[
L=L_f+L_s+L_c+0.01\gamma.
\]

STOP使用完整停止时刻likelihood，不做类别均衡或continue/stop加权；没有margin、terminal surrogate或时间平滑项。零注视trial只训练终点STOP和choice。

仅使用 `choice_valid=True` 的trial。当前正式结果先汇集trial，以seed1234随机70%/15%/15%划分训练、验证、测试，各分界向下取整，Yaya mask仅保留reveal_radius=2.4。seed还控制初始化、batch顺序和随机模拟。CLI保留按session排序划分作为另一种评价方式。Adam学习率0.001，batch128，最多1500epoch，patience100，相对改善阈值1e-6，梯度范数裁剪5。

每轮只评估训练与验证。验证选模分数为注视NLL/事件＋停止时刻NLL/trial＋选择NLL/trial，不含gamma正则。保存验证最低分模型，训练结束后才评估测试集。训练用真实注视历史回放，不把最终长度作为STOP输入。

当前正式拟合使用`--split-method trial --yaya-reveal-radius 2.4`：先筛选合法trial及Yaya mask条件的半径，再在每个数据集内部以seed1234随机划分70/15/15，整个trial的所有state共同分配，不按state拆分。Yaya20无半径字段，不额外过滤。checkpoint的config.data保存设置，split保存trial_uid名单，回放不重新随机划分。模拟及机制分析须沿用相同筛选人群。结果统一放在正式目录；旧session或tilted结果完整保存在bak中，不参加当前汇总。

## 模拟与分析

`simulate_trial()` 先中心观察，每个state输出三套决策概率。达到max_fixations立即进入choice；否则按STOP概率决定停止，继续时选择下一节点并更新belief。确定性策略用argmax，随机策略按概率抽样；两者都使用同一拟合模型。默认随机模拟、seed1234、max_fixations30。

模拟使用全部合法trial的同一任务节点价值和trial_uid，保存与processed数据相同的字段。机制分析只保留all口径，不另存test机制图；测试预测指标仍只来自测试集。模拟达到上限的终点作为截断，客观停止率和条件STOP诊断不把它当成自主停止。

模型内部指标包括节点熵减少、最终所选路径相对价值、STOP log-odds及每次belief更新产生的增量：

\[
\Delta z_t=z_t-z_{t-1},\qquad z_t-z_0=\sum_{k=1}^t\Delta z_k.
\]

没有时间项，所以这些变化全部来自belief。真实历史和模拟历史的belief均由模型推断，曲线不是猴子内部状态的直接测量；终点对齐是事后诊断，平均曲线也不代表每个trial都单调增加。客观指标定义及置信区间见[机制比较](mechanism_comparison.md)和[客观行为指标](observable_behavior_metrics.md)。

## 运行与结果

正式数据目录为 `data/bayesian_dynamic_decision/`，图片目录为 `figures/bayesian_dynamic_decision/`。唯一基准使用Xixi_mask_bhv四份、Yaya_mask_mvb四份，以及Xixi5_dedup、Yaya20_dedup，共十份。Xixi5直接使用现有processed文件。旧Yaya_mask_bhv和Xixi15不参加当前基准。schema为 `bayesian-dynamic-decision-node-choice-mlp-stop-v1`。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda --max-workers 3 --split-method trial --yaya-reveal-radius 2.4
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

run默认处理全部十份dedup数据，已有拟合与模拟跳过；`--overwrite`才覆盖。通过`--data-dir`和`--figure-dir`分别指定数据与图片根目录。

数据按数据集整理：`<dataset>/<dataset>_seed-1234.joblib`为拟合，`<dataset>/simulation/stochastic_maxfix-30_seed-1234.joblib`为随机模拟，`<dataset>/observable/`和`<dataset>/model_based/`为两类机制指标；综合表在`summary/`，训练历史保存在checkpoint中。

完整流程每份14张图，平铺于图片根目录的`<dataset>/`，综合图位于`summary/`。`summary/dataset_status.csv`记录十份结果的完成状态，`provenance/run.json`记录本轮配置与输入hash。Xixi使用BHV批次，Yaya使用新增MVB批次，不合并不同批次的trial。文件名前缀1.x为预测，2.x为参数，3.x为客观行为，4.x为模型内部机制。旧结构活动结果在新结果验证后删除；raw、processed和既有bak受保护。CLI、文件读写和配置位于scripts，模型不写本地路径。
