# 三种归一化 choice 与共同确认 STOP（2026-11-25）

## Xixi四mask逐条件独立拟合（2026-11-26）

用户授权四mask×三choice结构共12组独立完整拟合，不包含No mask或Yaya。
入口`--partition individual --run-all --monkey xixi`，逐条件入口为c1/c0.25/c0.125/c0.0625。
每份只保留对应条件的原TRAIN/VALIDATION划分，观测q_near/a_far/gamma、记忆及全部读出均独立。
三种结构每份625/629/651参数；不改变数学、loss或归一化，沿用原schema。
seed1234、batch128、lr.001、500轮、patience501、每5轮验证，均从头初始化；最多三个GPU进程。
各条件每轮更新数为ceil(该条件TRAIN量/128)，与原四条件均衡联合的每轮统一更新数略有不同。
只按VALIDATION损失选epoch，TEST不打开。结果另存
`exploration/bayesian_dynamic_decision_choice_confirmation_individual/xixi/c*/{variant}/`。
每组自动模拟三个seed并画图，完整汇总在summary；原12份分组拟合保持不变。

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/choice_observation.py \
  --partition individual --monkey xixi --run-all --parallel 3 --max-epochs 500 --device cuda
```

完成后，`plot_choice_parameters.py --compare-individual`读取本轮12份与原Xixi mask三份
checkpoint，逐条件核对划分，输出验证准确率和观测函数对照；不重新预测或打开TEST。
`summary/independent_vs_joint_conditions.csv`保留逐条件数值，means文件按四条件等权汇总。
独立拟合的参数总数应计四份之和，不能只按一份625/629/651与联合模型比较。

12组均完成500轮，最多三个GPU进程，总耗时约41分钟；以下按四条件等权，均为VALIDATION：

| choice结构 | 注视top1 | 整体STOP | 终点STOP | choice top1 | 验证NLL |
|---|---:|---:|---:|---:|---:|
| 路径均值−熵 | 58.11% | 92.35% | 63.53% | 54.29% | 3.81420 |
| 六深度权重 | 58.27% | 92.34% | 62.97% | 54.83% | 3.75957 |
| 节点权重 | 58.38% | 92.42% | 62.73% | 56.87% | 3.71181 |

相对原四mask联合：注视增加0.61/0.54/0.64个百分点，choice增加1.44/1.32/1.73个百分点，
终点STOP增加1.15/1.12/0.98个百分点；整体STOP下降0.06/0.07/0.04个百分点。
c1的注视和choice改善较明显，中间两个contrast差别较小；并非逐条件所有指标都提高。
四份独立模型参数总数2500/2516/2604，对应联合628/632/654，不能直接解释为机制优势。
选中epoch：c1为490/490/495，c0.25均495，c0.125均490，c0.0625均500。
36次配对随机模拟无截断；条件与seed等权平均次数6.593/6.646/6.677，真实6.512。
次数分布Wasserstein由联合0.169/0.194/0.205变为独立0.192/0.219/0.233，略有变差。
111张PNG和2张对照PDF已生成；准确率、观测曲线和代表性次数图已视觉检查。
checkpoint回放与所存验证指标一致，划分逐项核对，TEST未打开；代码测试与三种GPU smoke通过。

### 用户授权的固定checkpoint测试集比较（2026-11-26）

上述验证流程完成后，用户明确要求测试准确率比较。入口
`choice_observation.py --test-compare-individual --device cuda`只读取已经选定的15份checkpoint
（原四mask联合3份＋独立12份），在读取TEST前固定其哈希及best_epoch；不拟合、不重新选模。
两种方案每个模型均为相同2890个TEST trial、18613次注视，TRAIN/VALIDATION/TEST互斥。
逐条件预测、指标、trial ID和来源清单另存新目录`test_comparison/`；原fit、验证分析和模拟不修改。
这是上述“TEST未打开”之后的显式授权评估，不能再将本批TEST视为未曾查看。

以下为四mask条件等权的TEST结果，每格为原联合→独立：

| 模型 | 注视top1 | 整体STOP | 终点STOP | choice top1 | 测试预测NLL |
|---|---:|---:|---:|---:|---:|
| 路径均值−熵 | 56.82→57.14% | 92.36→92.09% | 63.10→63.38% | 53.71→54.68% | 3.87604→3.90664 |
| 六深度权重 | 56.86→57.18% | 92.24→92.03% | 62.34→62.75% | 53.67→54.29% | 3.84855→3.87153 |
| 节点权重 | 56.88→57.21% | 92.27→92.07% | 62.03→62.30% | 54.74→55.67% | 3.82317→3.83114 |

独立拟合的准确率收益较验证集小；整体STOP下降，预测NLL也略变差，不能认定全面优于联合拟合。
`test_comparison/conditions.csv`为24行逐条件明细，`means.csv`为等权汇总，
`differences.csv`为独立减联合（概率单位，不是百分点）。评估前后所有checkpoint哈希一致。

保留路径均值−熵、六个深度权重、14个节点权重三种choice结构，均使用原观测核和共同两项确认STOP。
每种结构分别拟合Xixi mask、Xixi No mask、Yaya mask、Yaya No mask，共12份完整500轮结果。
结果位于`exploration/bayesian_dynamic_decision_choice_confirmation_standard/`。

## 观测与价值尺度

保留14×6 categorical belief、中心观察、周边观测和可学习遗忘，复用`ContrastBeliefFilter`：

\[
g_c(d)=a_{\rm far}+(1-a_{\rm far})(1-d/D)^{\gamma_c},
\]

\[
K_c(o\mid v,d)=g_c(d)K_{\rm near}(o\mid v)+(1-g_c(d))/6.
\]

近处核的正确类别概率是共享的\(q_{\rm near}\)，错误类别按现有confusion矩阵分配。
直接注视节点d=0自然使用近处核；初始中心观察也按距离更新全部节点。
\(D\)为实际BHV几何中的最大距离，末端边水平/垂直。
四mask条件内仅\(\gamma_c\)条件专属；\(q_{\rm near}\)、\(a_{\rm far}\)、记忆保持率和读出参数共享。
No mask使用另一套独立模型，不与c1合并。没有额外的周边强度参数。

节点和路径价值都归一化到[-1,1]：

\[
\widetilde\mu_j=(\mu_j-3.5)/2.5,\qquad
\widetilde\mu_p=(\mu_p-10.5)/7.5
=\frac13\sum_{j\in p}\widetilde\mu_j.
\]

只变换读出的均值；节点奖励标签1–6、路径奖励标签3–18及概率分布不变。
节点熵\(H_j\)除以\(\log6\)，路径熵\(H_p\)除以\(\log16\)，价值归一化不改变熵。

## 三套choice与相同的注视、STOP

注视为43→14线性读出，有bias：14个归一化节点均值、14个节点熵、15维上一位置one-hot。
选择均为八类softmax，不加路径bias：

\[
S_p^{\rm path}=(\widetilde\mu_p-\lambda_H H_p)/\tau,
\]

\[
S_p^{\rm depth}=\sum_{d=1}^3(\alpha_d\widetilde\mu_{p_d}-\lambda_d H_{p_d}),\qquad
S_p^{\rm node}=\sum_{j\in p}(\alpha_j\widetilde\mu_j-\lambda_jH_j).
\]

路径分布由三个节点belief精确卷积得到；价值权重、熵惩罚和温度为可学习正数。
节点权重模型每个节点一对参数，六权重模型同一深度共享一对参数。

三者使用同一STOP公式：

\[
C_N=\sum_j\pi_{\rm fix}(j)(1-H_j),\qquad C_P=1-\min_pH_p,
\]

\[
z=b+\eta_N(C_N-0.5)+\eta_P(C_P-0.5),\qquad
P(\mathrm{stop})=\sigma(z),\quad P(\mathrm{continue})=1-\sigma(z).
\]

\(\eta_N,\eta_P>0\)。策略来自模型预测，不读取真实下一眼，不截断梯度。
不含时间、接受度、探索收益、额外STOP网络或扩散。观测、注视、STOP和choice联合优化。
mask参数量依次为628、632、654；No mask为625、629、651。

## 数据、loss与选模

只用合法路径trial；seed1234，trial随机70/15/15划分，三模型使用相同trial。
Yaya mask仅reveal_radius=2.4；本实验No mask使用完整TRAIN，不降采样。
每次更新从每个mask条件取128个trial，四条件等权；较小条件用完重新打乱。
No mask单独拟合。每个条件的loss：

\[
L_c=\frac{\sum_i\sum_{t<T_i}-\log\pi_{i,t}(f_{i,t+1})}{M\bar T_{c,\mathrm{train}}}
+\frac1M\sum_i\left[\sum_{t<T_i}-\log(1-h_{i,t})-\log h_{i,T_i}
-\log P(y_i\mid b_{i,T_i})\right].
\]

无gamma惩罚、类别均衡、margin或额外注视偏置。padding不进loss；零次注视仍训练STOP和choice。
float64、Adam lr0.001、clip5、500轮、patience501，每5轮验证。
选模分数为条件等权的注视NLL/事件＋停止时刻NLL/trial＋choice NLL/trial；TEST未打开。

从头初始化时，注视均值权重乘2.5，bias加原权重和的3.5倍；节点choice初始价值权重2.5，
路径choice初始熵系数和温度均1/7.5。这保持初始预测概率，不继承旧拟合参数。
保存末轮model、Adam、RNG与历史供续训；分析使用验证选中的最佳checkpoint。

## 完成结果

12组均完成500轮，最优轮次为495或500。下表为验证准确率（%），mask为四条件等权平均；
整体STOP包含continue和terminal state。30个条件验证和90次三seed模拟已完成，无max30截断。
生成184张PNG及两份参数汇总PDF；TEST未打开。

| 被试 | 条件组 | choice结构 | 注视Top1 | 整体STOP | 终点STOP | choice Top1 |
|---|---|---|---:|---:|---:|---:|
| Xixi | mask | 路径均值−熵 | 57.50 | 92.41 | 62.38 | 52.85 |
| Xixi | mask | 六权重 | 57.73 | 92.41 | 61.86 | 53.51 |
| Xixi | mask | 节点权重 | 57.74 | 92.46 | 61.75 | 55.14 |
| Yaya | mask | 路径均值−熵 | 51.05 | 94.07 | 60.61 | 52.08 |
| Yaya | mask | 六权重 | 51.30 | 94.15 | 59.96 | 52.82 |
| Yaya | mask | 节点权重 | 51.52 | 94.27 | 59.61 | 55.00 |
| Xixi | No mask | 路径均值−熵 | 65.88 | 85.61 | 67.41 | 83.26 |
| Xixi | No mask | 六权重 | 64.10 | 85.79 | 64.29 | 83.04 |
| Xixi | No mask | 节点权重 | 64.59 | 85.79 | 64.06 | 82.59 |
| Yaya | No mask | 路径均值−熵 | 44.25 | 87.97 | 69.59 | 74.19 |
| Yaya | No mask | 六权重 | 43.87 | 88.16 | 70.65 | 75.56 |
| Yaya | No mask | 节点权重 | 43.37 | 88.04 | 68.88 | 76.01 |

两猴低contrast（.25/.125/.0625）的gamma仍接近，观测曲线几乎重合。
保留原核是简化选择，不意味着感知机制已得到独立验证。

## 入口、输出与核验

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/choice_observation.py \
  --run-all --max-epochs 500 --parallel 3 --device cuda
```

默认即本目录。已完成任务跳过；有训练状态的任务精确续训。
单项选择`--monkey xixi/yaya --partition mask/no_mask --variant path_entropy/depth_weights/node_weights`。
支持`--smoke-test`、`--resume`、`--analyze-only`、`--report-only`。
不提供观测模式、价值尺度或STOP开关；配置中`observation_mode=standard`、`normalize_values=True`
仅用于识别保存结构。其他模式、未归一化或缺失STOP的配置会被拒绝。
保留schema `bayesian-dynamic-decision-normalized-standard-choice-confirmation-stop-v1`、类路径与state键。

每组目录`{monkey}/{partition}/{variant}/`包含checkpoint、训练状态、验证缓存、三seed配对模拟及图。
`summary/validation_means.csv`和`validation_conditions.csv`分别为组均值与逐条件指标，
`simulation_metrics.csv`为模拟统计。模拟只输入任务奖励，闭环生成注视、STOP和choice；
seed1234/1235/1236、max_fixations30。注视次数分布阴影为三个seed范围，不是置信区间。

`plot_choice_parameters.py`默认读取本目录，输出到`summary/parameters/`。
观测函数和choice参数各一张PNG/PDF，并附参数、曲线及来源SHA256表。
曲线为正确类别概率，黑点为d=0的q_near，灰线为1/6；价值权重为正、熵惩罚为负。
参数图显示点估计，不代表拟合不确定性。已有参数CSV中的kappa=1是旧导出的固定乘数，
不是可学习参数；以后导出不再包含此列。本次清理不重写保留结果。

`--information-criteria-only`读取TRAIN计算描述性AIC/BIC，不拟合、不选模、不打开TEST。
使用未加权的注视、完整停止时刻和choice对数似然；BIC主要样本单位为trial，事件数作为敏感性参考。
checkpoint由加权训练和验证选模得到，不是严格MLE，不能把AIC/BIC当成严格模型证据。

## 清理记录

已删除这三种归一化模型的条件周边强度分支、12份拟合/模拟/图及新旧比较表，
共用的choice、STOP、模拟、绘图和监控入口现仅服务原观测核。未保留旧schema加载或兼容入口。
旧版未归一化去接受度模型与注视揭示观测实验也已清理；本文件的12份归一化拟合保持原值。
旧非归一化无STOP/有STOP六种设置、24份拟合及专属入口也已删除，不恢复。
清理不重新拟合或读取TEST；保留模型回放、loss、固定seed模拟和保存文件须保持原值。
本次核验：260项测试、六种GPU小批量拟合、三个CLI帮助及12份参数图生成通过；
12个保留模型/30个条件的回放、loss、单步和固定seed模拟逐元素相同，597个保留结果文件
的SHA256及3134个受保护数据/图片文件的大小和修改时间均未变化。

2026-11-28删除五条件联合共享观测及条件专属观测两组试验（共6份拟合），
对应入口、分支、TEST比较与图表同步删除。保留12份分组拟合与12份Xixi独立mask拟合，
权重、划分、预测和模拟均不改写。仅mask、no_mask及四个独立mask条件可用于此入口。
