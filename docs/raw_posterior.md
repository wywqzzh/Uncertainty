# 原始belief最优路径概率模型

## 定义

保留categorical belief更新、中心观察、周边观测和可学习遗忘。直接计算

\[
q_{t,p}=\mathbb E_{b_t}\left[\frac{\mathbf1(R_p=\max_kR_k)}{N_{\rm tie}}\right],
\qquad \pi_{t,p}=q_{t,p}.
\]

节点独立belief不意味着路径独立。`PathComparison`按树递推处理共享节点；
并列最优均分概率，四点Gauss积分精确积分最高七次的并列计数多项式。
不用采样，也不枚举6^14个配置。

\[
h_t=\sigma\left[b+w\operatorname{logit}(\max_pq_{t,p})\right],\quad w>0.
\]

continue概率为1-h，stop且选择路径p的概率为h*q_p，九种行为之和为1。
没有节点分布倾斜、choice温度、路径先验、接受函数、额外确定性项或信息收益。
注视保持43→14线性。

以log(q)适配现有CE和模拟接口；仅为数值稳定把零q截断到float64最小正正规数，
计算logit时把max(q)截断至[1e-12,1-1e-12]。这不是新增行为温度或先验。

模型类`RawPosteriorModel`复用已有mask、序列回放、loss和模拟接口；独立schema为
`bayesian-dynamic-decision-raw-posterior-v1`，旧模型和state键保持不变。
联合模型626参数：616注视参数、q_near/a_far/五gamma/遗忘共8个belief参数、两个STOP参数。

## 固定实验设置

- Xixi BHV五条件，Yaya MVB五条件；no mask单列为第五条件。
- 沿用合法trial、seed1234的70/15/15划分；Yaya mask仅r=2.4。
- Yaya仅reference TRAIN均匀抽2088，VALIDATION/TEST保持。与上一轮简化模型相同。
- 从头初始化，两GPU进程在RTX4090并行；float64、Adam .001、batch128/条件、clip5。
- 每组500轮，patience500，每5轮验证；按五条件等权预测NLL选checkpoint。
- loss为注视CE/(batch*TRAIN平均次数)+完整停止时刻NLL/trial+choice CE/trial+.01mean(gamma)。
- 仅TRAIN拟合、VALIDATION选模与诊断；TEST不打开。
- 完成后用选中checkpoint对同一批合法VALIDATION任务做三个seed闭环随机模拟，max_fixations=30。

结果另存`exploration/bayesian_dynamic_decision_raw_posterior/`。
仅汇总当前模型。跨模型比较需要注明预算和训练样本量：本模型500轮，
无接受度模型1000轮；联合DDM的Yaya reference TRAIN量也不同。

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/path_confidence/run_raw_posterior.py
```

单元测试覆盖精确概率、pi=q、626参数、padding、零次注视、loss、梯度、批量/单步一致性、
模拟复现、checkpoint往返及独立NumPy审查。原结果另做hash检查，不覆盖旧拟合。

## 500轮结果

两猴均完成500轮、验证选中第500轮，达到预算上限，不代表自然收敛。
下表为五条件等权的VALIDATION准确率（百分比），不是TEST结果，也不是合并事件加权准确率。

| 被试 | 模型 | 注视 | 整体STOP | 终点STOP | choice | 预测NLL |
|---|---|---:|---:|---:|---:|---:|
| Xixi | 原始q，pi=q | 58.74 | 84.03 | 13.22 | 44.37 | 5.05500 |
| Yaya | 原始q，pi=q | 51.74 | 87.81 | 10.90 | 51.47 | 5.35538 |

Xixi的choice从no mask的82.14%降至c0.0625的25.03%，
整体均值掩盖了低contrast条件的较差结果。

三seed模拟的次数均值接近真实数据，但分布更宽、早停和长尾偏多。
Xixi c0.0625真实/模拟均值6.72/6.66，标准差2.38/4.10；
Yaya c0.0625真实/模拟均值10.77/11.10，标准差2.82/5.99。
五条件、三个seed等权的Wasserstein距离为Xixi 1.366、Yaya 2.240。
新模型截断率分别为0和0.439%；Yaya c0.0625为0.867%。

两组学得memory_retention=1；STOP参数(b,w)分别为Xixi(-1.1054,1.4321)、
Yaya(-2.0311,1.3885)。概率计算可行，但终点STOP偏低、模拟分布过宽。
单seed、500轮结果不能证明所有类似机制均无效。

概率、梯度、mask、checkpoint与CUDA smoke test通过；独立NumPy概率审查最大误差6.66e-16。
三seed验证模拟与41张PNG（及对应PDF）完成，TEST未打开。
汇总为`summary/validation.csv`与`summary/1_validation_accuracy.png`；
每猴的`forgetting/validation/figs/summary/3.1_fixation_counts.png`展示五条件次数分布。
