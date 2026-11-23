# 均值−路径熵选择与两项确认STOP

当前`UnifiedPathModel`只保留无接受度版本，共629参数、float64。
Xixi和Yaya各联合拟合五个条件。这个版本从原两项确认模型中删除了choice接受度，
STOP保持策略加权节点确定性与路径最大确定性；原接受度分支及结果已清理。

## belief、注视和选择

保留14×6 categorical belief、中心观察、周边观测与可学习遗忘。
初始中心观察后为t=0；后续先遗忘，再按实际注视更新belief。详细更新见模型主文档。
注视仍为43→14线性，输入为14均值、14归一化节点熵、15维上一位置one-hot。

路径内三个节点的belief精确卷积得到16类总奖励分布D，奖励为3至18。

\[
\mu_{tp}=\sum_R R D_{tp}(R),\qquad
H^P_{tp}=-\frac{\sum_R D_{tp}(R)\log D_{tp}(R)}{\log16},
\]
\[
S_{tp}=\mu_{tp}-\lambda_H H^P_{tp},\qquad
\pi_{tp}=\operatorname{softmax}_p(S_t/\tau_c).
\]

正的熵系数与choice温度共享。不注册接受阈值、平滑参数或接受度系数。

## STOP

令节点熵Hᴺ除以log6，模型预测的下一眼分布为πᶠ：

\[
C_{N,t}^{\pi}=\sum_j\pi_t^f(j)(1-H^N_{tj}),\qquad
C_{P,t}^{\max}=1-\min_p H^P_{tp},
\]
\[
z_t=b+\eta_N(C_{N,t}^{\pi}-.5)+\eta_P(C_{P,t}^{\max}-.5),\qquad h_t=\sigma(z_t).
\]

两个正系数通过exp实现；bias自由学习。πᶠ来自模型预测，不使用真实下一眼。
无时间、探索收益或独立STOP网络；这不是DDM累积器。

\[
P_t(\mathrm{continue})=1-h_t,\quad
P_t(\mathrm{STOP},p)=h_t\pi_{tp},\quad
(1-h_t)+\sum_p h_t\pi_{tp}=1.
\]

## 拟合与结果

五gamma条件专属，q_near、a_far、遗忘和决策参数共享。seed1234、合法trial随机70/15/15；
Yaya mask仅reveal_radius=2.4，仅No mask TRAIN从9219均匀抽2088，验证和测试划分不变。
每次更新五条件各128trial、Adam lr.001、clip5、1000epoch、patience1000、每5轮验证。

\[
L_c=\frac{CE_{f,c}}{M\bar T_{{\rm TRAIN},c}}
-\frac1M\sum_i\left[\sum_{t<T_i}\log(1-h_{it})+\log h_{iT_i}+\log\pi_{iT_i,y_i}\right],
\quad L=\frac15\sum_cL_c+.01\operatorname{mean}_c\gamma_c.
\]

验证预测NLL选epoch；TEST未打开。以下是五条件等权VALIDATION指标，整体STOP先在各条件内
按所有有效state计算，再跨条件平均，终点STOP只计算真实终点。

| 指标 | Xixi | Yaya |
|---|---:|---:|
| 最佳epoch / 训练epoch | 975 / 1000 | 985 / 1000 |
| 注视top1 | 57.46% | 46.39% |
| 整体STOP top1 | 90.97% | 92.48% |
| 终点STOP top1 | 62.30% | 61.94% |
| choice top1 | 56.23% | 56.57% |
| 预测NLL | 3.79054 | 4.22899 |
| 模拟次数Wasserstein | .16921 | .38323 |
| 模拟次数TV | .07707 | .13029 |

两组均到预算上限，不称自然收敛。三seed模拟均无截断；W和TV为五条件、三seed等权平均。

结果保持原位：

```text
exploration/bayesian_dynamic_decision_unified_path/no_acceptance/
  xixi_bhv/forgetting/
  yaya_mvb/forgetting/
  summary/validation.csv
  summary/conditions.csv
  summary/1_validation_accuracy.png
```

每猴保留checkpoint、训练状态、回放、三seed模拟和62张PNG。
schema保持`bayesian-dynamic-decision-mean-entropy-confirmation-v1`，旧权重键不变。
保存配置中的`use_acceptance=False`用于识别现有checkpoint，不再作为可切换模型选项。
两个不参与计算的索引buffer保留，保证已有state和optimizer精确往返。

## 运行

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/run_no_acceptance.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/fit.py --group xixi_bhv --device cuda --smoke-test
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/analyze.py --group yaya_mvb --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/mechanism.py --checkpoint <checkpoint>
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/unified_path/run_no_acceptance.py --report-only
```

已有结果默认跳过拟合；另存使用--output；--resume恢复Adam与RNG。
默认Yaya仅reference TRAIN抽2088。各入口不依赖已删除的接受度版本。
analyze仅验证集，审查NumPy概率、回放及三seed随机模拟；最多30次注视，次数分布带为三seed范围。
mechanism默认复用缓存；均值轨迹的区间为session bootstrap 95%区间，停止后的trial退出后续时点。
report-only仅汇总保存的验证指标，不重新计算预测或模拟。
