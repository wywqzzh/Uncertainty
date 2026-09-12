# Descriptive Exploration 当前主模型

本文只描述当前代码中保留的真实数据 exploration 拟合流程。旧的多模型配置
已从当前主流程删除；如果旧结果文件中仍含旧字段，需要重新拟合。

## 1. 固定数据流程

每个 trial 固定执行：

1. 建立统一先验。
2. 用中心点 \(O\) 对 14 个节点做一次初始化观测更新。
3. 从第一眼开始预测真实 fixation。
4. 预测后用真实 fixation 对 14 个节点做贝叶斯更新。
5. 若开启遗忘，只遗忘未注视节点。

固定设定为：

- 单一观测噪声函数：中心初始化和后续注视共用同一组噪声参数。
- 第一眼进入 exploration likelihood。
- 连续变量使用原始尺度。
- 观测值直接使用真实 value。
- \(\mu_{\mathrm{prior}}=3.5\)。
- \(\sigma_{\mathrm{prior}}=5\)，不拟合。

## 2. 节点 Belief

任务有 14 个节点：

\[
\mathcal F=\{1,\ldots,14\}.
\]

每个节点维护独立高斯 belief：

\[
V_j\mid b_t\sim\mathcal N(\mu_{j,t},\sigma_{j,t}^2),
\qquad j=1,\ldots,14.
\]

路径只在 8 条合法三节点路径上计算：

\[
(1,3,7),(1,3,8),(1,4,9),(1,4,10),
(2,5,11),(2,5,12),(2,6,13),(2,6,14).
\]

路径 \(p\) 的均值和标准差为：

\[
\mu_p=\sum_{j\in p}\mu_j,
\qquad
\sigma_p=\sqrt{\sum_{j\in p}\sigma_j^2}.
\]

## 3. 观测噪声

当前观测噪声为 additive-power endpoint 形式。令

\[
e(a,j)=\frac{d(a,j)}{d_{\max}},
\qquad
0\le e(a,j)\le 1.
\]

优化器直接拟合 \(\log\sigma_{\min}\) 和 \(q\in[0,1]\)，并由上界
\(\sigma_{\max}^{\mathrm{cap}}\) 派生：

\[
\log\sigma_{\max}
=\log\sigma_{\min}
+q\left(\log\sigma_{\max}^{\mathrm{cap}}-\log\sigma_{\min}\right).
\]

观测标准差为：

\[
\sigma_{\mathrm{obs},j}(a)
=\sigma_{\min}
+(\sigma_{\max}-\sigma_{\min})e(a,j)^{\gamma_{\mathrm{obs}}}.
\]

\(\gamma_{\mathrm{obs}}\) 是否固定由 YAML 中该参数使用 `fixed` 还是 `bounds` 决定。

## 4. 贝叶斯更新

每次观测位置 \(a\) 后，对所有节点使用真实 value \(v_j\) 更新：

\[
\tau'_{j}=\frac{1}{\sigma_j^2}
+\frac{1}{\sigma_{\mathrm{obs},j}^2(a)},
\]

\[
h'_j=\frac{\mu_j}{\sigma_j^2}
+\frac{v_j}{\sigma_{\mathrm{obs},j}^2(a)}.
\]

\[
\sigma'_j=\sqrt{\frac{1}{\tau'_j}},
\qquad
\mu'_j=\frac{h'_j}{\tau'_j}.
\]

中心点 \(O\) 的初始化更新使用同一公式，但不触发遗忘。

## 5. 遗忘机制

遗忘是可选项。真实 fixation 完成贝叶斯更新后，当前注视节点保持不变，
其他节点向先验回退。

令先验自然参数为：

\[
\tau_0=\frac{1}{5^2},
\qquad
h_0=3.5\,\tau_0.
\]

对未注视节点：

\[
\tau_{\mathrm{new}}
=\tau_0+\rho(\tau-\tau_0),
\]

\[
h_{\mathrm{new}}
=h_0+\rho(h-h_0),
\]

\[
\sigma_{\mathrm{new}}=\sqrt{\frac{1}{\tau_{\mathrm{new}}}},
\qquad
\mu_{\mathrm{new}}=\frac{h_{\mathrm{new}}}{\tau_{\mathrm{new}}}.
\]

\(\rho\) 是 `retention`：\(\rho=1\) 表示无遗忘，\(\rho=0\) 表示未注视
节点回到先验。

## 6. Direct Policy

direct policy 在当前真实 belief 上直接给 14 个候选 fixation 打分：

\[
L_j
=\beta_v\mu_j+\beta_u\sigma_j
-\beta_d\,d_c(c_t,j)
+B_j.
\]

其中 \(c_t\) 是当前位置，\(d_c\) 是在 14 个候选节点内中心化后的欧氏距离。
若 YAML 将 `beta_uncertainty` 定义为 `fixed`，它不进入优化向量。

注视概率为：

\[
P(f_t=j\mid b_t)=
\frac{\exp L_j}{\sum_{k=1}^{14}\exp L_k}.
\]

## 7. Lookahead Policy

lookahead policy 只影响“预测下一眼”的打分，不改变真实 belief replay。
对每个候选节点 \(f\)，模型构造临时 belief，计算 \(Q(f)\)，然后丢弃临时 belief。
真实 belief 仍只用数据中的真实 fixation 更新。

### 7.1 Expected-value Lookahead

假设看 \(f\) 后得到期望观测，即观测值等于当前均值。临时 belief 更新后计算最佳路径均值：

\[
Q(f)=\max_p \mu_{p\mid f}^{\mathrm{temp}}.
\]

优势为：

\[
A(f)=Q(f)-\max_p\mu_p.
\]

### 7.2 Sigma-confidence Lookahead

该目标只问：如果看 \(f\) 使 \(\sigma_f\) 下降，模型对最佳路径会更确信多少。

临时 belief 中候选节点均值不变，方差按直接观测噪声下降：

\[
(\sigma_f^{\mathrm{temp}})^2
=
\left(
\frac{1}{\sigma_f^2}
+\frac{1}{\sigma_{\mathrm{obs},f}^2(f)}
\right)^{-1}.
\]

当前代码使用 path-margin confidence。对每条路径定义：

\[
S_p=\beta_{v,\mathrm{path}}\mu_p-\beta_{u,\mathrm{path}}\sigma_p.
\]

将路径分数转换为 softmax 概率，并取最大概率作为当前确信度：

\[
\pi_p(b)=\frac{\exp S_p}{\sum_q\exp S_q},
\qquad
C(b)=\max_p\pi_p(b).
\]

则

\[
A(f)=C(b^{\mathrm{temp}}_f)-C(b).
\]

最终 lookahead logits 为：

\[
L_f=\beta_q A(f)-\beta_d\,d_c(c_t,f)+B_f.
\]

## 8. Bias Features

`enabled_biases` 是唯一的 policy feature 开关，允许以下任意子集：

```text
distance, side, switch, class, tree
```

所有特征都在当前 14 个候选节点内中心化。中心化只改变共同常数，不改变
softmax 概率。

- `distance`：欧氏距离成本，贡献为 \(-\beta_d d_c\)。
- `side`：左侧 \(+0.5\)，右侧 \(-0.5\)。
- `switch`：第二眼以后换侧 \(+0.5\)，同侧 \(-0.5\)；第一眼全 0。
- `class`：class4 是隐式基线，class1/2/3 各有一个系数。
- `tree`：候选点是当前点后代为正树距离，否则为负树距离；第一眼全 0。

## 9. Exploration Loss

采用 teacher forcing。第 \(t\) 步使用当前 belief 预测下一眼真实 fixation，
随后才用真实 fixation 更新 belief：

\[
\mathcal L_{\mathrm{explore}}
=-\sum_{\mathrm{trial}}\sum_{t=1}^{T}
\log P(f_t^{\mathrm{data}}\mid b_{t-1}).
\]

拟合只最小化 exploration NLL。stopping 和 choice 仍是独立阶段；它们使用
exploration replay 产生的 belief 轨迹作为输入。

## 10. 当前可变配置

模型结构由 `ModelConfig` 显式给出：

- `enabled_biases`
- `forgetting`
- `policy`
- `lookahead_objective`
- `prior_mean`
- `prior_std`
- `sigma_max_cap`

每个参数是否固定以及自由参数的范围由 YAML `fit.parameters` 决定，不再使用
`fixed_beta_u`、`fixed_gamma_obs` 或代码内的 bound preset。配置示例见：

```text
scripts/descriptive/categorical_entropy_static_normalized.yaml
```
