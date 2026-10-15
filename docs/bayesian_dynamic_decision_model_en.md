# Bayesian Beliefs and Joint Decision Modeling

The task consists of 14 reward nodes and 8 valid paths, each containing 3 nodes. Each node takes one of 6 discrete reward values:

$$
\mathcal V=\{v_1,\ldots,v_6\}.
$$

Reward nodes are indexed by $1,\ldots,14$, and index $0$ denotes the central fixation location.

## 1. Belief Representation

For node $j$, let $b_j(k)$ denote the subjective probability that its reward belongs to category $k$:

$$
b_j(k)\geq0,\qquad \sum_{k=1}^{6}b_j(k)=1.
$$

Rewards at different nodes are represented by independent categorical distributions, initialized with the same fixed prior $\pi$. A uniform prior, $\pi_k=1/6$, assigns equal probability to all reward categories.

Two features summarize each node's belief for decision making: its **expected reward**, $\mu_j$, and **normalized entropy**, $u_j$:

$$
\mu_j=\sum_{k=1}^{6}v_kb_j(k),
$$

$$
u_j=-\frac{1}{\log6}\sum_{k=1}^{6}b_j(k)\log b_j(k).
$$

Here $u_j\in[0,1]$, with larger values indicating greater uncertainty. We use the convention $0\log0=0$.

---

## 2. Observation Model

When fixation is at location $s$, the observation kernel for node $j$ combines a foveal observation kernel with a uniform distribution, weighted by distance:

$$
K_{sj}(o,k)
=P(O_j=o\mid V_j=v_k,s)
=w(d_{sj})K^{\mathrm{near}}_{ok}
+[1-w(d_{sj})]\frac16.
$$

Here $d_{sj}$ is the distance from the fixation location to the node. The foveal kernel $K^{\mathrm{near}}_{ok}$ gives the probability of perceiving category $o$ when directly fixating a node whose true reward category is $k$. Its contribution is determined by $w(d_{sj})$; the uniform component, $1/6$, conveys no information about the true category. Columns index true reward categories $k$, and rows index internal observation categories $o$.

A single fixation affects all 14 nodes. More distant nodes generally receive a larger uniform component and therefore less informative observations. The distance weight and foveal kernel are defined below.

### 2.1 Effect of Distance on Observation Quality

Let $D$ be the maximum distance between task locations. The distance weight is

$$
w(d_{sj})
=a_{\mathrm{far}}+(1-a_{\mathrm{far}})
\left(1-\frac{d_{sj}}{D}\right)^\gamma.
$$

The two parameters have distinct roles:

- $a_{\mathrm{far}}$ controls how much visual information remains at the maximum distance.
- $\gamma>0$ controls how rapidly visual information declines with distance.

Direct fixation gives $w(0)=1$, whereas the maximum distance gives $w(D)=a_{\mathrm{far}}$.

### 2.2 Foveal Observation Kernel and Confusion Matrix

At the fixated node, observations follow the foveal kernel:

$$
K^{\mathrm{near}}_{ok}
=q_{\mathrm{near}}\mathbf1[o=k]
+(1-q_{\mathrm{near}})C_{ok}.
$$

The parameter $q_{\mathrm{near}}$ is the probability of correctly identifying the reward category under direct fixation, and $C$ is a fixed confusion matrix.

The confusion matrix satisfies

$$
C_{kk}=0,\qquad \sum_o C_{ok}=1.
$$

Each column of $K^{\mathrm{near}}$ is therefore a valid probability distribution.

The matrix $C$ is constructed from the similarity of multiscale visual features of the six reward shapes. Off-diagonal similarity weights are normalized within each column, assigning greater confusion probabilities to shapes that look more alike.

Both rows and columns follow the order **star, triangle, circle, semicircle, diamond, pentagon**. The current matrix is

$$
C\approx\begin{pmatrix}
0 & 0.227 & 0.164 & 0.248 & 0.200 & 0.175\\
0.190 & 0 & 0.161 & 0.167 & 0.154 & 0.145\\
0.165 & 0.194 & 0 & 0.181 & 0.195 & 0.270\\
0.235 & 0.188 & 0.170 & 0 & 0.195 & 0.154\\
0.218 & 0.201 & 0.211 & 0.225 & 0 & 0.255\\
0.193 & 0.191 & 0.294 & 0.179 & 0.257 & 0
\end{pmatrix}.
$$

---

## 3. Belief Updating

Let $b_j$ be the belief at node $j$ before an observation. Conditional on internal observation $o$, the Bayesian posterior is

$$
b_j^{(o)}(k)
=\frac{b_j(k)K_{sj}(o,k)}{\sum_{\ell=1}^{6}b_j(\ell)K_{sj}(o,\ell)}.
$$

Let $k_j^*$ denote the true reward category. Averaging the conditional posteriors using the observation probabilities under that true category gives

$$
b'_j(k)=\sum_{o=1}^{6}K_{sj}(o,k_j^*)\,b_j^{(o)}(k).
$$

This update marginalizes over the internal observation. Observations with zero probability contribute nothing to the update.

Each trial begins at the central location. An initial observation from the center updates the fixed prior to produce $b_0$.

The current belief $b_t$ and fixation location $s_t$ then determine the prediction for the next fixation, $s_{t+1}$, after which the belief is updated to $b_{t+1}$:

$$
b_t\longrightarrow s_{t+1}\longrightarrow b_{t+1}.
$$

After $T$ fixations, the terminal belief $b_T$ is used to predict path choice. Beliefs are updated recursively along the fixation history, with no additional forgetting mechanism.

---

## 4. Decision Models During Exploration

During exploration, the model predicts the next fixation from the current belief and fixation location. It assigns each candidate node $j$ a score $z_{t,j}$ and converts these scores into probabilities through a softmax:

$$
P(s_{t+1}=j)=\frac{\exp z_{t,j}}{\sum_{\ell=1}^{14}\exp z_{t,\ell}}.
$$

The initial location is $s_0=0$. The three decision models differ in how they compute these scores.

### 4.1 Local: Node Value, Uncertainty, and Spatial Biases

The Local model scores each candidate using its own reward information and its spatial relationship to the current fixation:

$$
z_{t,j}=\beta_v\mu_{t,j}+\beta_u u_{t,j}
+\boldsymbol\beta_b^\top\phi(s_t,j).
$$

The vector $\phi(s_t,j)$ contains the 12 bias features below. Write $s=s_t$, let $L_j$ equal 1 on the left and 0 on the right, let $y_j$ be the vertical coordinate, and let $\ell_{sj}$ be the number of edges on the shortest tree path. Indicator features are zero when their conditions are not met.

| Bias | Feature definition | Interpretation of a positive coefficient |
|---|---|---|
| Distance | $-d_{sj}$; zero for the current node and negative otherwise | Favors nearby nodes |
| Side | $2L_j-1$ | Favors nodes on the left |
| Side switching | $+1$ for the opposite side, $-1$ for the same side; zero from the center | Favors switching sides |
| Class 1 | 1 when $j\in\{1,2\}$ | Favors first-level nodes |
| Class 2 | 1 when $j\in\{3,4,5,6\}$ | Favors second-level nodes |
| Class 3 | 1 when $j\in\{7,10,11,14\}$ | Favors this group of leaf nodes |
| Signed tree distance | $+\ell_{sj}$ for descendants and $-\ell_{sj}$ for other distinct nodes; zero for the current node or from the center | Favors movement toward descendants while accounting for tree distance |
| Descendant | 1 when $j$ is a strict descendant of $s$ | Favors descendants of the current node |
| Ancestor | 1 when $j$ is a strict ancestor of $s$ | Favors returning to ancestors |
| Same level | 1 when $j\neq s$ and both nodes have the same depth | Favors other nodes at the same level |
| Left vertical direction | $L_j\operatorname{sign}(y_j)$ | Favors upper nodes on the left |
| Right vertical direction | $(1-L_j)\operatorname{sign}(y_j)$ | Favors upper nodes on the right |

Class 4, comprising leaf nodes $\{8,9,12,13\}$, is the reference category and has no separate coefficient.

The descendant, ancestor, and same-level features are all zero when starting from the center or fixating the current node again.

All candidate nodes share the same value, uncertainty, and bias coefficients.

### 4.2 Linear: Global Linear Readout

Every candidate node's score depends on the expected rewards and uncertainties of all 14 nodes, together with the current fixation location. These features form a 43-dimensional state vector:

$$
x_t=[\mu_{t,1:14},\;u_{t,1:14},\;\operatorname{onehot}_{15}(s_t)]
\in\mathbb R^{43}.
$$

The location encoding includes the center. Candidate scores are obtained by a linear mapping:

$$
z_t=W_ex_t+c_e,\qquad W_e\in\mathbb R^{14\times43}.
$$

Row $j$ of $W_e$ specifies how candidate node $j$ uses the full state vector. Different candidates can therefore apply different scoring weights to the same global state.

### 4.3 MLP: Global Nonlinear Readout

Each candidate's score likewise depends on all 14 nodes' expected rewards and uncertainties, as well as the current fixation location. The MLP transforms the same input $x_t$ into a shared hidden representation:

$$
h_t=\tanh(W_hx_t+c_h)\in\mathbb R^{16}.
$$

Here $W_h\in\mathbb R^{16\times43}$. Candidate scores are then computed as

$$
z_t=W_eh_t+c_e,\qquad W_e\in\mathbb R^{14\times16}.
$$

The MLP can thus capture nonlinear relationships among expected rewards, uncertainty, and fixation location when predicting the next fixation.

---

## 5. Stopping Decision

### 5.1 Independent State Readout

At every belief state, the model separately predicts whether to continue exploring or stop. Let $z_t\in\{\mathrm{continue},\mathrm{stop}\}$. The stopping probability is a binary softmax:

$$
P(Z_t=z)=\frac{\exp a_{t,z}}{\sum_{z'}\exp a_{t,z'}}.
$$

By default, STOP reads only a 28-dimensional summary of the current belief, without the previous-fixation one-hot:

$$
x_t^{\mathrm{stop}}=[\mu_{t,1:14},u_{t,1:14}]\in\mathbb R^{28}.
$$

Local and Linear use an independent linear layer $a_t=W_sx_t^{\mathrm{stop}}+c_s$, with $W_s\in\mathbb R^{2\times28}$. The MLP uses a hidden layer that is independent from the fixation and choice readouts:

$$
h_t^{\mathrm{stop}}=\tanh(W_sx_t^{\mathrm{stop}}+c_s),\qquad
a_t=W_zh_t^{\mathrm{stop}}+c_z.
$$

STOP is a global state decision. It is not treated as a fifteenth fixation target and does not use the Local target-node bias features.

Training and single-step simulation use the same STOP inputs. At a fixed belief, changing the previous fixation cannot change STOP probabilities. Fixation location still affects belief through the observation kernel. Optional PathInformation is excluded from the 28 STOP inputs. New configurations record `model.stop_input: belief` and use schema `bayesian-dynamic-decision-belief-stop-v1`. Historical checkpoints without this field retain their original state inputs when loaded for comparison.

Enabling `model.path_features` replaces the STOP input with the 16-dimensional path summary defined in Section 6.3.

### 5.2 Time Baseline and Belief Modulation

`model.stop_mode` accepts `independent` (default), `time_only` and `time_belief`. The latter two use a discrete-time hazard:

$$
h_{it}=P(T_i=t\mid T_i\ge t,b_{it})
=\sigma\bigl(g_t+f_\theta(x_{it}^{\mathrm{stop}})\bigr).
$$

$t$ counts completed node fixations, starting at zero after the center observation. Replay and simulation use identical indices. This is not elapsed milliseconds and does not use the unknown terminal length. `time_only` fixes $f=0$. `time_belief` uses an independent `28→16→2` network with a `tanh` hidden layer; the stop-minus-continue output defines $f$. Its output layer has no bias and starts with zero weights. Optional path features change the input to 16 dimensions. Location one-hot and VOI/IG are excluded from time-based STOP.

$g_t$ is a trainable logit table initialized strictly from TRAIN event counts $d_t=\#\{i:T_i=t\}$ and risk sets $n_t=\#\{i:T_i\ge t\}$:

$$
\hat h_t=\frac{d_t+0.5}{n_t+1},\qquad
g_t^{\mathrm{init}}=\log\frac{\hat h_t}{1-\hat h_t}.
$$

The table covers $0,\ldots,T_{\max,\mathrm{train}}$; later times reuse its final logit. A fixed smoothness penalty is added:

$$
\mathcal R_g=0.01\operatorname{mean}_t(g_{t+2}-2g_{t+1}+g_t)^2.
$$

Neither term is constrained to increase monotonically. Observation, fixation, choice and STOP parameters remain jointly trained. The time-only control tests how much the duration distribution alone explains; improved held-out likelihood is required to support an additional predictive contribution from belief. Common offsets of $g$ and $f$ are not fully identifiable, so the fitted baseline alone is not an estimate of a psychological time cost.

---

## 6. Path Choice

After exploration, the model predicts a choice among the 8 valid paths. By default, its input contains the terminal belief and final fixation location; with path features enabled, it uses only the path summary of the terminal belief. If path $p$ has score $r_{T,p}$, its choice probability is

$$
P(Y=p)=\frac{\exp r_{T,p}}{\sum_{q=1}^{8}\exp r_{T,q}}.
$$

### 6.1 Local and Linear

Both models use the same global linear choice rule, mapping the terminal 43-dimensional state $x_T$ to path scores:

$$
r_T=W_cx_T+c_c,\qquad W_c\in\mathbb R^{8\times43}.
$$

The choice readout has its own output weights and intercepts, separate from the exploration scoring parameters.

### 6.2 MLP

The MLP uses the same hidden layer as during exploration:

$$
h_T=\tanh(W_hx_T+c_h).
$$

Path scores are then given by

$$
r_T=W_ch_T+c_c,\qquad W_c\in\mathbb R^{8\times16}.
$$

The two stages share the hidden-layer parameters $W_h,c_h$ but have separate output weights and intercepts.

### 6.3 Optional Path Features for STOP and Choice

`CategoricalModel(path_features=True)` switches both STOP and choice to a 16-dimensional path input, ordered by `TaskGeometry.paths`. Under the existing independent-node belief assumption, each path $p$ has total-reward mean and posterior variance

$$
\mu_{t,p}^{\mathrm{path}}=\sum_{j\in p}\mu_{t,j},\qquad
v_{t,p}^{\mathrm{path}}=\sum_{j\in p}\left[\sum_{k=1}^6v_k^2b_{t,j}(k)-\mu_{t,j}^2\right].
$$

$$
x_t^{\mathrm{path}}=[\mu_{t,1:8}^{\mathrm{path}},v_{t,1:8}^{\mathrm{path}}]\in\mathbb R^{16}.
$$

Variance is computed from the full belief and cannot be recovered from node entropy. The calculation is differentiable and vectorized across batches, states and paths, without sampling.

Local and Linear use separate `16→2` STOP and `16→8` choice layers. The MLP gives each its own `16→hidden_size→output` network with a `tanh` hidden layer. Fixation retains its original node features, location inputs and readout. The path summary contains neither the location one-hot nor VOI/IG, and is separate from optional `PathInformation`.

`model.path_features` defaults to `false`, including when absent from a historical checkpoint. With it disabled, STOP retains its original input, choice retains its 43-dimensional state input, and MLP choice continues to share the fixation encoder. Use `--path-features` to enable it or `--no-path-features` to disable it:

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/fit.py \
  --readout linear --datasets Xixi_mask_bhv-c0.0625_dedup \
  --path-features --device cuda --smoke-test
```

The option leaves the loss unchanged; observation and all decision parameters remain jointly trained.

The timing script defaults to the saved Xixi c0.0625, $\alpha=0.7$ configuration and split: 3357 training trials and 791 validation trials. Each group runs 3 warmup epochs followed by 10 measured epochs, comparing path features off/on and 1/3 concurrent fits on the same GPU. Timing includes training and TRAIN/VALID evaluation every epoch; TEST is not evaluated and no fitted checkpoint is saved:

```bash
PYTHONPATH=src python scripts/descriptive/bayesian_dynamic_decision/benchmark.py --device cuda
```

Outputs are `summary.csv`, `epochs.csv` and `benchmark.json` under `exploration/bayesian_dynamic_decision_path_timing/`. Runtime estimates use 659 and 1500 epochs. The former only references the previous model's early stopping and does not predict the new model's stopping epoch; 1500 is the full training limit.

---

## 7. Loss

The model is fitted jointly to **fixation sequences**, **stopping times**, and **final path choices**, with a regularization term on the distance-decay parameter $\gamma$.

Consider $B$ trials, with $T_i$ fixations in trial $i$. Valid prediction times are indicated by $m_{it}=\mathbf1[t<T_i]$. Let $y_{it}=s_{i,t+1}$ be the observed next fixation and $c_i$ the observed final choice. The mean number of fixations per trial in the training set, $\bar T_{\mathrm{train}}$, is held fixed. The stopping target is continue for $t<T_i$ and stop for $t=T_i$.

### 7.1 Fixation Prediction Loss

The negative log-likelihood of the fixation sequences is

$$
\mathcal L_{\mathrm{fix}}
=-\frac{1}{B\bar T_{\mathrm{train}}}
\sum_{i,t:m_{it}=1}\log P(s_{i,t+1}=y_{it}).
$$

Only valid prediction times contribute to this loss.

### 7.2 Stopping Loss

The stop/continue objective averages each class separately and combines them with a configurable continue weight $\alpha$. Let
$\mathcal C=\{(i,t):t<T_i\}$ be the continue states and
$\mathcal S=\{(i,T_i):i=1,\ldots,B\}$ be the terminal stop states:

$$
\mathcal L_{\mathrm{stop}}
=
\alpha
\left[
-\frac{1}{|\mathcal C|}
\sum_{(i,t)\in\mathcal C}
\log P(Z_{it}=\mathrm{continue})
\right]
+
(1-\alpha)
\left[
-\frac1B
\sum_{i=1}^B
\log P(Z_{iT_i}=\mathrm{stop})
\right].
$$

`training.stop_continue_weight` sets $\alpha$; the stop weight is $1-\alpha$. The default $\alpha=0.5$ preserves the original class-balanced objective. Values 0.7, 0.8 and 0.9 increase the continue weight. Padding is excluded, and the continue term is zero when no continue states exist. This weighted objective is generally not the complete stopping-time likelihood; generated probabilities are checked through stochastic simulation.

Validation uses the same $\alpha$ in `weighted_stop_nll_mean`. Epoch selection sums fixation NLL, weighted STOP NLL and choice NLL. Balanced STOP NLL and class-specific accuracies remain available for comparisons. Checkpoints without the setting use $\alpha=0.5$.

Time-based STOP instead uses the complete stopping-time likelihood without $\alpha$ weighting:

$$
\mathcal L_{\mathrm{stop}}^{\mathrm{time}}
=-\frac1B\sum_{i=1}^{B}\left[
\sum_{t=0}^{T_i-1}\log(1-h_{it})+\log h_{iT_i}\right].
$$

A zero-fixation trial contributes only $-\log h_{i0}$; padding is excluded. The total objective substitutes this STOP loss and adds $\mathcal R_g$, leaving other coefficients unchanged. Validation selection sums fixation NLL per event, STOP NLL per trial (`stopping_time_nll_mean`) and choice NLL per trial. Only validation selects the epoch; the test set is evaluated afterward.

`time_stop/run.py` reuses the node-belief linear reference configuration and session split, fitting `time_only` and `time_belief` from scratch concurrently. Fixation and choice remain linear, the STOP residual uses its independent small MLP, and path features are disabled. Each fit is followed by stochastic simulation (up to 30 fixations) and mechanism analysis under `exploration/bayesian_dynamic_decision_time_stop/time_only/` and `time_belief/`. `time_stop/compare.py` compares test accuracy, full stopping-time NLL, hazard calibration, and generated duration distributions on all and held-out trials. Test distributions are not used for tuning.

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/time_stop/run.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/time_stop/compare.py
```

### 7.3 Path Choice Loss

The negative log-likelihood of the final choices is

$$
\mathcal L_{\mathrm{choice}}
=-\frac1B\sum_i\log P(Y_i=c_i).
$$

Each trial's choice probabilities depend on its terminal choice input. With path features enabled, this input does not directly include the final fixation location.

### 7.4 Total Loss

The overall objective is

$$
\boxed{\mathcal L=\mathcal L_{\mathrm{fix}}
+\lambda_s\mathcal L_{\mathrm{stop}}
+\lambda_c\mathcal L_{\mathrm{choice}}+\lambda_\gamma\gamma}.
$$

The coefficients $\lambda_s=1.0$, $\lambda_c=0.3$, and $\lambda_\gamma=0.01$ control the stop loss, choice loss, and regularization strength, respectively.

The current linear baseline and STOP-weight experiments use the clean CE setting: $\lambda_s=\lambda_c=1$, zero fixation-surrogate weight and $\lambda_\gamma=0.01$. `fit.py --reference-fit` reuses a baseline checkpoint's configuration and session split, then jointly fits all parameters from scratch with the same seed. It does not load the fitted baseline weights. `--stop-continue-weight` changes only $\alpha$.

New fits always use belief-only STOP, including fits initialized from a historical reference configuration. `stop_weight/run.py` defaults to $\alpha=0.70,0.74,0.78,0.82,0.86,0.90$ with at most three concurrent GPU fits, saved under `exploration/bayesian_dynamic_decision_belief_stop/alpha-<alpha>/`. Each fit is followed by stochastic simulation (up to 30 fixations), diagnostic plots and mechanism comparisons. All settings are reported; test metrics are not used to select $\alpha$.

Let $\theta_o=(q_{\mathrm{near}},a_{\mathrm{far}},\gamma)$ denote the observation parameters and $\theta_d$ collect all decision coefficients, weights, and intercepts. They are estimated jointly:

$$
(\hat\theta_o,\hat\theta_d)
=\underset{\theta_o\in\Theta_o,\,\theta_d}{\arg\min}\;\mathcal L(\theta_o,\theta_d).
$$

Here $\Theta_o$ is the admissible set of observation parameters. The prior $\pi$, confusion matrix $C$, and task geometry remain fixed.
---

## 8. Closed-loop Simulation

A fitted model can be used as a complete single-trial agent. Given the 14 true node values, the model starts from the belief after the center observation. At each belief state, the STOP readout decides whether to continue or stop. If it continues, the fixation readout selects the next target and the same Bayesian update rule updates the belief. If it stops or reaches `max_fixations`, the choice readout selects the final path.

The package-level API is:

```python
model, geometry, result = load_fitted_model(path, device="cpu")
sim = simulate_trial(model, node_values, geometry, max_fixations=8, policy="deterministic")
```

With `policy="deterministic"`, STOP, fixation, and choice all use the maximum-probability action. With `policy="stochastic"`, all three are sampled from their softmax probabilities. The current simulator still uses the model's expected belief update and does not additionally sample perceptual noise.

Dataset simulation uses `scripts/descriptive/bayesian_dynamic_decision/simulate.py`. The script reads legal-choice trials with `choice_valid=True` without a train/test split, and writes a processed-style DataFrame with the same field names while replacing the simulated fixation and choice fields.

The dataset simulation script defaults to `--policy stochastic`. Mechanism comparisons default to data in `simulations/stochastic_maxfix-30_seed-1234/`, using at most 30 fixations and random seed 1234. The deterministic policy remains available through `--policy deterministic`.

## Task geometry configuration

Mask/BHV datasets use `task.layout="bhv"`, sharing the horizontal/vertical leaf coordinates with fixation extraction. Other datasets retain the `tilted` layout. The layout is saved in the fit configuration and reused for replay, plots and simulation. Legacy checkpoints without a layout retain `tilted`, preserving their observation distances. Exploration duration is subject-controlled; lower contrast means less clear images.
