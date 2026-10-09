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

By default, rewards at different nodes are represented by independent categorical distributions, initialized with the same fixed prior $\pi$. A uniform prior, $\pi_k=1/6$, assigns equal probability to all reward categories.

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

Each trial begins at the central location. An initial observation from the center updates the current prior (fixed by default, optionally learned) to produce $b_0$.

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

The stopping mechanism is a differentiable evidence-accumulation model. At each belief state, the global state feature $x_t$ is mapped to a nonnegative drift increment:

$$
\Delta e_t=\mathrm{softplus}(f_{\mathrm{stop}}(x_t)).
$$

Within each trial, stopping evidence accumulates over time:

$$
E_t=\sum_{k=0}^{t}\Delta e_k.
$$

The boundary $B=\mathrm{softplus}(\rho_B)$ and temperature $\tau=\mathrm{softplus}(\rho_\tau)$ are learned positive parameters. The hazard is represented as two logits so the existing evaluation interface can still read continue/stop probabilities:

$$
a_{t,\mathrm{continue}}=0,\qquad
a_{t,\mathrm{stop}}=\frac{E_t-B}{\tau},
$$

$$
P(Z_t=\mathrm{stop})
=
\frac{\exp a_{t,\mathrm{stop}}}
{\exp a_{t,\mathrm{continue}}+\exp a_{t,\mathrm{stop}}}
=\sigma\left(\frac{E_t-B}{\tau}\right).
$$

Local and Linear compute the drift directly from $x_t$. The MLP uses a hidden layer that is independent from the fixation and choice readouts:

$$
h_t^{\mathrm{stop}}=\tanh(W_sx_t+c_s),\qquad
\Delta e_t=\mathrm{softplus}(w_e^\top h_t^{\mathrm{stop}}+c_e).
$$

STOP is a global state decision. It is not treated as a fifteenth fixation target and does not use the Local target-node bias features.

---

## 6. Path Choice

After exploration, the model uses the terminal belief and final fixation location to predict a choice among the 8 valid paths. If path $p$ has score $r_{T,p}$, its choice probability is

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

The stop objective uses the full stopping-time likelihood. The probability that trial $i$ stops at $T_i$ is

$$
P(T_i)
=
\left[
\prod_{t<T_i}
P(Z_{it}=\mathrm{continue})
\right]
P(Z_{iT_i}=\mathrm{stop}).
$$

The negative log-likelihood is

$$
\mathcal L_{\mathrm{stop}}
=
-\frac1B
\sum_{i=1}^{B}
\left[
\sum_{t<T_i}
\log P(Z_{it}=\mathrm{continue})
+
\log P(Z_{iT_i}=\mathrm{stop})
\right].
$$

This directly optimizes the stopping-time distribution. If a trial stops late, assigning high stop hazard at early states is penalized through $\log P(Z_{it}=\mathrm{continue})$.

An optional terminal margin can be added to separately encourage observed terminal states to cross the STOP boundary:

$$
\mathcal L_{\mathrm{terminal}}
=
\frac1B
\sum_{i=1}^{B}
\mathrm{softplus}(-a_{iT_i,\mathrm{stop}}).
$$

The default is $\lambda_{\mathrm{terminal}}=0$; experiments using this term set it explicitly.

### 7.3 Path Choice Loss

The negative log-likelihood of the final choices is

$$
\mathcal L_{\mathrm{choice}}
=-\frac1B\sum_i\log P(Y_i=c_i).
$$

Each trial's choice probabilities depend on its terminal belief and final fixation location.

### 7.4 Total Loss

The overall objective is

$$
\boxed{\mathcal L=\mathcal L_{\mathrm{fix}}
+\lambda_s\mathcal L_{\mathrm{stop}}
+\lambda_{\mathrm{terminal}}\mathcal L_{\mathrm{terminal}}
+\lambda_c\mathcal L_{\mathrm{choice}}+\lambda_\gamma\gamma}.
$$

The coefficients $\lambda_s=1.0$, $\lambda_{\mathrm{terminal}}=0.0$, $\lambda_c=1.0$, and $\lambda_\gamma=0.01$ control the stop loss, terminal margin, choice loss, and regularization strength, respectively.

Let $\theta_o=(q_{\mathrm{near}},a_{\mathrm{far}},\gamma)$ denote the observation parameters and $\theta_d$ collect all decision coefficients, weights, and intercepts. They are estimated jointly:

$$
(\hat\theta_o,\hat\theta_d)
=\underset{\theta_o\in\Theta_o,\,\theta_d}{\arg\min}\;\mathcal L(\theta_o,\theta_d).
$$

Here $\Theta_o$ is the admissible set of observation parameters. The confusion matrix $C$ and task geometry remain fixed. The prior $\pi$ is fixed by default and jointly optimized when `learn_prior` is enabled.
---

## 8. Closed-loop Simulation

A fitted model can be used as a complete single-trial agent. Given the 14 true node values, the model starts from the belief after the center observation. At each belief state, the model updates stopping evidence, converts it to a stop hazard, and then decides whether to continue or stop. If it continues, the fixation readout selects the next target and the same Bayesian update rule updates the belief. If it stops or reaches `max_fixations`, the choice readout selects the final path.

The package-level API is:

```python
model, geometry, result = load_fitted_model(path, device="cpu")
sim = simulate_trial(model, node_values, geometry, max_fixations=8, policy="deterministic")
```

With `policy="deterministic"`, STOP occurs when the hazard probability reaches 0.5, and fixation and choice use the maximum-probability action. With `policy="stochastic"`, STOP, fixation, and choice are sampled from their probabilities. The current simulator still uses the model's expected belief update and does not additionally sample perceptual noise.

Dataset simulation uses `scripts/descriptive/bayesian_dynamic_decision/simulate.py`. The script reads legal-choice trials with `choice_valid=True` without a train/test split, and writes a processed-style DataFrame with the same field names while replacing the simulated fixation and choice fields.

## 9. Eight-Path Joint Stopping and Choice

`JointCommitmentModel` retains the observation kernel and belief update above, but uses one vector of eight path scores for both stopping and path choice. A path reward is the sum of its three node values, $R_p\in\{3,\ldots,18\}$. Under the model's factorized node beliefs, exact enumeration gives

$$
A_{t,p}=2P(R_p\ge\theta_A\mid b_t)-1\in[-1,1].
$$

One integer aspiration threshold $\theta_A$ is shared across trials, times, and paths within a dataset. Separate fits for $\theta_A=4,\ldots,18$ are compared by validation predictive loss. The threshold itself is not optimized by gradient, while $A_{t,p}$ remains differentiable with respect to the beliefs.

The new state is $x_t=[\mu_{t,1:14},u_{t,1:14},\operatorname{onehot}_{15}(s_t),A_{t,1:8}]\in\mathbb R^{51}$. A separate MLP predicts the 14 fixation targets. Two modes produce path evidence:

$$
\text{state:}\quad E_t=f(x_t),
$$

$$
\text{increment:}\quad E_0=f_{\mathrm{init}}(x_0),\quad
E_t=E_{t-1}+g([x_{t-1},x_t])-g([x_{t-1},\tilde x_t]).
$$

$\tilde x_t$ keeps the current fixation location but uses the preceding belief features, making the increment zero when those features do not change. Each network has 16 `tanh` hidden units. Increments can be positive or negative.

The stopping boundary and both temperatures are fixed to one:

$$
h_t=P(\mathrm{stop}\mid t)=\sigma(\max_pE_{t,p}-1),\qquad
c_{t,p}=P(p\mid\mathrm{stop},t)=\operatorname{softmax}(E_t)_p.
$$

`max` is differentiable almost everywhere. The stopping and choice losses jointly train the eight scores. For a trial stopping at $T_i$ and choosing path $y_i$, the objective is

$$
\mathcal L=\mathcal L_{\mathrm{fix}}
-\frac1M\sum_i\left[\sum_{t<T_i}\log(1-h_{i,t})+\log h_{i,T_i}+\log c_{i,T_i,y_i}\right]
+0.01\gamma.
$$

$\mathcal L_{\mathrm{fix}}$ is the sum of fixation cross-entropies divided by $M\bar T_{\mathrm{train}}$. Training uses observed fixation histories and excludes padding. In simulation, the model first tests whether to stop. If it continues at `max_fixations`, the trial is marked as truncated and a path is still reported. Stochastic simulation samples a path from $c_t$; deterministic simulation takes the highest evidence path. `fit_joint.py` fits both modes, and `plot_joint.py` compares them with the old DDM baseline. The simulated dataset retains its original columns; stopping status is written to a separate CSV.

### Learned aspiration threshold and 43-feature ablation

The integer-threshold grid remains available for the original experiment. A new state-mode experiment jointly fits the aspiration threshold, belief parameters, fixation network, and path-evidence network. Because $R_p$ is discrete, the hard event $R_p\ge\theta_A$ has zero gradient with respect to a continuous threshold almost everywhere. The new experiment therefore uses a soft acceptance probability with fixed width one:

$$
A_{t,p}=2\sum_{r=3}^{18}P(R_p=r\mid b_t)\,
\sigma(r-\theta_A)-1,
\qquad \theta_A=4+14\sigma(\alpha).
$$

The trainable $\alpha$ starts at $\theta_A=11$ and is shared across all trials, times, and paths. Here $A$ is the acceptance probability under fixed logistic threshold noise, rather than the exact probability of a hard threshold event. The ablation removes the eight $A_{t,p}$ features and uses the original 43 state features. Both variants retain independent `tanh(16)` fixation and path-evidence networks, the same stopping-choice loss, and the same session split. `fit_joint_threshold_ablation.py` fits both variants, while `plot_joint_threshold_ablation.py` compares their held-out results and the learned threshold trajectory under a separate result schema.


## Causal fixation memory and leaky evidence candidates (2026-09-30)

`HistoryCommitmentModel` augments the 51 state features with 14 visited indicators,
14 completed-fixation counts divided by (elapsed count + 1), and log(1 + elapsed
count), yielding 80 inputs. Node means are mapped to (mean - 3.5)/2.5 using known
reward bounds. The initial center observation is not a node fixation. Neither
future gaze nor the observed endpoint enters any feature.

Independent 80→16(tanh) networks produce fixation logits and eight path scores U.
The state variant uses E_t=U_t. The leaky variant uses E_0=U_0 and
E_t=rho E_(t-1)+(1-rho)U_t, with rho=sigmoid(alpha), alpha initialized to zero.
Only decision evidence leaks; Bayesian beliefs do not. Hazard sigmoid(max(E)-1),
conditional choice softmax(E), and the full stopping-time likelihood are unchanged.
This candidate has no explicit diffusion noise and is not claimed to be optimal.

New experiments explicitly set config.task.layout="bhv", sharing the horizontal/
vertical terminal-node coordinates with BHV preprocessing. Historical configs
without layout retain the old tilted geometry. Node numbering and paths do not change.

The optimization/ scripts fit on training/validation only, freeze checkpoint hashes
before test evaluation, and compare ten common-random-number closed-loop simulations
(max_fixations=30). Real lengths above 30 are retained in an overflow bin; cap
terminations are recorded separately. This test split has been examined historically
and cannot be described as a fresh independent confirmation. Current exploration
is self-terminated, not fixed at 1.2 seconds; lower contrast means lower clarity.


The adaptive candidate replaces scalar retention by
rho_t=sigmoid(alpha + W_g[x_t,E_(t-1)]), with a bias-free 88→8 gate initialized
to zero. The same convex evidence update is used in training and simulation.
This is a gated-recurrence-inspired candidate, not an established neural mechanism
or a normative optimum. Four variants are compared across seeds 1234, 2345 and
3456; no best-seed selection is performed.

## Observation value candidate

`ObservationValueModel` in `planning.py` compares immediate expected path reward
(plus centered path preferences) against the expected value of another observation
minus positive sampling and distance costs. It supports one- and two-step receding
lookahead, including adaptive second targets and early stopping. Hypothetical
observations enumerate six foveal outcomes from the current belief; actual updates
retain the full peripheral kernel. This is a limited-planning approximation, not an
exact full-field or infinite-horizon optimum. A third candidate adds a causal-history
MLP residual to fixation logits only. STOP uses a sigmoid of the stop/continue value
difference, and choice uses softmax of path utility. Temperatures are learned and
positive. The loss is unchanged full stopping-time likelihood plus normalized
fixation CE, terminal choice CE and 0.01 gamma. No observed endpoint enters features.
See `observation_value_model.md` for equations, initialization and validation gates.

Planning excludes immediately repeated targets: deduplicated gaze events require
a target change. Returns after another target remain legal. The `leaky_mask`
control adds exactly this action mask to the previous history model, in both
training and simulation. Historical checkpoints default to the original action
space. Interrupted pre-mask pilot fits are excluded from model comparison.

`PathUtilityModel` is a separate risk-sensitive satisficing candidate. It computes the exact CARA certainty equivalent from factorized categorical beliefs, stops probabilistically when the best path utility exceeds a learned shared aspiration, and chooses via softmax. Risk, aspiration, temperatures, centered path preferences, observation parameters and the causal fixation MLP are trained jointly. This is a satisficing hypothesis, not optimal stopping. See the observation-value experiment document for details.

BeliefFilter optionally learns grouped categorical priors (`learn_prior=True`, `prior_groups`). Current candidates use three tree-depth groups, initialized from training-task category counts plus one pseudocount and jointly optimized by the behavioral loss. Validation/test rewards do not initialize the prior. Historical configs retain the fixed prior; replay and simulation both call `initial_prior()`.

The optional path-utility attention terms are shared nonnegative weights on the fraction of distinct inspected nodes on each path and membership of the current fixation in that path. They use only past gaze and saturate with unique coverage; revisiting an already inspected node does not increase coverage. STOP and choice still use the same path utilities.


## Sequence-memory candidates (2026-09-30)

`memory.py` contains `PosteriorCommitmentModel` and `RecurrentCommitmentModel`.
The former adds five categorical probabilities per node to the readout. The
latter uses a causal, unidirectional 16-unit GRU, optionally mixes a global gaze
policy with eight within-path policies weighted by current path evidence, or
preserves the existing leaky current-state evidence with a zero-initialized GRU
correction. A final control uses a separate current-state/GRU STOP MLP instead
of the maximum path score. Belief, learned priors, and all decision parameters
are jointly optimized by the unchanged stopping-time objective. Padding is
masked, and no future fixation, terminal time, or actual choice enters features.

These are mechanism tests, not established psychological explanations. See
`docs/sequence_memory_model.md` for the equations and validation protocol.

Across three fixed training seeds, the separate-STOP memory candidate modestly
improves test choice and terminal accuracy but reduces fixation accuracy. Its
all-task simulated count distribution has higher TV distance. It remains an
experimental alternative, not a replacement for the reference. Results and
limitations are recorded in [the experiment document](sequence_memory_model.md).
