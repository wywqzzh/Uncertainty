# Bayesian Dynamic Decision Model

## Architecture

The model jointly learns a no-forgetting Bayesian belief filter, fixation decisions, stopping decisions and terminal path choices in `torch.float64`. Fixation/choice support `local`, `linear` and `mlp`; all three use the same time-plus-belief STOP network.

| Readout | Fixation | Choice | STOP |
|---|---|---|---|
| linear | 43→14 linear | 43→8 linear | independent 28→16→2 MLP + time table |
| local | shared linear score on 14 target features | 43→8 linear | same |
| mlp | 43→16 tanh→14 | shared fixation encoder, then 16→8 | same |

The retained fit is linear on `Xixi_mask_bhv-c0.0625_dedup`. External task nodes are 1..14; geometric index 0 is the center. `TaskGeometry.paths` defines the eight ordered three-node paths. Reward categories are 1..6.

State $b_t$ follows $t$ node fixations; $b_0$ already incorporates the center observation. Trials may have different lengths $T_i$. Padding repeats the terminal belief and contributes no loss. The retained checkpoint and default fitting configuration use `scale=1.0, layout=tilted`; cleanup preserves this geometry.

## Observation and Belief Update

For eccentricity $d$ and maximum task distance $d_{\max}$:

$$
w(d)=a_{\mathrm{far}}+(1-a_{\mathrm{far}})(1-d/d_{\max})^\gamma,
$$

$$
K_d(o\mid v)=w(d)[q_{\mathrm{near}}\mathbf1[o=v]+(1-q_{\mathrm{near}})C_{ov}]
+\frac{1-w(d)}6.
$$

The fixed confusion matrix $C$ has zero diagonal and column sums one. Prior, confusion and parameter settings are defined by `BELIEF` in `scripts/descriptive/bayesian_dynamic_decision/common.py`.

| Parameter | Initial value | Bounds |
|---|---:|---|
| q_near | 0.894173534389064 | [0.2269980568787163, 1] |
| a_far | 0 | [0, 1] |
| gamma | 5.323548782078812 | [0.05, 100] |

Training parameters are $q_{\mathrm{near}},a_{\mathrm{far}},\log\gamma$, projected to their bounds after each update. For each node, observation-conditioned posteriors are enumerated and averaged using the true-value observation kernel:

$$
\widehat b_j^o(v)=\frac{b_j(v)K_j(o\mid v)}{\sum_u b_j(u)K_j(o\mid u)},\qquad
b'_j(v)=\sum_oK_j(o\mid V_j^{\mathrm{true}})\widehat b_j^o(v).
$$

This expected update is shared by replay and simulation; perceptual noise is not additionally sampled. Each center/node observation updates all fourteen nodes according to distance.

## Features and Decisions

$$
\mu_{t,j}=\sum_{k=1}^{6}k b_{t,j,k},\qquad
u_{t,j}=-\frac{\sum_k b_{t,j,k}\log b_{t,j,k}}{\log6},
$$

$$
x_t=[\mu_{t,1:14},\nu_{t,1:14},\operatorname{onehot}_{15}(s_t)]\in\mathbb R^{43}.
$$

$s_0=0$; later $s_t$ is the last completed fixation. Fixation logits produce a fourteen-class softmax; choice logits at $T_i$ produce an eight-class softmax.

Local target features are mean, normalized entropy, negative distance, target side, side switch, three node classes, tree distance, descendant, ancestor, same level, and left/right vertical direction: fourteen features with shared linear weights.

STOP excludes the location one-hot and uses an independent encoder:

$$
h_t=\tanh(W_1x_{t,1:28}+c_1),\qquad a_t=W_2h_t,
$$

with $W_1\in\mathbb R^{16\times28}$ and $W_2\in\mathbb R^{2\times16}$. The output layer has no bias and starts with zero weights. The shared trainable time table covers $0,\ldots,T_{\max,\mathrm{train}}$; later counts reuse its final value.

$$
z_{t,\mathrm{continue}}=a_{t,\mathrm{continue}},\qquad
z_{t,\mathrm{stop}}=a_{t,\mathrm{stop}}+g_t,
$$

$$
P(\mathrm{stop}_t)=\sigma(g_t+a_{t,\mathrm{stop}}-a_{t,\mathrm{continue}}).
$$

Time means completed fixation count, not milliseconds or accumulated evidence. Initial logits use TRAIN event counts $d_t=\#\{i:T_i=t\}$ and risk sets $n_t=\#\{i:T_i\ge t\}$ only:

$$
\widehat h_t=\frac{d_t+0.5}{n_t+1},\qquad
g_t^{\mathrm{init}}=\log\frac{\widehat h_t}{1-\widehat h_t}.
$$

The time table remains trainable. Common offsets between the baseline and belief residual are not fully identifiable; the baseline alone is not an estimate of psychological time cost.

## Joint Loss and Fitting

For batch size $B$, fixation target $y_{it}$, terminal path $c_i$, hazard $p_{it}$ and fixed TRAIN mean fixation count $\bar T_{\mathrm{train}}$:

$$
\mathcal L_{\mathrm{fixation}}
=-\frac{\sum_i\sum_{t<T_i}\log P(y_{it}\mid b_{it},s_{it})}{B\bar T_{\mathrm{train}}},
$$

$$
\mathcal L_{\mathrm{stop}}
=-\frac1B\sum_i[\sum_{t<T_i}\log(1-p_{it})+\log p_{iT_i}],
\qquad
\mathcal L_{\mathrm{choice}}=-\frac1B\sum_i\log P(c_i\mid b_{iT_i},s_{iT_i}),
$$

$$
\mathcal L=\mathcal L_{\mathrm{fixation}}+\mathcal L_{\mathrm{stop}}+\mathcal L_{\mathrm{choice}}
+0.01\gamma+0.01\operatorname{mean}_t(g_{t+2}-2g_{t+1}+g_t)^2.
$$

Every active state contributes one binary CE term: continue before $T_i$, stop at $T_i$. There is no class balancing or terminal margin. A zero-fixation trial trains only STOP and choice; smoothing is zero for tables shorter than three entries.

Only `choice_valid=True` trials are used. Sorted sessions are split approximately 70/15/15; a session never crosses subsets. Defaults are seed 1234, Adam learning rate 0.001, batch 128, up to 1500 epochs, patience 100, gradient clipping 5 and relative improvement threshold $10^{-6}$.

Epoch selection uses validation fixation NLL per event + stopping-time NLL per trial + choice NLL per trial, excluding regularization. The test set is evaluated afterward. Fitting starts from initialization and does not require historical checkpoints.

## Results, Simulation and Analysis

The sole schema is `bayesian-dynamic-decision-time-belief-v1`. The retained linear fit is under `exploration/bayesian_dynamic_decision/`; future local/MLP fits default to separate directories. Checkpoints follow `data/<dataset>/<dataset>_seed-1234.joblib`.

`simulate_trial()` starts with a center observation and generates fixation, STOP and choice decisions. Deterministic policy takes maximum-probability actions; stochastic policy samples each decision. At `max_fixations`, it forces choice. Randomness is controlled by seed.

Dataset simulation uses all legal-choice trials with matching task settings, without splitting, and keeps the processed field names while replacing generated fixation/choice values. Mechanism analysis pairs real and simulated trials within each dataset. Count probabilities divide trials with that count by the total trials of the same source.

Evidence trajectories include every actual state from the post-center state $t=0$ through the terminal state $t=T$, excluding padding. For path $p$, $\mu_{t,p}=\sum_{j\in p}\sum_v v b_{t,j}(v)$ and $E_{t,p}=\mu_{t,p}-\max_{q\ne p}\mu_{t,q}$. This is a relative value, not a correctness probability or a DDM accumulator. Information acquired is $I_t=(H_0-H_t)/(14\log6)$, where $H_t=-\sum_{j,v}b_{t,j}(v)\log b_{t,j}(v)$. Its per-fixation increment is undefined at $t=0$. STOP log-odds decompose exactly into time baseline $g_t$ and belief contribution $u_t=a_{\mathrm{stop}}(b_t)-a_{\mathrm{continue}}(b_t)$.

Mechanism outputs have two parallel sections: `mechanism_comparison/observable/all/` and `mechanism_comparison/model_based/all/`, using the same paired legal trials. Only all-trial results are saved; they include training data and are descriptive.

Model-based analysis saves only state-level `trajectories.csv`, `trajectory_summary.csv`, `metadata.csv` and their joblib bundle. Three figures show cumulative/per-fixation entropy changes (`1_belief_dynamics.png`), chosen-path relative posterior value (`2_relative_path_value.png`), and time/belief STOP components (`3_stop_decomposition.png`). Defaults remain 1000 paired session-bootstrap draws, seed 1234, and a minimum of 20 trials per displayed estimate. Beliefs on real histories are model-inferred; chosen-path alignment is retrospective, and population means are not individual DDM trajectories. See [Mechanism comparison](mechanism_comparison.md) for definitions, directory structure and cleanup scope.

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/compare_readouts.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/compute.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot.py
```

The pipeline fits, plots, simulates and computes mechanism statistics. `--smoke-test` only fits small subsets without saving; `--datasets` and `--max-workers` allow concurrent dataset fits. Comprehensive plotting skips missing readouts/datasets.

The pipeline also computes observable behavior comparisons without inferred beliefs, saving only all-legal-trial descriptive results. Three main figures cover stopping, search and choice: fixation-count distributions, stopping conditional on fully fixated path rewards, reward-guided descent/branch switching, optimal choice by objective reward gap, and full-sequence left/right gaze–choice coupling. Definitions, common-support standardization, cap censoring and commands are in [Observable behavior comparison](observable_behavior_metrics.md). Outputs are under `mechanism_comparison/observable/all/`. This analysis does not change or refit the model.
