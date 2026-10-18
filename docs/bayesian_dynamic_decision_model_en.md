# Bayesian Dynamic Decision Model

## Architecture

The model jointly learns a no-forgetting Bayesian belief filter, fixation decisions, stopping decisions and terminal path choices in `torch.float64`. Fixation/choice support `local`, `linear` and `mlp`; all three use the same time-plus-belief STOP network.

| Readout | Fixation | Choice | STOP |
|---|---|---|---|
| linear | 43→14 linear | 43→8 linear | independent 28→16→2 MLP + time table |
| local | shared linear score on 14 target features | 43→8 linear | same |
| mlp | 43→16 tanh→14 | shared fixation encoder, then 16→8 | same |

### Independent node choice experiments

`model.choice_readout="shared"` (default) keeps the choice architecture above. With `node_mlp`, choice independently uses the same 28 belief features as STOP:

$$
h^c_t=\tanh(W^c_1x_{t,1:28}+b^c_1),\qquad
\ell^c_t=W^c_2h^c_t,\qquad
P(y=p\mid b_t)=\operatorname{softmax}(\ell^c_t)_p.
$$

The layers are 28→16 tanh→8. Like STOP, the output has no bias and starts with zero weights. Choice and STOP do not share parameters. Choice excludes location one-hot, time and path features. Training evaluates the choice network only at the terminal state; simulation evaluates the current state, including the zero-fixation case. Fixation/STOP architectures, joint loss, observation bounds and fitting settings are unchanged; all parameters are jointly optimized.

Use `--choice-readout node_mlp` in fit.py/run.py. Results append `_choice_node_mlp` to the readout directory. Configurations record the choice type; older checkpoints default to `shared`. Baseline results remain separate, and fitting refuses to silently reuse a different choice architecture in the same directory.

With `node_linear`, choice instead directly reads the same 28 features:

$$
\ell^c_t=W^c x_{t,1:28},\qquad W^c\in\mathbb R^{8\times28}.
$$

This layer has 224 weights, no hidden layer and no output bias. Its weights start at zero, matching the MLP output initialization. It excludes location and time. Use `--choice-readout node_linear`; results go to the independent `_choice_node_linear` directory. All other architecture, loss and fitting settings remain unchanged, with joint optimization.

### Staged fixation and choice readout search

The new experiment independently configures fixation and choice with `model.decision_readouts={"fixation": {...}, "choice": {...}}`. Scripts are in `scripts/descriptive/bayesian_dynamic_decision/readout_search/`; artifacts are isolated in `exploration/bayesian_dynamic_decision_readout_search/`. Configurations without this field retain the existing `readout`/`choice_readout` architectures and load older checkpoints.

Let $z=[\mu_{1:14},\nu_{1:14}]\in\mathbb R^{28}$, $p=\operatorname{onehot}_{15}(s)$ and $x=[z,p]$. Every fixation candidate maps $x$ to 14 node logits; every choice candidate maps only $z$ to 8 path logits. Choice excludes position and time. Fixation, choice and STOP have separate parameters. STOP remains an independent 28→16 tanh→2 network plus its time baseline, including when fixation/choice hidden width is 32. Observation kernels, no-forgetting belief, geometry, joint loss and parameter bounds are unchanged; all observation and decision parameters remain jointly trained.

| Fixation candidate | Architecture |
|---|---|
| E0 | 43→14 linear, with output bias |
| E1 / E2 / E3 | 43→8 / 16 / 32 tanh→14 |
| E4 | 43→16 SiLU→14 |
| E5 | 43→14 linear + 43→16 tanh→14 residual |
| E6 | belief 28→16 tanh→14 + linear position 15→14 |
| E7 | 43→14 linear + rank 4 belief×position interaction |
| E8 | 85→14 linear on per-node quadratic features |

| Choice candidate | Architecture |
|---|---|
| C0 / C1 | 28→8 linear; C0 omits output bias, C1 includes it |
| C2 / C3 / C4 | 28→8 / 16 / 32 tanh→8 |
| C5 | 28→16 SiLU→8 |
| C6 | 28→8 linear + 28→16 tanh→8 residual |
| C7 | 70→8 linear on per-node quadratic features |
| C8 | mean 14→8 tanh and entropy 14→8 tanh, concatenate 16→8 |
| C9 | mean 14→16 tanh × entropy 14→16 sigmoid, then 16→8 |

Only C1 has an output bias among choice candidates; hidden layers retain biases. Each fixation candidate has one output bias. The residual output of E5, position branch of E6 and interaction branch of E7 have no additional bias. E7 is exactly

$$
\ell^e=Wx+b+U\big[(Vz)\odot(Sp)\big],\qquad
V\in\mathbb R^{4\times28},\ S\in\mathbb R^{4\times15},\ U\in\mathbb R^{14\times4}.
$$

$V,S,U$ have no biases. $U$ starts at zero while $V,S$ start randomly, avoiding an untrainable all-zero product. E5/C6 also initialize the nonlinear residual output at zero, so their initial predictions equal their linear branches. Every layer directly producing choice logits has zero-initialized weights and biases; hidden layers remain random. Hidden gradients may therefore be zero on the first update and become active after the output weights change.

E8/C7 concatenate five features per node in node order, giving 70 dimensions. E8 appends the 15 position features, giving 85 dimensions:

$$
q_j=[\mu_j,\nu_j,(\mu_j/6)^2,\nu_j^2,(\mu_j/6)\nu_j],\qquad
q=[q_1,\ldots,q_{14}].
$$

The dataset and session split are fixed. Training uses TRAIN; architecture selection uses only VALIDATION fixation NLL per event + stopping-time NLL per trial + choice NLL per trial, with no TEST evaluation during search. Seed 1234 first screens E0+C0, E1–E8+C0 and E0+C1–C9: 18 jobs with at most 500 epochs and patience 100. The two best nonbaseline fixation candidates E1–E8 and two best nonbaseline choice candidates C1–C9 form four crossed combinations, again with 500 epochs and patience 100. The E0+C0 baseline and two finalists are then each jointly trained from fresh initialization with seeds 2345, 3456, 4567: nine jobs, at most 1500 epochs and patience 100. Final TEST evaluation occurs only after architecture selection. This TEST set was inspected in historical experiments, so these comparisons are exploratory rather than pristine confirmation tests.

The single-job entry point is `readout_search/train.py --config CONFIG --output OUTPUT --device cuda`. By default, a matching `.resume.pt` resumes the last model, Adam state, NumPy/PyTorch random states and validation-selection records; the epoch budget can be increased without restarting. The joblib artifact holds the best validation model. `--fresh` explicitly restarts from initialization. Search configurations, logs and artifacts remain separate from the original linear and independent-choice baselines.

Use `readout_search/run.py --stage all --workers 3 --device cuda` for the complete schedule; `--stage screen/cross/replicate/finalize` selects a stage. `protocol.json` records the dataset fingerprint, session split and training budgets; `selection.json` records crossed combinations and finalists using validation scores only. `readout_search/analyze.py` reads these files and saved candidate joblibs to export `summary.csv`, screening validation scores and three accuracies, learning curves for 18 + 4 candidates, and per-seed/aggregate CSVs and figures for already saved final TEST results. It never evaluates TEST itself. Fresh-seed error bars are sample SD across seeds (`ddof=1`), not confidence intervals. Seed 1234 appears in a separate discovery column and retains its 500-epoch budget. Screening plots remain available before final selection exists.

Optional `--cpu-workers 15` adds single-thread CPU fits alongside the GPU pool; it is disabled by default. Fresh-seed jobs are ordered by seed and then architecture. With three GPU workers and sufficient CPU workers, the three architectures for a given seed use the same device. After analysis, `all/finalize` invokes `readout_search/simulate.py`: five complete-dataset simulations for each of three frozen architectures × three fresh-seed models, using 12 CPU workers and at most 30 fixations by default. Simulation artifacts are saved separately from test summaries and architecture selection.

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

### Parameter-count and information-criterion diagnostics

Readout search exports information_criteria_by_seed.csv, information_criteria_summary.csv and a complexity/validation-fit figure. The nominal count includes every trained scalar: three observation parameters, fixation readout, STOP network, learned time baseline and choice readout. Fixed buffers and trial-specific belief states are excluded. For Xixi c0.0625, E0_C0 has 1361 parameters, E3_C7 has 2951 and E3_C6 has 3207.

The raw conditional TRAIN sequence likelihood includes every observed fixation, every continue event, terminal STOP and terminal choice:

$$
\ell_{\mathrm{train}}=
\sum_i\left[
\sum_{t<T_i}\log P(f_{i,t+1}\mid b_{it},s_{it},\mathrm{continue})
+\sum_{t<T_i}\log(1-h_{it})+\log h_{iT_i}
+\log P(c_i\mid b_{iT_i})
\right].
$$

The three saved TRAIN NLL totals recover \(-\ell_{\mathrm{train}}\) without normalization or regularization. Assuming conditional independence across trial sequences, \(n\) is the number of TRAIN trials, not fixation/state count. Neither validation nor test contributes to IC:

$$
\mathrm{AIC}^{*}=-2\ell_{\mathrm{train}}+2k_{\mathrm{nom}},
\qquad
\mathrm{BIC}^{*}=-2\ell_{\mathrm{train}}+k_{\mathrm{nom}}\log n.
$$

The CSV names are aic_checkpoint_nominal and bic_checkpoint_nominal. These are descriptive checkpoint scores: training uses a weighted regularized objective and validation early stopping, rather than full-sequence MLE. Softmax gauges, one-hot/intercept redundancy and neural-network singularities also prevent interpreting nominal scalar count as identifiable/effective degrees of freedom. They are not classical AIC/BIC evidence, Bayes factors or posterior model probabilities; see the [R AIC documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/AIC.html) and [Watanabe, 2013](https://jmlr.org/papers/v14/watanabe13a.html).

Compare within seed and training budget. Seed aggregation reports mean and sample SD, never additional observations or posterior draws. A saved model is Pareto efficient if no other saved model with the same seed/budget has both no more parameters and no higher validation selection score, with at least one strict improvement. Validation-based selection, held-out evaluation and simulation remain unchanged.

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

Model-based analysis saves state-level `trajectories.csv`, `trajectory_summary.csv`, within-step `stop_diagnostics.csv`, `metadata.csv` and their joblib bundle. Four figures show cumulative/per-fixation entropy changes (`1_belief_dynamics.png`), chosen-path relative posterior value (`2_relative_path_value.png`), time/belief STOP components (`3_stop_decomposition.png`), and STOP versus CONTINUE belief means with within-step AUC (`4_conditional_stop_diagnostics.png`). The conditional comparison excludes states at or beyond `max_fixations` in both histories, and never pools AUC across steps. Defaults remain 1000 paired session-bootstrap draws, seed 1234, and a minimum of 20 trials per displayed estimate; AUC requires at least 20 trials in each group. Beliefs on real histories are model-inferred; chosen-path alignment is retrospective, and population means are not individual DDM trajectories. See [Mechanism comparison](mechanism_comparison.md) for definitions, directory structure and cleanup scope.

```bash
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/run.py --device cuda
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/compare_readouts.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/compute.py
PYTHONPATH=src:. python scripts/descriptive/bayesian_dynamic_decision/mechanism/plot.py
```

The pipeline fits, plots, simulates and computes mechanism statistics. `--smoke-test` only fits small subsets without saving; `--datasets` and `--max-workers` allow concurrent dataset fits. Comprehensive plotting skips missing readouts/datasets.

The pipeline also computes observable behavior comparisons without inferred beliefs, saving only all-legal-trial descriptive results. Three main figures cover stopping, search and choice: fixation-count distributions, stopping conditional on fully fixated path rewards, reward-guided descent/branch switching, optimal choice by objective reward gap, and full-sequence left/right gaze–choice coupling. Definitions, common-support standardization, cap censoring and commands are in [Observable behavior comparison](observable_behavior_metrics.md). Outputs are under `mechanism_comparison/observable/all/`. This analysis does not change or refit the model.
