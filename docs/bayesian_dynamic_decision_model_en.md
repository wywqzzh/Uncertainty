# Bayesian dynamic decision model

The retained baseline combines recursive node beliefs with three independent readouts. All observation and decision parameters are optimized jointly in float64.

| Decision | Inputs | Readout |
|---|---|---|
| Fixation | 14 node means, 14 normalized entropies, 15 previous-position indicators | 43→14 linear, with bias |
| STOP | 14 node means and 14 normalized entropies | 28→16 tanh→2, hidden bias, no output bias |
| Choice | 14 node means and 14 normalized entropies, at the terminal state | 28→8 linear, no bias |

STOP and choice read only current node means and normalized entropies. Time, previous fixation and terminal sequence length are not network inputs. The three readouts have independent parameters.

## Task and belief states

There are 14 reward nodes, eight legal three-node paths and six possible node values, 1 through 6. External fixation labels are 1..14; center is geometry index 0. Preprocessing, fitting and simulation use the actual BHV screen coordinates, with scale 1 and layout "bhv" for fitting. Leaf edges are horizontal or vertical: node 7 is above node 3 and node 10 is below node 4. Observation distances are normalized by the maximum task distance, so uniform scaling leaves the kernels unchanged.

Historical fits used incorrect "tilted" coordinates and require refitting. Their files remain historical records; the current loader rejects that layout. Editing checkpoint metadata does not replace its learned parameters or saved geometry buffers. Node IDs, path order, readout architecture and loss are unchanged by this correction.

Each node starts with a uniform six-class prior. State 0 is after a center observation, and state t follows t node fixations. Trial lengths can vary; only states 0..T and fixation events before T are active. Padding never enters the loss. No forgetting or trial-internal reset is applied.

The fixed confusion matrix C has zero diagonal and normalized columns. With maximum task distance d_max,

\[
K_{\mathrm{near}}(o\mid v)=q_{\mathrm{near}}\mathbf1[o=v]+(1-q_{\mathrm{near}})C_{ov},
\]
\[
w_{sj}=a_{\mathrm{far}}+(1-a_{\mathrm{far}})\left[\max(1-d_{sj}/d_{\max},0)\right]^\gamma,
\qquad K_{sj}(o\mid v)=w_{sj}K_{\mathrm{near}}(o\mid v)+(1-w_{sj})/6.
\]

The filter enumerates six observation-conditioned posteriors and weights them using the observation kernel conditional on the environment's true node value:

\[
b'_j(v)=\sum_o K_{sj}(o\mid V_j)
\frac{b_j(v)K_{sj}(o\mid v)}{\sum_u b_j(u)K_{sj}(o\mid u)}.
\]

True node values enter only the generative observation calculation. Decisions read beliefs, never true rewards directly. This is neither a sampled sensory history nor an average under the current belief-predictive observation law.

| Parameter | Initial value | Bounds |
|---|---:|---|
| q_near | 0.894173534389064 | [0.2269980568787163, 1] |
| a_far | 0 | [0, 1] |
| gamma | 5.323548782078812 | [0.05, 100] |

gamma is optimized through log_gamma; observation parameters are projected after each Adam update. Exact constants are in `configs/models/observation.yaml`.

A validation improvement saves the best weights in `.progress.joblib`. At each epoch the separate `.training.pt` captures the current weights, Adam state, random streams, early stopping state and validation history. A `STOP` file requests an interruption after the current epoch. Remove it and use `--resume` with the same configuration. Training defaults to validation only. With explicit authorization, `--finalize-test` evaluates the selected weights once and reuses the stored metrics on subsequent calls.

## Readouts

\[
\mu_{t,j}=\sum_v v b_{t,j}(v),\qquad
\nu_{t,j}=-\sum_v b_{t,j}(v)\log b_{t,j}(v)/\log6.
\]

Let u_t contain the 28 node statistics and x_t append the 15-way previous-position one-hot. At center the previous position is0.

\[
\pi_f(t)=\mathrm{softmax}(W_f x_t+b_f),\quad
\pi_c(T)=\mathrm{softmax}(W_c u_T),
\]
\[
a_t=W_2\tanh(W_1u_t+b_1),\quad
z_t=a_{t,\mathrm{stop}}-a_{t,\mathrm{continue}},\quad h_t=\sigma(z_t).
\]

Fixed beliefs produce identical STOP probabilities at every count and previous position. Hidden biases remain trainable; there is no extra intercept. Choice weights and STOP output weights start at zero. Increasing stopping evidence is not imposed by the architecture.

There are 1,339 trained scalars: three observation parameters, 616 fixation parameters, 496 STOP parameters and 224 choice parameters. Fixed geometry, priors, confusion matrices and trial-specific beliefs are excluded.

## Objective and fitting

With M trials per batch, fixed TRAIN mean fixation count T_bar, observed next fixation f and terminal path y,

\[
L_f=-\frac{\sum_i\sum_{t<T_i}\log\pi_f(f_{i,t+1}\mid x_{i,t})}{M\bar T_{\mathrm{train}}},
\]
\[
L_s=-\frac1M\sum_i\left[\sum_{t<T_i}\log(1-h_{i,t})+\log h_{i,T_i}\right],\qquad
L_c=-\frac1M\sum_i\log\pi_c(y_i\mid u_{i,T_i}),
\]
\[
L=L_f+L_s+L_c+0.01\gamma.
\]

The complete stopping-time likelihood has no class reweighting, terminal margin or surrogate. There is no time smoothing. Zero-fixation trials contribute terminal STOP and choice only.

Only choice_valid trials are used. Current formal fits pool legal trials and randomly split whole trials 70/15/15 with seed 1234 and floor boundaries; Yaya mask trials retain radius 2.4. Seed 1234 also controls initialization, batch order and simulation. The CLI retains session splitting as a separate evaluation setting. Adam uses learning rate 0.001, batch 128, at most 1,500 epochs, patience 100, relative improvement 1e-6 and gradient clipping 5.

Epoch selection uses validation fixation NLL/event + stopping-time NLL/trial + choice NLL/trial, excluding regularization. Test is evaluated only after selection. Training replays real fixation histories; final length masks padding and indexes the terminal state but is not a STOP input.

Current formal fitting uses `--split-method trial --yaya-reveal-radius 2.4`. After legal-trial filtering, Yaya mask datasets retain only radius 2.4; Yaya20 has no radius field and remains unfiltered. Each dataset is independently shuffled with seed 1234 and split 70/15/15 by whole trial. Checkpoint config.data records the selection and split method, and split stores the exact trial_uid lists for replay. Simulation and mechanism comparisons use the same selected task population. Current outputs use the formal roots. Historical session-split and tilted fits are archived under bak and excluded from current summaries. Random trial splitting assesses held-out trials within the pooled sessions rather than generalization to unseen sessions.

## Simulation and interpretation

Simulation starts after a center observation. At the configured fixation cap it forces choice; otherwise it samples or maximizes STOP, fixation and terminal choice probabilities. Defaults are stochastic policy, seed 1234 and cap 30. It uses every legal real trial's node values and trial_uid and stores processed-style records. Capped endpoints are censored in stopping-rate diagnostics.

Mechanism comparisons use all paired legal tasks and include training data. Predictive metrics use held-out test trials. Model-derived trajectories comprise entropy reduction, chosen-path posterior value advantage, STOP log-odds and consecutive belief-update effects:

\[
\Delta z_t=z_t-z_{t-1},\qquad z_t-z_0=\sum_{k=1}^t\Delta z_k.
\]

With no time input, all log-odds changes arise from belief updates. These are inferred model states, not direct measurements of animal evidence. Endpoint alignment is retrospective; changing cohorts and averaging do not establish single-trial monotonic accumulation or an independent DDM. Definitions and session-bootstrap intervals are in `mechanism_comparison.md` and `observable_behavior_metrics.md`.

## Execution and outputs

```bash
conda activate BayesianBrain
PYTHONPATH=src:. python -m analysis.behavior.baseline_pipeline --device cuda --max-workers 3 --split-method trial --yaya-reveal-radius 2.4
PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_*.py'
```

Formal data are under `data/bayesian_dynamic_decision/`, figures under `figures/bayesian_dynamic_decision/`. The sole baseline uses four Xixi_mask_bhv contrasts, four Yaya_mask_mvb contrasts, Xixi5_dedup and Yaya20_dedup. Xixi5 is the existing processed dataset, not Xixi15; the current preprocessing CLI does not rebuild it. Four supplementary Yaya BHV fits are excluded from the primary averages. Xixi15 is excluded. Schema: `bayesian-dynamic-decision-node-choice-mlp-stop-v1`.

The baseline pipeline writes new runs to `data/fits/baseline/` and stops after validation by default. The separate `--finalize-test` option requires explicit authorization for held-out evaluation. The pipeline defaults to the ten primary datasets and checks existing fits against the requested training protocol, input fingerprints and weights before reuse. Archives and finalized weights are protected. Prediction and summary plots default to validation and use separate output directories per split. Default splitting is by trial, with Yaya mask radius 2.4. Use --data-dir and --figure-dir for separate roots. Each dataset contains its checkpoint, stochastic simulation (cap 30, seed 1234), observable/ and model_based/ metrics. Summary tables are in summary/, source hashes and run settings in provenance/run.json, and training histories in checkpoints.

The complete pipeline produces fourteen figures per dataset and combined figures under summary/. Filename prefixes are prediction (1.x), parameters (2.x), observable behavior (3.x) and model-derived mechanisms (4.x). Previous active model results are removed only after the new run is validated. Raw data, processed source datasets and existing bak archives remain protected.
