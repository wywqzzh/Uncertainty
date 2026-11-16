# Pure GRU behavioral prediction baseline

## Purpose and information

This is an independent, full-task-information predictor. It contains no Bayesian
belief, observation kernel, reward convolution, entropy feature or diffusion race.
It receives the actual 14-node reward configuration and condition before the first
fixation. These are experimental inputs, not future behavior labels, but they are
more informative than a monkey's blurred peripheral vision. Its accuracy is an
empirical predictive benchmark, not a proven ceiling or a perceptually matched
mechanistic explanation.

At state t, the input has 104 entries: 14 six-category reward one-hots (84), the
current location one-hot (15, including initial center 0), and condition one-hot
(5). Rewards and condition are repeated across states. Previous fixations update
the recurrent memory; future fixations, final length, choice, optimal path,
session ID and trial ID are never model inputs. No explicit time input is used.
The state after input f_t predicts f_(t+1). State 0 uses center position; it does
not count as a fixation. Each trial starts from zero hidden states.

## Network and probabilities

Two unidirectional GRU layers have 256 units each, with inter-layer dropout 0.1.
Three independent heads have structure 256 -> 128 -> GELU -> output, with biases:
14 fixation logits, 2 continue/STOP logits, and 8 choice logits. There are 774,552
trainable parameters. Training uses float32 and PyTorch's batched GRU.

Let p_t be the STOP probability, pi_t the conditional fixation distribution, and
c_t the conditional path distribution. The complete action probabilities are

\[
P(\text{continue and fixate }j)=(1-p_t)\pi_{t,j},\qquad
P(\text{stop and choose }k)=p_tc_{t,k}.
\]

They sum to one. The forward interface returns fixation logits (B,T,14), STOP
logits (B,T+1,2), and terminal choice logits (B,8). The single-step interface also
returns the two-layer recurrent hidden state. There is no fabricated belief output.

## Fitting and held-out evaluation

The first group is Xixi5 plus Xixi BHV c1, c0.25, c0.125 and c0.0625. The same
implementation supports Yaya20 plus the four Yaya MVB conditions, fitting a
separate model per monkey. Only choice_valid trials are used; Yaya mask retains
reveal_radius=2.4. Frozen trial IDs are copied from the existing formal baseline
checkpoints under data/bayesian_dynamic_decision, not re-split for each fit seed.
Their source hashes and processed data hashes are recorded. Old model weights
are never used. Reference is a distinct condition, not merged with c1.

Every Adam update contains 128 trials from each of five conditions. Conditions
are independently reshuffled/recycled; an epoch has ceil(max TRAIN count / 128)
updates. For condition c and batch size M_c, the objective is

\[
L_c=\frac{\sum_i\sum_{t<T_i}-\log\pi_{i,t,f_{i,t+1}}}
{M_c\bar T_{\mathrm{train},c}}
+\frac1{M_c}\sum_i\left[-\sum_{t<T_i}\log(1-p_{i,t})
-\log p_{i,T_i}-\log c_{i,T_i,y_i}\right],\qquad
L=\frac15\sum_c L_c.
\]

This is the existing normalized multitask objective, not the unweighted joint
trajectory NLL. STOP is the full stopping-time likelihood without class weights.
Padding is excluded; zero-fixation trials contribute only STOP and choice.
Lengths only control masks and the terminal readout; the GRU never receives them.

Defaults: AdamW lr=0.001, weight decay=0.0001, clip=5, max=1000 epochs,
validation every 5 epochs, early stopping after 100 epochs without relative
improvement of 1e-6. LR halves after 30 epochs without validation improvement,
down to 1e-5. The validation score is the equal-condition mean of fixation
NLL/event + stopping-time NLL/trial + choice NLL/trial. No gamma regularizer.
Fit seeds 1234/1235/1236 all use the same split. No test-based seed selection.

Every epoch saves current weights, optimizer, scheduler and RNG in
training_state.pt. checkpoint.pt contains validation-best weights and history,
and can be analyzed before training finishes using VALIDATION only. Resume loads
current training state, not best weights with a reset optimizer. Increasing
--max-epochs sets a new total limit. Schema: gru-decision-full-task-v1.

The fit command never evaluates TEST. The run command first completes all seeds
and writes summary/selection.json with validation-selected seed and checkpoint
hashes. Only --test explicitly enables subsequent TEST evaluation. Individual
analyze.py --subset test requires a completed checkpoint. Validation remains the
default. Existing analysis directories reject changed checkpoint hashes.

## Closed-loop simulation and figures

Simulation receives rewards and condition, then generates its own history.
At every state it checks STOP before the max_fixations cap. A continuing agent
at the cap is marked truncated and forced to choose a path; an agent stopping
there is not truncated. Deterministic STOP uses p_stop >= 0.5, with argmax for
fixation/path. Stochastic simulation samples all three decisions.

Analysis defaults to matched VALIDATION tasks and stochastic seeds 1234/1235/1236,
max_fixations=30. TEST analysis uses only the matched TEST tasks. The simulation
seed, batch partition, device, task IDs and checkpoint hash are recorded. Same
settings reproduce results; changing batch partition/device is not promised to
produce identical draws. Cache reuse checks this provenance.

Saved simulated data contain task IDs/rewards, generated fixation_seq and
chosen_path, and recomputed reward outcomes. Real fixation durations or other
behavioral metadata are not copied into simulated observations. Truncation and
per-state stop probabilities are saved separately in *_state.joblib.

Figures include training/validation curves, condition accuracy, accuracy by
fixation number, three confusion matrices, and real vs simulated fixation-count
distributions. Tables include all three NLLs, fixation/choice top1/top2, overall
and terminal STOP accuracy, count Wasserstein/total variation and truncation.
The thin simulation curves are individual simulation seeds, not confidence bands.
Counts at the cap remain in the distribution and are separately marked by the
reported truncation rate. No belief or DDM evidence plots are produced.

## Files and commands

Core: src/uncertainty/gru_decision/{model,data,simulation}.py.
CLI: scripts/descriptive/gru_decision/{common,fit,analyze,run}.py.
Existing Bayesian model files and results are unchanged.

```bash
conda activate BayesianBrain
# CPU smoke: two epochs, 8 TRAIN/VALIDATION trials per condition, no saved fit or TEST.
PYTHONPATH=src:. python scripts/descriptive/gru_decision/fit.py --device cpu --smoke-test

# Formal run, only when explicitly requested; three independent fits.
PYTHONPATH=src:. python scripts/descriptive/gru_decision/run.py \
  --group xixi_bhv --devices cuda:0 cuda:1 --max-workers 3 --max-epochs 1000

# Analyze a frozen checkpoint; TEST is not the default.
PYTHONPATH=src:. python scripts/descriptive/gru_decision/analyze.py \
  --checkpoint exploration/gru_decision/xixi_bhv/seed-1234/checkpoint.pt \
  --subset validation --simulate --device cuda:0

PYTHONPATH=src:. python -m unittest discover -s tests -p 'test_gru_decision*.py'
```

Outputs are isolated under exploration/gru_decision/<group>/seed-<seed>/.
checkpoint.pt, training_state.pt, status.json and logs are run-level files;
validation/ and test/ contain per-dataset predictions, figs, simulation, and a
summary directory. Group-level summary stores the frozen seed selection and
per-seed/mean/SD metric tables. Formal training is not part of module installation.

After fitting, `report.py --group xixi_bhv` combines the three seeds and compares
the validation-selected GRU with frozen Non-DDM and joint forgetting F8-8 results.
It verifies identical TRAIN/VALIDATION/TEST trial membership before comparison.
Non-DDM fits conditions separately; GRU and F8-8 fit jointly. Model information
and fitting scope are recorded in summary/comparison_sources.json.

## First Xixi fit (2026-11-16)

All three GPU fits and VALIDATION/TEST analyses completed. Early stopping occurred
at epochs 115, 115 and 120; best epochs were 15, 15 and 20 respectively. Seed 1236
was selected solely by validation NLL (3.494504), before TEST. The chosen checkpoint
remains the epoch-20 weights. Large late-epoch overfitting did not replace it.

Five-condition equally weighted TEST accuracy: fixation 62.45%, overall STOP
91.46%, terminal STOP 66.85%, choice 59.73%; prediction score 3.525498. Frozen
Non-DDM gives 61.44%, 89.33%, 56.04%, 61.98%; joint forgetting F8-8 gives 60.10%,
90.94%, 59.99%, 55.52%. These are descriptive comparisons, not equal-information
or equal-parameter experiments; a GRU ceiling has not been established.

Matched TEST-task simulations use three seeds. Count Wasserstein distance,
averaged over five conditions and three simulation seeds, is 0.276677, with zero
truncation. Simulated mean counts are lower by 0.15–0.38 fixations across conditions.
Each training seed has 17 plots per subset (102 total), with six additional group
summary plots. Main figures: summary/1.1_test_model_accuracy.png and
summary/3.1_test_fixation_count.png. Old model parameters and results were not modified.
