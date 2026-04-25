# Domain Pitfalls

**Domain:** Computational cognitive model validation via simulation-based parameter recovery  
**Researched:** 2026-04-25  
**Confidence:** HIGH (multiple verified sources + codebase analysis)

---

## Critical Pitfalls

Mistakes that cause incorrect validation conclusions or require rework of analysis.

---

### Pitfall 1: Sequential Error Propagation in the 3-Stage Pipeline

**What goes wrong:** The exploration fitting errors propagate into the belief trajectories, which feed into stopping fitting, which feeds into choice fitting. A small error in exploration parameter recovery is amplified, not damped, at each downstream stage.

**Why it happens:** This codebase uses a strict serial pipeline: `fit_exploration()` produces parameters that `compute_belief_trajectories()` uses to replay trials. Those trajectories are then consumed by `fit_stopping()` and `fit_choice()`. There is no joint estimation and no uncertainty propagation. The mathematical structure is formalized in the literature (Vandchali, Liao & Kyrillidis, 2025): each stage's Fisher information is bounded by the previous stage's, so information monotonically decays.

**Specific manifestations in this codebase:**
- `fit_exploration()` returns point estimates (maximum likelihood). No posterior covariance is carried forward.
- `compute_belief_trajectories()` takes a single `explore_params` dict and replays all trials deterministically.
- `fit_stopping()` then treats these trajectories as if they were observed data rather than estimated quantities.
- `fit_choice()` inherits errors from both previous stages.

**Consequences:** When exploration parameter recovery is poor (see Pitfall 3), the belief trajectories are systematically distorted. The stopping and choice parameter recovery metrics will then reflect errors originating in the exploration stage, not intrinsic recovery difficulty of those stages. This makes it impossible to diagnose which stage is the weak link.

**Prevention:**
1. **Quantify the error propagation explicitly.** After fitting, run a sensitivity analysis: perturb each exploration parameter by +/- 1 SE and measure the resulting change in stopping/choice parameter estimates.
2. **Use the ground truth exploration parameters to compute "oracle" belief trajectories.** Compare stopping/choice recovery using oracle trajectories vs. fitted trajectories. The difference isolates the propagation error.
3. **Report stage-conditional recovery.** Not just "how well are stopping parameters recovered?" but "how well are stopping parameters recovered *given the exploration parameters were recovered with error X*?"
4. **In publication figures:** Always show the trajectory-quality metric alongside parameter recovery. If trajectories are poorly recovered, downstream parameter recovery is necessarily compromised.

**Detection:** Large discrepancy between stopping/choice recovery using oracle trajectories vs. fitted trajectories. Recovery of stopping/choice parameters worse than expected from the intrinsic difficulty of those stages alone.

**Phase to address:** Phase 2 (fitting validation) -- must be built into the diagnostic reporting, not discovered after figures are generated.

---

### Pitfall 2: Simulation Parameters vs. Fitting Parameters Mismatch

**What goes wrong:** The simulation generates data using one set of parameter conventions, but the fitting code uses different conventions for the "same" parameters. Recovery metrics then report "failure" that is actually a specification mismatch, not a genuine recovery problem.

**Why it happens:** In research codebases, simulation and fitting are often written by different people at different times, or by the same person who forgets to synchronize conventions.

**Specific manifestations in this codebase:**

**(a) `mu_prior` mismatch (HIGH severity):**
- `model/fit.py` line 37-39: `EXPLORE_FIXED_PARAMS = {"mu_prior": 3.5}` -- always 3.5 during fitting.
- `scripts/2.4simulate_model_grid.py` line 122: `explore_params["mu_prior"] = 0.0` -- sets 0.0 for simulation.
- `model/forward.py` line 59: `mu_prior = float(explore_params["mu_prior"])` -- reads from params.
- **Result:** If simulated data uses `mu_prior=0.0` but fitting always uses 3.5, the fitted model has a structural mismatch with the data-generating process. The fitted `sigma_prior` will be pulled to compensate for the wrong `mu_prior`, distorting recovery of all belief-related parameters.

**(b) `mu_prior` not in optimization vector (MEDIUM severity):**
- `model/fit.py` `get_explore_keys()` does NOT include `mu_prior`.
- `fit_exploration()` adds `EXPLORE_FIXED_PARAMS` after optimization: `best_params = {**EXPLORE_FIXED_PARAMS, **_unpack(best_x, keys)}`.
- If simulation uses any `mu_prior != 3.5`, the fitting code has no way to recover it.

**(c) Normalization parameter coupling (MEDIUM severity):**
- `beta_v`, `beta_u`, `beta_d` are scale-dependent. Their interpretation changes with `normalization` mode.
- `global_scaling` normalization computes the scaler from ALL trials. If simulation and fitting use different trial sets to compute the scaler (e.g., simulation pilot run vs. fitting full run), the beta parameters are estimated on different scales.
- The fitting code at `model/forward.py` line 236-243 computes `global_scaler` from the raw trajectory features of the trials being fitted. The simulation code at `scripts/2.4simulate_model_grid.py` line 229-247 computes `normalization_stats` from a separate pilot run using `normalization="raw"`. These two scalers can differ.

**Prevention:**
1. **Serialize the ground-truth model spec alongside simulated data.** The simulation script already writes `metadata.joblib` -- ensure `mu_prior` is included in that metadata.
2. **Add a pre-fit validation check:** Before running the optimization, assert that `fitting_model_spec == simulation_model_spec` for all structural parameters (update_mode, normalization, enabled_biases, AND `mu_prior`).
3. **Either:** (a) fix `mu_prior` to the same value in both simulation and fitting, OR (b) add `mu_prior` to the optimization vector so it can be recovered.
4. **For normalization:** When using `global_scaling`, store the normalization stats alongside the simulated data and reuse them during fitting rather than recomputing.

**Detection:** The ground-truth `mu_prior` in simulation metadata differs from the hardcoded 3.5 in `EXPLORE_FIXED_PARAMS`. Recovery of `sigma_prior` and `sigma_min_init` shows systematic bias that would resolve if `mu_prior` were matched.

**Phase to address:** Phase 1 (simulation) -- fix the mismatch before any fitting runs are attempted.

---

### Pitfall 3: Insufficient Multi-Start for L-BFGS-B with High-Dimensional Parameter Space

**What goes wrong:** L-BFGS-B converges to local optima rather than the global optimum, producing parameter estimates that are worse than random guessing. With too few random restarts, recovery appears poor even when the model is correct, leading to false conclusions about parameter identifiability.

**Why it happens:** L-BFGS-B is a local, gradient-based optimizer. The exploration objective has 7-12+ parameters (depending on `update_mode` and `enabled_biases`) with known trade-offs (e.g., `sigma_prior` vs. `sigma_min_init`, `alpha_obs` vs. `sigma_min`, `beta_v` vs. `beta_u`). The objective surface likely has multiple local minima.

**Evidence from the literature:** WorthyLab (2021) demonstrated that for a 3-parameter RL model, L-BFGS-B needed at least 100 random starts to reliably avoid local minima. With 10 starts (the current default in `model/fit.py`), the local minima problem was severe enough to produce logically impossible results (nested models appearing to fit worse than simpler ones).

**Specific risk in this codebase:**
- `model/fit.py` line 370: `n_restarts: int = 10` is the default for `fit_exploration()`.
- `scripts/2.5fit_simulation_grid.py` line 494: `--n-restarts` defaults to 3 (even fewer!).
- The exploration parameter count ranges from 7 (`update_mode="single"`, no biases) to 13 (`update_mode="separate"`, all biases enabled).
- The jitter scheme at `model/fit.py` line 140-153 uses `0.05 * scale` Gaussian noise -- this may be too small to escape some basins of attraction.

**Prevention:**
1. **Use `optimizer="de_lbfgsb"` for the simulation fitting.** Differential evolution performs a global search first, then L-BFGS-B polishes. This is the default in `2.5fit_simulation_grid.py` line 492 but NOT in `fit_exploration()`.
2. **If using pure `lbfgsb`, increase `n_restarts` to at least 50** for exploration fitting, and ensure the jitter scale is sufficient to explore the full bounded region.
3. **Verify optimizer convergence:** Check that multiple runs with different seeds produce consistent NLL values. If the best NLL varies across seeds, the optimizer is not reliably finding the global minimum.
4. **Add trace plots:** Plot the optimization trajectory for a few representative subjects to visually confirm convergence.

**Detection:** The fitted NLL for simulated data is substantially higher than the NLL at the ground-truth parameters. The best NLL varies across fitting runs with different seeds.

**Phase to address:** Phase 2 (fitting validation) -- optimizer settings must be validated before running the full grid.

---

### Pitfall 4: Over-Interpreting Recovery of Poorly-Identified Parameters

**What goes wrong:** Researchers report "good parameter recovery" based on aggregate metrics (e.g., mean correlation r > 0.8) while individual parameters show near-zero or negative recovery. Parameters with near-zero recoverability are then interpreted in substantive discussion as if they were measured.

**Why it happens:** The Speekenbrink (2019) result is directly relevant: the Kalman filter + softmax choice rule combination is NOT structurally identifiable. This model uses Bayesian updating (analogous to a Kalman filter) + softmax for exploration and choice. Certain parameter combinations -- particularly `sigma_prior`/`sigma_min`/`alpha_obs` triples and `beta_v`/`beta_u` pairs -- may be partially or fully confounded even with unlimited data.

**Specific at-risk parameters in this model:**

| Parameter | Bounds | Identifiability Risk | Reason |
|-----------|--------|---------------------|--------|
| `sigma_prior` | [0.2, 60.0] | HIGH | Trades off with `sigma_min_init`; both control initial uncertainty scale |
| `sigma_min_init` | [0.005, 10.0] | HIGH | Confounded with `sigma_prior` for initial belief state |
| `sigma_min_explore` | [0.005, 10.0] | MEDIUM | Trades off with `alpha_obs_explore` via `sigma_min^2 * exp(alpha * d^2)` |
| `alpha_obs_explore` | [0.00001, 10.0] | MEDIUM | Same trade-off; near-zero lower bound creates a flat region |
| `beta_u` | [-100.0, 100.0] | HIGH | Extremely wide bounds are a red flag; uncertainty-weight parameter often poorly identified in softmax models |
| `beta_v` | [0.0, 20.0] | MEDIUM | Trades off with `beta_u` when value and uncertainty are correlated across nodes |
| `beta_side` | [-3.0, 3.0] | LOW | Discrete bias on observable feature; typically well-identified |
| `beta_switch` | [-3.0, 3.0] | LOW | Same as above |
| `beta_class{1,2,3}` | [-6.0, 6.0] | LOW | Observable class features; usually well-identified if classes have enough trials |

**Prevention:**
1. **Report parameter-level recovery, not just aggregate.** For each parameter: Pearson r, Spearman r, mean bias, RMSE, and coverage. A table with one row per parameter and one column per metric.
2. **Set a minimum recovery threshold BEFORE seeing results.** E.g., "Parameters with Pearson r < 0.5 are flagged as poorly recovered and will not be interpreted substantively."
3. **Compute the parameter recovery correlation matrix.** If `sigma_prior` and `sigma_min_init` show high negative correlation in recovery errors, they are trading off and neither is individually identifiable.
4. **Generate recovery-by-true-value plots.** A parameter that recovers well at extreme values but poorly at intermediate values is practically unidentifiable for typical subjects.
5. **Use the `beta_u` bounds as a warning signal.** The [-100, 100] range on `beta_u` versus [0, 20] on `beta_v` indicates the researchers already knew `beta_u` is harder to pin down. Report this honestly.

**Detection:** Recovery scatter plot for `beta_u` shows near-zero or negative correlation between true and recovered values. `sigma_prior` and `sigma_min_init` show complementary biases (one overestimated when the other is underestimated).

**Phase to address:** Phase 3 (diagnostic plotting) -- the figures must make parameter-level recovery transparent, not hide it behind aggregate statistics.

---

### Pitfall 5: Comparing Latent Trajectories That Are Only Identified Up to Transformation

**What goes wrong:** The mu/sigma belief trajectories are latent variables -- they are not observed data. They are computed from the fitted parameters. When those parameters are misidentified (Pitfall 4), the trajectories inherit the misidentification. Comparing fitted trajectories to ground-truth trajectories can show "good recovery" that is an artifact of the transformation invariance, or "poor recovery" that reflects parameter error rather than trajectory error.

**Why it happens:** In this model, the belief update dynamics are:
```
sigma_new = 1/sqrt(1/sigma_prior^2 + 1/noise_sq)
mu_new = sigma_new^2 * (mu_prior/sigma_prior^2 + reward/noise_sq)
```

If `sigma_prior` and `sigma_min_init` are misestimated in compensating ways, the initial mu trajectory can look identical while the parameters are wrong. Conversely, if `beta_v` is overestimated, the model will select different fixation nodes during trajectory replay, producing different belief states even if the Bayesian update parameters are correct.

**Specific issues:**
1. **The belief trajectories depend on the fixation sequence.** In simulation, fixation nodes are sampled stochastically. In trajectory replay (fitting), the SAME fixation sequence is replayed. If `beta_v` is poorly recovered, the fitted model would have made different fixation choices, but we force it to replay the ground-truth sequence. The mu/sigma trajectories then mix two things: (a) parametric recovery of the Bayesian update, and (b) the counterfactual of "what would mu/sigma be under the fitted model's own policy."
2. **Decision certainty D_t is a nonlinear summary.** `decision_certainty()` computes `(max(mu_path) - second_max(mu_path)) / sqrt(sigma_path[max]^2 + sigma_path[second]^2)`. This is a ratio that is invariant to uniform scaling of both mu and sigma. If all mu values are shifted by a constant (e.g., from `mu_prior` mismatch), D_t is unchanged. The trajectory "looks" correct but the underlying parameters are wrong.

**Prevention:**
1. **Report BOTH trajectory-level and parameter-level recovery.** A good trajectory recovery with poor parameter recovery is a red flag for transformation invariance.
2. **Compute the trajectory comparison under two conditions:** (a) replay the ground-truth fixation sequence with fitted parameters, AND (b) simulate NEW fixation sequences from the fitted model and compare the resulting trajectories. The gap between (a) and (b) measures the policy-recovery component.
3. **For D_t trajectories specifically:** Also compare the raw mu_path and sigma_path components, not just the D_t ratio. The ratio can hide shifts that cancel out.
4. **Add identifiability diagnostics to trajectory plots:** Shade regions where the trajectory is insensitive to parameter changes. This identifies portions of the trajectory that are non-diagnostic for parameter recovery.

**Detection:** High trajectory recovery correlation but low parameter recovery correlation. D_t trajectory matches well but mu_path and sigma_path individually do not.

**Phase to address:** Phase 3 (diagnostic plotting) -- the trajectory comparison subplot must decompose into mu and sigma components, not just D_t.

---

### Pitfall 6: Recovery Metrics That Reward Systematic Bias

**What goes wrong:** Using Pearson correlation as the sole recovery metric. Pearson r is invariant to linear transformation (y = ax + b). If recovered parameters are systematically shifted or scaled relative to ground truth, Pearson r can be high while the absolute values are wrong. This is especially dangerous when parameters are later compared across subjects or conditions -- a consistent bias can produce correct rank-ordering but wrong group-level statistics.

**Evidence:** The 2024-2025 computational psychiatry literature (psyarxiv preprint ku468_v1) explicitly warns that "correlation does not equal recovery." Parameters can be perfectly rank-ordered yet systematically biased.

**Specific risk in this codebase:**
- The `mu_prior` mismatch (Pitfall 2) would cause a systematic shift in `sigma_prior` estimates. Pearson r between true and recovered `sigma_prior` could still be 0.9+ while every estimate is biased by 20%.
- `beta_v` bounds are [0, 20], `beta_u` bounds are [-100, 100]. These are different scales. A recovery assessment that normalizes by range would hide that `beta_u` estimates are essentially random within a wide range.

**Prevention:**
1. **Always report multiple metrics:** (a) Pearson r, (b) Spearman r, (c) mean signed bias `mean(recovered - true)`, (d) RMSE, (e) ratio of recovered SD to true SD (should be ~1.0 if variance is recovered).
2. **Use recovery scatter plots as the primary visual.** These show bias, heteroscedasticity, and outliers that correlation metrics hide.
3. **Report "sign agreement" separately from "magnitude recovery."** The PROJECT.md mentions "magnitude and sign" as separate criteria -- operationalize this. Sign agreement = proportion of subjects where sign(recovered) == sign(true). Magnitude recovery = median absolute relative error.

**Detection:** High Pearson r but mean bias substantially different from zero. Recovery SD substantially different from true SD.

**Phase to address:** Phase 3 (diagnostic plotting) -- must be baked into the plotting code.

---

## Moderate Pitfalls

---

### Pitfall 7: Treating NLL as a Recovery Metric

**What goes wrong:** Researchers report that the fitted model achieves "good fit" (low NLL) and conclude that recovery is successful. But NLL is a within-sample fit metric, not a recovery metric. A model can fit well with wrong parameters, especially when parameters are non-identified.

**Why it happens:** In the "flat minimum" regime (common in neural/connectionist models), many parameter combinations produce nearly identical NLL. The optimizer finds one such combination, NLL is low, and the researcher stops there.

**Prevention:**
- Report NLL only as an optimizer convergence diagnostic, never as evidence of parameter recovery.
- Compare the fitted NLL to the NLL at the ground-truth parameters. If the fitted NLL is lower, the model is overfitting noise (or the ground-truth parameters weren't at the global minimum).
- **The correct recovery question is:** "Given this NLL, how close are my parameters to the truth?" Not: "Is my NLL low?"

**Detection:** Fitted NLL < NLL at ground-truth parameters. Multiple parameter sets achieve similar NLL.

---

### Pitfall 8: Not Enough Simulated Trials for Stable Parameter Estimates

**What goes wrong:** Parameter recovery simulations use too few trials per subject, producing noisy ground-truth behavior that cannot constrain the parameters even with perfect optimization.

**Why it happens:** The exploration model generates ~3-20 fixation events per trial. Each event provides limited information about the 7-12 exploration parameters. With only ~50 trials per subject (typical for this type of task), some parameters may be practically unidentifiable due to data limitations, not model structure.

**Prevention:**
1. **Run a parameter recovery pilot with increasing trial counts** (10, 25, 50, 100, 200) to find the asymptote. If recovery doesn't improve beyond 50 trials, the limiting factor is structural identifiability, not data.
2. **Match the number of simulated trials to the real dataset.** If real subjects have ~50-200 trials, simulate the same range.
3. **Report recovery as a function of trial count** -- this is more informative than a single recovery number.

**Detection:** Recovery metrics improve monotonically with trial count without plateauing, or recovery is poor even at 200+ trials.

---

### Pitfall 9: RNG Seed Coupling Between Simulation and Fitting

**What goes wrong:** The analysis uses the same seed (or correlated seeds) for simulation and fitting, creating an artificial dependence that inflates recovery metrics.

**Why it happens:** In `scripts/2.5fit_simulation_grid.py`, the `--seed` parameter is the same for all fitting runs (default 0), while simulation seeds are `seed + dataset_idx`. This is better than sharing seeds, but if the fitting optimizer uses the same RNG state, restart sequences become correlated.

**Prevention:**
- Use independent, well-separated seeds for simulation and fitting.
- Document the seed scheme explicitly in the methods.
- Run a control analysis with shuffled seeds to verify the recovery metrics are stable.

**Detection:** Recovery metrics change substantially when fitting seeds are randomized.

---

### Pitfall 10: Ignoring the Forced-Stop / Truncation Effect

**What goes wrong:** In `model/simulate.py` line 116-117, when `max_steps` is reached without a stop decision, `forced_stop = True`. These forced-stop trials have truncated exploration. The fitting code at `model/fit.py` does not model this truncation -- it treats all trials as if stopping occurred naturally. The D_seq for forced-stop trials ends without a stop event, creating a mismatch between simulation and fitting.

**Prevention:**
- Record which trials experienced forced stops in simulation metadata.
- Either (a) exclude forced-stop trials from stopping-stage fitting, or (b) model the right-censoring in the stopping likelihood.
- At minimum, report what fraction of simulated trials were forced stops and assess sensitivity.

**Detection:** `forced_stop` field is True for some simulated trials. Stopping parameter recovery is worse for subjects with many forced-stop trials.

---

## Minor Pitfalls

---

### Pitfall 11: Silent Fallback to DEFAULT_MODEL_SPEC

**What goes wrong:** If `model_spec` is `None` or missing a field anywhere in the call chain, `normalize_model_spec(None)` silently returns `DEFAULT_MODEL_SPEC`. This means a simulation could use one spec while fitting silently uses another.

**Prevention:** Explicitly pass `model_spec` at every level of the fitting pipeline. Add an assertion that the fitted spec matches the simulation spec before recovery comparison.

---

### Pitfall 12: Numba Compilation Overhead Mistaken for Poor Performance

**What goes wrong:** The first call to numba-jitted functions triggers compilation. If timing is measured, this one-time cost is attributed to the fitting run.

**Prevention:** Warm up the numba kernels with a small dummy call before starting the timed fitting runs.

---

### Pitfall 13: Normalization Stats Leakage Between Simulation and Fitting

**What goes wrong:** In `scripts/2.4simulate_model_grid.py`, when `normalization="global_scaling"`, the code runs a pilot simulation with `normalization="raw"`, collects raw features, computes normalization stats, then re-runs the simulation with those stats. The fitting code at `model/forward.py` line 236-243 also computes `global_scaler` from the data being fitted. These two processes produce different scalers because they operate on different data (simulated vs. to-be-fitted).

**Prevention:** When fitting simulated data with `global_scaling`, use the normalization stats from the simulation metadata rather than recomputing from the data being fitted.

---

## Phase-Specific Warnings

| Phase | Topic | Likely Pitfall | Mitigation |
|-------|-------|---------------|------------|
| 1 (simulation) | Setting ground-truth params | `mu_prior` mismatch (Pitfall 2) | Fix `mu_prior` to same value in sim and fit, or add to optimization vector |
| 1 (simulation) | Forced-stop trials | Unmodeled truncation (Pitfall 10) | Record forced_stop in metadata; assess impact |
| 2 (fitting) | Optimizer configuration | Too few L-BFGS-B restarts (Pitfall 3) | Use `de_lbfgsb` or increase restarts to 50+ |
| 2 (fitting) | Seed management | Correlated RNG states (Pitfall 9) | Use independent, well-separated seeds |
| 2 (fitting) | Sequential pipeline | Error propagation (Pitfall 1) | Run oracle trajectory comparison |
| 3 (diagnostic plots) | Recovery metrics | Pearson-only reporting (Pitfall 6) | Multi-metric panel: r, bias, RMSE, SD ratio |
| 3 (diagnostic plots) | Per-parameter reporting | Aggregate-only metrics (Pitfall 4) | One row per parameter, flag poorly-recovered ones |
| 3 (diagnostic plots) | Trajectory comparison | D_t-only comparison (Pitfall 5) | Decompose into mu_path and sigma_path components |

---

## Sources

- WorthyLab Blog (2021). "A Note on Local Minima" -- L-BFGS-B with insufficient random starts. https://worthylab.org/blog/
- Speekenbrink, M. (2019). "Identifiability of Gaussian Bayesian bandit models." CCN 2019. -- Softmax + Kalman filter non-identifiability. https://2019.ccneuro.org/Papers/ViewPapers5df6.html?PaperNum=1335
- Vandchali, Liao & Kyrillidis (2025). Error propagation bounds in sequential subspace learning. arXiv.
- Wehenkel et al. (2024). "Addressing Misspecification in Simulation-based Inference through Data-driven Calibration." arXiv:2405.08719.
- Zot, M. (2024). "Recovery-First Metacognitive Science." PhilArchive. -- Four-gate validation pipeline.
- Nunez et al. (2025). "Cognitive models of decision-making with identifiable parameters." Journal of Mathematical Psychology, 125, 102917.
- psyarxiv preprint ku468_v1 (2024-2025). "Recoverability, reliability and generalisability of reward processing parameters."
- Robinson et al. (2023). "How do people build up visual memory representations from sensory evidence?" Journal of Mathematical Psychology, 117, 102805. -- Softmax vs. signal detection invariance.
- Izydorczyk & Broder (2021). "Exemplar-based judgment or direct recall." Psychonomic Bulletin & Review. -- Model misspecification biases parameter recovery.
- Godmann et al. (2025). "Toward a Principled Bayesian Workflow in Semantics." OSF preprint. -- Five-method validation workflow.
- Moffatt & Scarf (2016). Sequential score regression with measurement error propagation.
- Toyama, Katahira & Ohira (2019). Staged RL fitting biases in dual-system models.
