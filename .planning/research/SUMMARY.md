# Project Research Summary

**Project:** Uncertainty -- Computational Model Validation Pipeline
**Domain:** Simulation-based parameter recovery and trajectory comparison for a 3-stage cognitive model
**Researched:** 2026-04-25
**Overall Confidence:** HIGH

## Executive Summary

This project builds a simulation-based model validation pipeline on top of an existing, mature Python 3.10 codebase. The pipeline simulates synthetic trial data from a 3-stage cognitive model (exploration, stopping, choice) using known ground-truth parameters, fits the model back via the existing L-BFGS-B optimizer, and compares recovered parameters and latent belief trajectories against ground truth. The validation answers one question: can the fitting procedure recover what it claims to measure before we interpret real data?

The recommended approach follows Wilson & Collins' (2019) "simulate and recover" framework, implemented as a 5-stage disk-mediated pipeline where each stage is an independently runnable CLI script. Only three lightweight dependencies need to be added to the existing conda environment: seaborn (statistical visualization), corner (parameter recovery corner plots), and optionally scikit-learn (standardized metrics, with a complete numpy/scipy fallback). The three pipeline scripts (simulate, fit, plot) already exist in the codebase, so the work is integration and hardening rather than greenfield development.

The dominant risk is a parameter convention mismatch between simulation and fitting: `mu_prior` is set to 0.0 during simulation but hardcoded to 3.5 during fitting. This single mismatch cascades through the entire 3-stage pipeline because belief trajectories are regenerated from fitted exploration parameters and fed into downstream stopping and choice fitting stages. Secondary risks include insufficient L-BFGS-B multi-start restarts (current default of 3 is far below the 50+ recommended by the literature for this dimensionality), fundamentally confounded parameter pairs (sigma_prior/sigma_min_init, beta_v/beta_u), and the risk of reporting only aggregate recovery metrics that hide per-parameter failures. Each of these has a specific, actionable prevention strategy documented below.

## Key Findings

### Recommended Stack

The existing stack (Python 3.10, numpy 2.2.6, scipy 1.15.3, numba 0.65.0, matplotlib 3.10.8, pandas 2.3.3, joblib 1.5.3) is fully sufficient for all core computation. Three targeted additions are recommended:

**Core technologies (existing):**
- **numpy 2.2.6 + scipy 1.15.3**: All numerical compute, optimization (L-BFGS-B), and statistical metrics (pearsonr, spearmanr)
- **numba 0.65.0**: JIT-compiled batch NLL computation -- critical for fitting speed
- **matplotlib 3.10.8**: Publication-quality static figures with GridSpec-based multi-panel layouts
- **joblib 1.5.3**: Parallel simulation runs and fitting loops across datasets

**Recommended additions:**
- **seaborn 0.13.2**: Statistical visualization layer -- `regplot` for trajectory correlation with confidence bands, `kdeplot` for parameter distributions, `heatmap` for correlation matrices. Composable with existing matplotlib GridSpec figures. Compatible with matplotlib 3.10.8 (backport patches exist). Confidence: HIGH.
- **corner 2.2.3**: De facto standard for multidimensional parameter recovery corner plots (1D marginal histograms + 2D joint scatter with ground-truth overlay). Confidence: HIGH.
- **scikit-learn 1.6+** (optional): `mean_squared_error` and `r2_score` with well-tested edge-case handling. If adding scikit-learn is blocked by project constraints, all required metrics are trivially computable from numpy/scipy. Confidence: MEDIUM (pending constraint clarification).

**Explicitly excluded:**
- **plotly/altair/bokeh**: Interactive web-focused libraries producing HTML output; journals require PDF/EPS
- **BayesFlow/sbi/lampe**: Neural simulation-based inference -- massive overkill for classical parameter recovery with an existing working optimizer
- **HDDM/HSSM/PyDDM**: Domain-specific to drift-diffusion models; irrelevant to this 3-stage model
- **ArviZ/PyMC**: Heavy Bayesian diagnostics requiring posterior samples we don't have (fitting is maximum-likelihood)
- **rpy2/reticulate**: Adds R runtime dependency for metrics already available in scipy
- **pypubfigs/scorner/spiffyplots**: Too new/niche for a publication pipeline
- **Jet/rainbow colormaps**: Perceptually non-uniform anti-pattern; use viridis/plasma/colorblind

### Expected Features

**Must have (table stakes):**
1. **Ground-truth simulation with explicit parameter specification** -- modify `get_simulation_params()` to accept per-dataset, per-spec parameter overrides
2. **Fitting the same model back to simulated data** -- already works via existing scripts (identity check: sim spec == fit spec)
3. **Per-parameter recovery: Pearson r, RMSE, sign agreement** -- the minimum set of metrics; correlation alone is insufficient
4. **Exploration stepwise accuracy comparison** -- existing code; add ground-truth model accuracy as reference line
5. **Choice accuracy comparison** -- existing code; add ground-truth bar alongside random baseline
6. **Belief trajectory visualization** -- existing code; add ground-truth trajectory overlay on fitted trajectories
7. **Observation sigma profiles** -- existing code; add ground-truth sigma-distance curve overlay
8. **Scatter/bar plots of true vs recovered parameters** -- canonical recovery visualization

**Should have (differentiators):**
1. **Ground-truth vs fitted trajectory overlay (uncertainty + value)** -- the single highest-value differentiator; most direct evidence of latent dynamics recovery
2. **NLL sanity check** -- compare fitted NLL against NLL at ground-truth parameters; catches optimizer failures and overfitting
3. **Per-parameter recovery summary table** -- tabular output with true value, fitted value, error, RMSE, sign agreement, pass/fail flag
4. **Recovery stability over multiple simulation seeds** -- run with N=5-10 seeds to distinguish genuine recovery from seed-specific luck
5. **Parameter bias detection (systematic over/under-estimation)** -- requires multiple seeds; report mean signed error per parameter
6. **Trajectory-level metrics (Mean Absolute Trajectory Error)** -- quantitative comparison of ground-truth vs fitted mu/sigma trajectories
7. **Combined recovery diagnostic figure** -- single publication-ready figure integrating parameter recovery + trajectory comparison + accuracy
8. **Separate exploration and choice recovery reporting** -- stage-specific metrics; prevents stage failures from being averaged away
9. **Simulation metadata preservation** -- self-documenting pipeline; trace any diagnostic figure back to its exact simulation parameters

**Defer to v2+:**
- Multi-model comparison / confusion matrix (model recovery) -- doubled feature set; explicitly scoped out for this milestone
- Real data model selection (AIC/BIC) -- downstream of validation; conflates validation failures with genuine model differences
- Hierarchical / multi-subject parameter recovery -- requires completely different estimation approach (MCMC/VI)
- Posterior predictive checks on real data -- separate milestone; this one focuses on known-ground-truth simulation
- Dynamically generated parameter ranges -- adds interpretation complexity; use explicit, interpretable parameter values

**MVP recommendation** (first iteration): ground-truth simulation with explicit params, fitting the same model back, per-parameter recovery table, NLL sanity check, trajectory overlay, combined recovery figure. Defer multi-seed stability and quantitative trajectory metrics to after the single-seed pipeline is verified.

### Architecture Approach

The validation pipeline is a **5-stage, disk-mediated data flow**: Simulate, Fit, Compare, Diagnose, Visualize. Stages are independent CLI scripts communicating through serialized joblib files -- enabling partial re-runs, artifact inspection, parallel execution, and clear provenance tracking. All three pipeline scripts (2.4simulate, 2.5fit, 3.6plot) already exist in the codebase.

**Stage 1 -- SIMULATE:** Generate synthetic trial data from ground-truth parameters using the same `model/core.py` functions as the fitting pipeline (critical for valid parameter recovery). Input: real trial structure. Output: simulated DataFrame + metadata with ground-truth parameters embedded.

**Stage 2 -- FIT:** Fit the model back to simulated data by invoking the existing `2.0fit_subject_stages.py` as a subprocess. This treats simulated data identically to real subject data through the same 3-stage pipeline (exploration, stopping, choice). Tasks run in parallel via ThreadPoolExecutor with thread limits to prevent numba contention.

**Stages 3-4 -- COMPARE + DIAGNOSE:** In-memory computation inside the visualization stage. Load ground-truth parameters from metadata, fitted parameters from fit output, compute recovery metrics (correlation, RMSE, sign agreement, bias), then compute standard diagnostics (accuracy, belief trajectories, obs sigma) via importlib import of existing plot scripts.

**Stage 5 -- VISUALIZE:** Produce a multi-panel publication-quality figure combining parameter recovery, trajectory comparison, fixation/choice accuracy, and observation noise diagnostics. Delegates to `3.5.plot_combined_diagnostics.py`'s layout with ground-truth overlays added.

**Key architectural patterns:**
1. **Script-as-Interface:** Each stage is a standalone CLI script; communication is via files, not imports
2. **Module Import via importlib:** Visualization scripts import plot scripts as modules to reuse computation without code duplication
3. **Grid Expansion:** Cartesian product of simulation variants x fitting variants, executed in parallel
4. **Dual Normalization Pass:** For global_scaling, a pilot run computes z-score stats, then re-runs with those stats
5. **Same Math Principle:** Simulation uses identical core functions as fitting -- no separate generative code

**Critical anti-patterns avoided:**
- Using different math for simulation vs fitting (invalidates parameter recovery)
- Hardcoding ground-truth parameters without documentation or variation
- Comparing fitted parameters without verifying same parameter space/keys
- Multi-threaded numba contention (handled via subprocess isolation with thread limits)

### Critical Pitfalls

**1. Simulation-Fitting Parameter Mismatch (mu_prior = 0.0 vs 3.5):** The simulation sets `mu_prior = 0.0` while fitting hardcodes `mu_prior = 3.5` in `EXPLORE_FIXED_PARAMS`. Since `mu_prior` is not in the optimization vector, the fitting code cannot recover a simulation `mu_prior` different from 3.5. The fitted `sigma_prior` is pulled to compensate, distorting recovery of all belief-related parameters. **Prevention:** Either fix `mu_prior` to the same value in both simulation and fitting, or add `mu_prior` to the optimization vector. **Phase to address:** Phase 1 (must fix before any fitting runs).

**2. Sequential Error Propagation in 3-Stage Pipeline:** Exploration fitting errors propagate into belief trajectories, which feed into stopping fitting, which feeds into choice fitting. Errors are amplified, not damped. No uncertainty propagation or joint estimation. **Prevention:** Compute "oracle" belief trajectories from ground-truth exploration parameters; compare stopping/choice recovery using oracle vs fitted trajectories to isolate propagation error. Report stage-conditional recovery. **Phase to address:** Phase 2.

**3. Insufficient L-BFGS-B Multi-Start:** The exploration objective has 7-13 parameters with known trade-offs. Current defaults: `n_restarts=10` in `fit_exploration()` and `--n-restarts=3` in the fit grid script. Literature shows 100+ restarts needed for 3-parameter RL models. **Prevention:** Use `--optimizer de_lbfgsb` (differential evolution + L-BFGS-B polish, already the default in the fit grid) or increase pure L-BFGS-B restarts to 50+. Verify convergence by checking NLL consistency across fitting seeds. **Phase to address:** Phase 2.

**4. Confounded Parameter Identifiability:** `sigma_prior`/`sigma_min_init` and `beta_v`/`beta_u` pairs are fundamentally confounded (Speekenbrink 2019: Kalman filter + softmax is not structurally identifiable). `beta_u` with bounds [-100, 100] vs `beta_v` [0, 20] signals known poor identifiability. **Prevention:** Report per-parameter recovery (not aggregate). Set a minimum recovery threshold before seeing results (e.g., r < 0.5 = flagged). Compute parameter recovery correlation matrix to detect trade-offs. Do not substantively interpret poorly-recovered parameters. **Phase to address:** Phase 3.

**5. Recovery Metrics That Reward Systematic Bias:** Pearson r is invariant to linear transformation -- perfectly rank-ordered parameters can be systematically biased. **Prevention:** Always report multiple metrics: Pearson r, Spearman r, mean signed bias, RMSE, and ratio of recovered SD to true SD. Use recovery scatter plots as the primary visual. Report sign agreement separately from magnitude recovery. **Phase to address:** Phase 3.

**6. Trajectory Comparison Confounded by Transformation Invariance:** The mu/sigma belief trajectories are latent variables computed from fitted parameters. When parameters are misidentified, trajectories can show "good recovery" that is an artifact of transformation invariance (e.g., D_t is invariant to uniform scaling). **Prevention:** Decompose trajectory comparison into mu_path and sigma_path components, not just the D_t ratio. Compute trajectory comparison under both fixed replay and free simulation conditions. Report both trajectory-level and parameter-level recovery -- divergence is a red flag. **Phase to address:** Phase 3.

## Implications for Roadmap

Based on research, the pipeline has strict sequential dependencies: simulation output feeds fitting, fitting output feeds comparison/diagnostic computation, which feeds visualization. However, the existing codebase already has all three scripts written. The roadmap should focus on hardening, fixing known bugs, and elevating output to publication quality.

### Phase 1: Fix Simulation Ground Truth
**Rationale:** The `mu_prior` mismatch (Pitfall 2) is a showstopper. If the simulation uses different parameter conventions than fitting, all downstream recovery metrics are invalid. This must be fixed before any fitting runs are attempted.

**Delivers:**
- Resolved `mu_prior` convention (either fixed to same value or added to optimization vector)
- Ground-truth trajectory data (`mu_traj`, `sigma_traj`) saved from simulation alongside existing `fix_prob_seq`
- Forced-stop trial flagging in simulation metadata
- Explicit parameter override capability in `get_simulation_params()`
- Normalization stats stored in simulation metadata for reuse during fitting

**Addresses:** Table Stakes #1, Differentiator #9. **Avoids:** Pitfalls 2, 10, 13.

### Phase 2: Validate Fitting Pipeline
**Rationale:** Before running the full grid, optimizer settings must be validated. The literature warns that 3 restarts are far too few for this dimensionality. The NLL sanity check and oracle trajectory comparison must be built to catch error propagation.

**Delivers:**
- Optimizer configuration validated (n_restarts or de_lbfgsb confirmed sufficient)
- NLL sanity check (fitted NLL vs ground-truth NLL) implemented as assertion/warning
- Oracle trajectory comparison (stopping/choice recovery using ground-truth vs fitted exploration parameters)
- Independent RNG seeding between simulation and fitting
- Per-parameter recovery table populated from single-fit results
- Separate exploration and choice recovery reporting

**Addresses:** Table Stakes #2, #3, #4, #5; Differentiators #2, #3, #8. **Avoids:** Pitfalls 1, 3, 6, 9.

### Phase 3: Build Diagnostic Visualizations
**Rationale:** The diagnostic figures are the primary output. The existing `3.5.plot_combined_diagnostics.py` provides the layout template. This phase extends it with ground-truth comparisons, parameter recovery metrics, and trajectory overlays. Per-parameter transparency is critical -- aggregate metrics must not hide individual parameter failures.

**Delivers:**
- Ground-truth vs fitted trajectory overlay (uncertainty + value, per node, per layer)
- Decomposed trajectory comparison (mu_path and sigma_path separately, not just D_t)
- Parameter recovery corner plot (corner.corner with ground-truth overlay lines)
- Recovery scatter plots with identity line, per parameter
- Multi-metric recovery panel (Pearson r, RMSE, bias, SD ratio, sign agreement)
- Per-parameter recovery table with pass/fail flags
- Extended combined diagnostics figure integrating all of the above

**Addresses:** Table Stakes #6, #7, #8, #9, #10; Differentiators #1, #6, #7. **Avoids:** Pitfalls 4, 5, 6.

### Phase 4: Multi-Seed Stability and Production Output
**Rationale:** Single-seed recovery can be misleadingly good or bad. Multiple seeds reveal whether recovery is stable. This phase also produces the final publication-quality figures with metadata self-documentation.

**Delivers:**
- Multi-seed wrapper (N=5-10 seeds) with mean + SD of all recovery metrics
- Bias detection (mean signed error tested against zero, per parameter)
- Recovery stability reporting (test-retest across seeds)
- Seeded pub-quality figures (PDF, 300 DPI, colorblind-safe palette, serif fonts)
- Figure titles and filenames self-documenting simulation conditions
- Trajectory metrics (MATE) computed across seeds

**Addresses:** Differentiators #4, #5. **Avoids:** Pitfall 4 (single-seed over-interpretation).

### Phase Ordering Rationale

- **Phase 1 before Phase 2:** The `mu_prior` mismatch is a showstopper. Any fitting run before fixing it produces invalid recovery metrics that must be discarded. This is the cheapest fix with the highest leverage.
- **Phase 2 before Phase 3:** Visualization consumes fitting output. If the optimizer is unreliable, the figures will show spurious recovery failures and trigger unnecessary debugging.
- **Phase 3 before Phase 4:** Multi-seed stability assessment requires the diagnostic pipeline to be working for a single seed first. Adding seeds multiplies the number of figures and the complexity of aggregate reporting.
- **Phase 4 last:** Publication-quality polish (fonts, layout, colorblind safety) and multi-seed stability are the final layer. Deferring them keeps early phases fast and iterative.
- **Compare+Diagnose integrated into Visualize:** As designed in the architecture, these are in-memory computations inside the plotting script. They are not separate phases.

### Research Flags

**Phases likely needing deeper research during planning:**
- **Phase 1 (Simulation):** The `mu_prior` resolution strategy (fix to same value vs add to optimization vector) needs a decision informed by the model's theoretical interpretation. What value of `mu_prior` makes sense for simulation given the reward structure? Should `mu_prior` be recoverable or is it genuinely a fixed structural parameter?
- **Phase 2 (Fitting validation):** Optimal optimizer settings for this specific model need empirical validation. The literature says 100+ restarts for a 3-param RL model, but this model has 7-13 parameters -- does `de_lbfgsb` suffice, or are even more restarts needed? This should be tested with a small pilot run before committing to full grid settings.

**Phases with standard patterns (skip research-phase):**
- **Phase 3 (Diagnostic visualization):** Well-documented patterns from computational cognitive science publications (Schumacher et al. 2025, Pan & Hu 2025). seaborn and corner.py have mature, stable APIs. The matplotlib GridSpec + seaborn theme + corner.py composition is well-established.
- **Phase 4 (Production output):** Standard matplotlib rcParams for publication quality, seaborn colorblind palette, multi-seed aggregation -- all well-documented. No novel research needed.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | All existing versions verified via `conda run -n uncertainty pip list` on 2026-04-25. seaborn 0.13.2 + matplotlib 3.10.8 compatibility verified (backport patches exist). corner 2.2.3 released Nov 2024, mature. |
| Features | HIGH | Feature landscape derived from Wilson & Collins (2019) seminal framework + 2025 literature (bioRxiv, journal publications). MVP recommendation follows the dependency graph derived from the codebase analysis. |
| Architecture | HIGH | Verified against existing codebase -- all three pipeline scripts already exist and were analyzed. Architecture patterns confirmed by codebase analysis document. Component boundaries and data flow cross-referenced with actual imports and subprocess invocations. |
| Pitfalls | HIGH | Top pitfalls directly verified in the codebase: `mu_prior` mismatch confirmed by reading `model/fit.py` line 37-39 and `scripts/2.4simulate_model_grid.py` line 122. Restart defaults confirmed at `model/fit.py` line 370 and `scripts/2.5fit_simulation_grid.py` line 494. Parameter bounds and identifiability risks cross-referenced with Speekenbrink (2019). |

**Overall confidence: HIGH** -- All four research files are grounded in either verified codebase analysis or peer-reviewed literature. The key risks (mu_prior mismatch, insufficient restarts, parameter confounds) are directly observable in the existing code.

### Gaps to Address

- **mu_prior resolution strategy:** Research identified the mismatch but the fix requires a modeling decision (fix to 3.5, fix to 0.0, or add to optimization vector). This should be resolved with the project lead before Phase 1 implementation begins.
- **scikit-learn permission:** Whether adding scikit-learn is permitted under the "no new dependencies" constraint needs clarification. Fallback to numpy/scipy is fully specified and ready to use if blocked.
- **Ground-truth parameter values:** The specific parameter values to use for simulation need to be selected. The current defaults (`beta_u = 0.5`, positive) differ from real-data fits (`beta_u` often large and negative, ~-50). Using parameter values from empirical fits makes recovery more relevant but may expose identifiability issues earlier. This is a design choice for Phase 1.
- **Optimal restart count:** The literature provides guidance (100+ for 3-param RL models) but the specific number for this model's 7-13 parameter space needs empirical pilot testing. Budget 1-2 hours in Phase 2 for a convergence pilot.
- **Full trajectory saving overhead:** Saving per-trial, per-step mu/sigma trajectories from simulation will increase disk usage. For 200 trials x 14 nodes x 20 fixation steps, this is ~50K arrays of ~14 floats each (~5 MB per dataset) -- negligible. Confirm during Phase 1 implementation.

## Sources

### Primary (HIGH confidence)
- Wilson, R. C. & Collins, A. G. E. (2019). "Ten simple rules for the computational modeling of behavioral data." *eLife*, 8, e49547. -- The canonical simulate-and-recover framework (Rules 3-6).
- Schumacher et al. (2025). "Validation and Comparison of Non-stationary Cognitive Models." *Computational Brain & Behavior*. -- Simulation-based validation with parameter trajectory comparison.
- Foreman-Mackey (2016). "corner.py: Scatterplot matrices in Python." *JOSS*. -- The canonical corner plot tool.
- EMC2 R package, `recovery()` function documentation. -- Standard parameter recovery API reference.
- Existing codebase analysis: `.planning/codebase/ARCHITECTURE.md` -- Module boundaries and data flow of the existing 3-stage model.
- Verified script implementations: `scripts/2.4simulate_model_grid.py`, `scripts/2.5fit_simulation_grid.py`, `scripts/3.6plot_simulation_combined_diagnostics.py`.
- seaborn 0.13.2 on PyPI -- verified version and Python 3.10 compatibility.
- corner 2.2.3 on PyPI -- verified version and Python >=3.9 requirement.

### Secondary (MEDIUM confidence)
- Speekenbrink, M. (2019). "Identifiability of Gaussian Bayesian bandit models." CCN 2019. -- Softmax + Kalman filter non-identifiability.
- Xiong, Ji-An, Mattar & Wilson (2025). "Deep Learning Improves Parameter Estimation in RL Models." *bioRxiv*. -- Preprint; parameter recovery metrics in cognitive modeling.
- Radboud University (2025). "Improving parameter recovery in computational models." *Computational Brain & Behavior*. -- Outlier-insensitive loss functions.
- Nunez et al. (2025). "Cognitive models of decision-making with identifiable parameters." *Journal of Mathematical Psychology*, 125, 102917.
- Zot, M. (2024/2026). "Recovery-First Metacognitive Science." *PhilArchive*. -- Four-gate validation pipeline.
- Vandchali, Liao & Kyrillidis (2025). Error propagation bounds in sequential subspace learning. arXiv.
- WorthyLab Blog (2021). "A Note on Local Minima." -- L-BFGS-B local minima with insufficient random starts.

### Tertiary (LOW confidence / needs validation)
- Karvelis et al. / Max Planck Institute (2025). OHBM 2025 presentation on test-retest reliability. -- Conference presentation; not yet peer-reviewed.
- Benrimoh et al. (2022). "Barriers and Solutions to the Adoption of Clinical Tools for Computational Psychiatry." arXiv preprint.
- Wehenkel et al. (2024). "Addressing Misspecification in Simulation-based Inference." arXiv preprint.
- psyarxiv preprint ku468_v1 (2024-2025). "Recoverability, reliability and generalisability of reward processing parameters." -- Preprint.

---
*Research completed: 2026-04-25*
*Ready for roadmap: yes*
