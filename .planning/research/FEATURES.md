# Feature Landscape

**Domain:** Computational cognitive model validation (parameter recovery + trajectory comparison)
**Researched:** 2026-04-25
**Overall confidence:** HIGH

## Executive Summary

Model validation pipelines in computational cognitive science rest on one principle: prove the fitting procedure can recover what it claims to measure before interpreting real data. This feature landscape maps what is standard, what adds value, and what should be explicitly avoided for a simulation-based validation pipeline attached to an existing 3-stage cognitive model (exploration, stopping, choice).

The literature converges on a two-pronged validation approach: **parameter recovery** (can we get the numbers back?) and **trajectory comparison** (can we reconstruct the latent dynamics?). Wilson & Collins (2019, eLife) established this as rule 6 of their "Ten Simple Rules" framework, making parameter recovery a table-stakes requirement. The 2025 literature extends this by showing that correlation alone is insufficient -- RMSE and sign agreement must be reported jointly to catch systematic biases (Xiong et al., 2025 bioRxiv; Radboud University, 2025). Trajectory-level comparison is less standardized but critical for models where latent variables (uncertainty and value) are the primary objects of interpretation.

For this project specifically, the existing codebase already has three scripts (simulate, fit, plot) that form the skeleton of a validation pipeline. The features below map what should be built on top of that skeleton and what should be clarified.

---

## Table Stakes

Features users expect. Missing any of these = validation is incomplete or unconvincing.

### 1. Ground-Truth Simulation Data Generation

| Attribute | Detail |
|-----------|--------|
| **What** | Generate synthetic trial data from a known model variant with explicitly set ground-truth parameters |
| **Why expected** | Without known ground truth, there is nothing to compare against. This is step 1 of any parameter recovery study. |
| **Complexity** | Low-Medium (existing script `2.4simulate_model_grid.py` handles this, but needs explicit ground-truth specification) |
| **Notes** | The existing script sets `explore_params` via `get_simulation_params()` which returns defaults. For validation, the user MUST be able to set explicit parameter values. The current `beta_u = 0.5` (positive) vs real-data fits where `beta_u` is often large and negative (~-50) creates a potential recovery-range mismatch. |

### 2. Fitting the Same Model Back to Simulated Data

| Attribute | Detail |
|-----------|--------|
| **What** | Run the identical fitting procedure (same optimizer, same bounds, same model spec) on simulated data |
| **Why expected** | The whole point of recovery: can the fitting pipeline return the parameters it was given? |
| **Complexity** | Low (existing script `2.5fit_simulation_grid.py` wraps `2.0fit_subject_stages.py` via subprocess) |
| **Notes** | Current implementation supports simulation-fit cross product (sim spec X, fit spec Y). For recovery validation, the primary case is sim spec = fit spec (identity check). The cross-product is a bonus for model recovery, not parameter recovery. |

### 3. Parameter Recovery: Pearson Correlation

| Attribute | Detail |
|-----------|--------|
| **What** | Report `r` between true and recovered parameter vectors across all simulated trials/subjects |
| **Why expected** | Measures whether the fitting procedure correctly rank-orders true parameter values. Standard in every recovery study (Wilson & Collins, 2019; EMC2 R package `recovery()` function). |
| **Complexity** | Low (single numpy/scipy call, but requires per-trial parameters, not just aggregate) |
| **Notes** | Because this project simulates trial-by-trial from a single parameter set, the "across-subject" correlation framing doesn't apply directly. Instead, report: (a) correlation across multiple simulation seeds with the same true params, and (b) within-trial-level recovery if the fitting is done trial-by-trial. For a single parameter set, the raw comparison (true vs. fitted vector) replaces the correlation. |

### 4. Parameter Recovery: RMSE (Root Mean Square Error)

| Attribute | Detail |
|-----------|--------|
| **What** | `sqrt(mean((theta_true - theta_fitted)^2))` for each parameter individually |
| **Why expected** | RMSE detects magnitude errors that correlation misses. A fitting procedure can have perfect rank-order correlation (r=1.0) while systematically overestimating all parameters by 2x. |
| **Complexity** | Low (trivial computation) |
| **Notes** | Report per-parameter RMSE, not a single global RMSE. Different parameters have different scales and different recoverability. Normalize RMSE by the parameter's true value or bound range for comparability across parameters. |

### 5. Parameter Recovery: Sign Agreement

| Attribute | Detail |
|-----------|--------|
| **What** | For each parameter, does the fitted sign match the true sign? Binary yes/no. |
| **Why expected** | In this model, parameter signs carry theoretical meaning. `beta_u` negative = uncertainty-avoidant, positive = uncertainty-seeking. `beta_side` positive = left bias, negative = right bias. Sign reversal is a catastrophic recovery failure that correlation and RMSE can mask if magnitudes are small. |
| **Complexity** | Low (trivial boolean check) |
| **Notes** | Parameters where the true value is near zero require special handling -- a sign flip from +0.01 to -0.01 is not meaningful. Apply a magnitude threshold for sign agreement assessment. |

### 6. Scatter Plot: True vs. Recovered Parameters

| Attribute | Detail |
|-----------|--------|
| **What** | A multi-panel scatter plot with true parameter on x-axis, recovered on y-axis, one panel per parameter. Identity line overlay. |
| **Why expected** | The canonical recovery visualization. Every parameter recovery paper includes this. Detects patterns (variance issues, bias, outliers) that summary statistics miss. |
| **Complexity** | Low-Medium (plotting, but single-figure with 8-12 subpanels) |
| **Notes** | For a single parameter set (not multiple subjects), replace x-axis with "simulation seed index" and plot a bar or point-range. Or, if the pipeline varies parameters across conditions, the scatter plot becomes informative. |

### 7. Exploration Stepwise Accuracy Comparison

| Attribute | Detail |
|-----------|--------|
| **What** | Compare model's predicted next-fixation accuracy (from fitted exploration params) against random baseline and against ground-truth model accuracy |
| **Why expected** | Shows the fitting procedure preserves predictive accuracy. A model can recover parameters perfectly but have worse predictive accuracy due to model misspecification. |
| **Complexity** | Low (existing code in `compute_stepwise_top1_accuracy` in `3.1.plot_model_summary.py`) |
| **Notes** | Already implemented for real data. For validation, add the ground-truth model's accuracy as a second reference line (currently only has random baseline). |

### 8. Choice Accuracy Comparison

| Attribute | Detail |
|-----------|--------|
| **What** | Compare fitted model choice accuracy against random baseline and ground-truth model accuracy |
| **Why expected** | Same rationale as exploration accuracy -- validates that the choice parameters were recovered well enough to replicate the ground-truth model's choice behavior |
| **Complexity** | Low (existing code in `compute_choice_accuracy_metrics`) |
| **Notes** | Already implemented. For validation, add third bar for ground-truth model's choice accuracy on the same bar chart. |

### 9. Belief Trajectory Visualization

| Attribute | Detail |
|-----------|--------|
| **What** | Plot `mu_t` (value estimate) and `sigma_t` (uncertainty) over time, averaged across trials, for each of the 14 tree nodes, grouped by layer (1, 2, 3) |
| **Why expected** | The model's latent trajectories are its primary output for scientific interpretation. If sigma doesn't decrease over time or mu doesn't converge to the final value, the model's core mechanism (Bayesian belief updating) is not working as expected. |
| **Complexity** | Low-Medium (existing code in `compute_belief_over_time` in `3.3.plot_belief_over_time.py`) |
| **Notes** | Already implemented. For validation, the key addition is overlaying ground-truth trajectories (from simulation) on the same axes as fitted trajectories. Currently only plots fitted belief trajectories without ground-truth comparison. |

### 10. Observation Sigma Profiles

| Attribute | Detail |
|-----------|--------|
| **What** | Plot the fitted observation noise (sigma) as a function of distance from the currently fixated node |
| **Why expected** | This is the model's key structural assumption: observation noise increases with distance. Plotting the fitted sigma-distance relationship validates that the fitted model respects this core assumption. |
| **Complexity** | Low (existing code in `3.2.plot_obs_sigma.py`) |
| **Notes** | Already implemented. For validation, overlay ground-truth sigma-distance curve on the same plot as fitted. |

---

## Differentiators

Features that set the validation pipeline apart. Not universally expected but significantly elevate quality and credibility.

### 1. Ground-Truth vs. Fitted Trajectory Overlay (Uncertainty + Value)

| Attribute | Detail |
|-----------|--------|
| **What** | For each layer and each node, plot the ground-truth `mu_t` and `sigma_t` trajectories from simulation, overlaid with the fitted trajectories on the same axes. Include error shading (SEM across trials). |
| **Value Proposition** | This is the most direct evidence that the model recovers the latent dynamics it claims to measure. A parameter can be recovered but the trajectory can systematically deviate (e.g., correct final values but wrong time course). This addresses the gap identified in the 2025 literature: fit quality does not guarantee parameter or trajectory fidelity (Xiong et al., 2025). |
| **Complexity** | Medium (requires saving ground-truth trajectory data from simulation step and loading it in the plotting step) |
| **Notes** | This is the single highest-value differentiator for this project. The existing `simulate_trial_fixed_length` function in `2.4simulate_model_grid.py` already returns `final_mu_path` and `final_sigma_path`, but does not save the full time-course trajectories. Need to extend simulation to save `mu_traj` and `sigma_traj` alongside the existing `fix_prob_seq`. The existing fitting pipeline already saves full belief trajectories via `save_belief_trajs()`. |

### 2. NLL Sanity Check: True Params NLL vs. Fitted Params NLL

| Attribute | Detail |
|-----------|--------|
| **What** | Compute the negative log-likelihood at the true parameters and compare to the NLL at the fitted parameters. The fitted NLL should be no worse (and typically slightly better due to sampling noise). |
| **Value Proposition** | This is a computational sanity check. If the fitted NLL is worse than the true-param NLL, the optimizer failed (local minimum, insufficient restarts). If the fitted NLL is dramatically better, the model may be overfitting to the particular simulation seed. |
| **Complexity** | Low (evaluate `negll_exploration_batch` at true params and compare) |
| **Notes** | This is not commonly reported in papers but is extremely useful for internal pipeline debugging. Implement as an assertion or warning rather than a figure. |

### 3. Per-Parameter Recovery Summary Table

| Attribute | Detail |
|-----------|--------|
| **What** | A structured table (CSV/console output) with true value, fitted value, absolute error, relative error, RMSE, sign agreement, and a pass/fail flag for each parameter. |
| **Value Proposition** | Makes results immediately interpretable without reading figures. Critical for iterative model development where you're tweaking simulation parameters and re-running recovery. |
| **Complexity** | Low (tabular output, no plotting) |
| **Notes** | Output alongside the diagnostic figures. Include in the `metadata.joblib` saved by the fitting pipeline. |

### 4. Recovery Stability Over Multiple Simulation Seeds

| Attribute | Detail |
|-----------|--------|
| **What** | Run the full simulate-fit-compare pipeline with N different random seeds (e.g., N=5-10). Report mean + SD of recovery metrics across seeds. |
| **Value Proposition** | Parameter recovery from a single seed can be misleadingly good or bad. Multiple seeds reveal whether recovery is stable or fragile. This addresses a growing concern in computational psychiatry about test-retest reliability (Karvelis et al., 2025; Benrimoh et al., 2022). |
| **Complexity** | Medium (requires running the pipeline N times, aggregating results) |
| **Notes** | The existing script already supports `--seed` argument. Running multiple seeds requires a wrapper or loop, which can be added to `2.5fit_simulation_grid.py` or a new analysis script. This becomes especially important when reporting results -- a single-seed result is easy to dismiss. |

### 5. Parameter Bias Detection (Systematic Over/Under-Estimation)

| Attribute | Detail |
|-----------|--------|
| **What** | For each parameter, compute mean signed error (true - fitted) across seeds/conditions. Test whether it is significantly different from zero. |
| **Value Proposition** | RMSE conflates bias and variance. Reporting bias separately reveals whether the fitting procedure systematically overestimates or underestimates specific parameters. This is a known issue in RL model fitting (e.g., learning rates are often underestimated). |
| **Complexity** | Low (subtract and average across seeds) |
| **Notes** | This becomes informative only with multiple simulation seeds (Differentiator #4). With a single seed, bias = error and conveys no additional information. |

### 6. Trajectory-Level Metrics: Mean Absolute Trajectory Error (MATE)

| Attribute | Detail |
|-----------|--------|
| **What** | For each node and each trial, compute the mean absolute difference between ground-truth and fitted trajectories: `mean(|mu_true(t) - mu_fitted(t)|)` and `mean(|sigma_true(t) - sigma_fitted(t)|)` across time steps. |
| **Value Proposition** | A single number per node that summarizes trajectory recovery quality. Enables quantitative comparison between model variants (once multi-model grid is in scope). |
| **Complexity** | Medium (requires aligned trajectory data from both simulation and fitting) |
| **Notes** | This is not standard in the literature (trajectory comparison is usually visual) but fills a genuine gap: reviewers will ask "how close are the trajectories?" and "close enough for what?" A numeric metric makes this answerable. |

### 7. Combined Recovery Diagnostic Figure

| Attribute | Detail |
|-----------|--------|
| **What** | A single publication-ready figure combining: (a) parameter recovery scatter/bar chart, (b) NLL comparison, (c) exploration accuracy with ground-truth overlay, (d) choice accuracy with ground-truth overlay, (e) trajectory overlay for one representative layer (value + uncertainty). |
| **Value Proposition** | Paper-ready output. A single figure that tells the complete validation story. Reduces reviewer burden and communicates clearly. |
| **Complexity** | High (integrates data from multiple sources, requires careful layout) |
| **Notes** | The existing `3.5.plot_combined_diagnostics.py` provides the layout template. Extending it to include ground-truth comparisons and recovery metrics requires significant additions to `load_combined_inputs()` and new plotting functions. This is the capstone feature for a paper submission. |

### 8. Recovery for Both Exploration and Choice Parameters Separately

| Attribute | Detail |
|-----------|--------|
| **What** | Report recovery metrics separately for exploration-stage parameters (sigma_prior, sigma_min, alpha_obs, beta_v, beta_u, beta_d, beta_side, etc.) and choice-stage parameters (beta_choice_v, beta_choice_u). |
| **Value Proposition** | These parameter groups are fitted in separate stages and have very different scales and roles. Merging them into a single recovery assessment obscures stage-specific failures. |
| **Complexity** | Low (split the parameter dict before computing metrics) |
| **Notes** | This is implicitly done by the existing code structure (separate exploration and choice fitting) but not explicitly reported as separate recovery assessments. Formalize this as a clear design decision. |

### 9. Simulation Metadata Preservation

| Attribute | Detail |
|-----------|--------|
| **What** | The simulation script records the exact ground-truth parameters, model spec, seed, and dataset used. This metadata flows through to the fitting and plotting stages so the diagnostic figure title and output files self-document the validation conditions. |
| **Value Proposition** | Reproducibility. Ensures that a diagnostic figure produced 6 months later can be traced back to the exact simulation parameters that generated it. |
| **Complexity** | Low (already partially implemented -- simulation metadata is saved as a separate `.joblib` file) |
| **Notes** | The existing `metadata.joblib` from simulation already contains `explore_params` and `choice_params`. Ensure the diagnostic scripts read this metadata and include it in figure titles/filenames. |

---

## Anti-Features

Features to explicitly NOT build. These would be scope creep or actively harmful.

### 1. Multi-Model Comparison (Confusion Matrix / Model Recovery)

| Why Avoid | What to Do Instead |
|-----------|-------------------|
| Model recovery (which model generated the data?) is a separate validation goal from parameter recovery. It requires simulating from multiple model variants and comparing fit statistics across all variants. The PROJECT.md explicitly scopes this out: the milestone focuses on a single model variant. Adding model recovery would double the feature set and computational cost. | For this milestone, validate *one* model variant's parameter recovery and trajectory fidelity. Model recovery (confusion matrix) becomes a future milestone feature. |

### 2. Real Data Model Selection (AIC/BIC Comparison Across Variants)

| Why Avoid | What to Do Instead |
|-----------|-------------------|
| Model selection on real data is downstream of validation. Validating that the fitting pipeline works precedes deciding which model variant fits best. Doing both simultaneously conflates validation failures with genuine model differences. | First validate the pipeline (this milestone). Then use the validated pipeline for model selection (future milestone). |

### 3. Hierarchical / Multi-Subject Parameter Recovery

| Why Avoid | What to Do Instead |
|-----------|-------------------|
| Hierarchical Bayesian methods (e.g., MCMC, variational inference) are standard for multi-subject studies but this model uses maximum likelihood with multi-start optimization. Adding a hierarchical recovery framework would require a completely different estimation approach (EM, VI, or MCMC) and is far beyond scope. | Use the existing optimization-based pipeline. Report that recovery is assessed at the single-subject/aggregate level, not the hierarchical level. |

### 4. Over-Interpretation of Single-Seed Results

| Why Avoid | What to Do Instead |
|-----------|-------------------|
| A single simulation seed can give a misleadingly optimistic recovery picture. Reporting "perfect recovery" from one seed is a common mistake that reviewers will catch. | Run with at least 3-5 seeds and report mean and SD of recovery metrics. If running multiple seeds is too computationally expensive for this milestone, explicitly note this as a limitation in the output. |

### 5. Posterior Predictive Checks on Real Data (for this milestone)

| Why Avoid | What to Do Instead |
|-----------|-------------------|
| PPCs compare model-generated data to observed data. This is valuable but the milestone is specifically about simulation-based validation (ground truth known). Mixing simulation validation and real-data PPCs blurs the validation narrative. | Keep this milestone focused on known-ground-truth simulation. Save PPCs on real data for a subsequent milestone. |

### 6. Dynamically Generated Parameter Ranges

| Why Avoid | What to Do Instead |
|-----------|-------------------|
| Randomly sampling parameter values from distributions for recovery testing requires specifying priors, handling boundary issues, and introduces variability that complicates interpretation. For this validation, we want to know: does the pipeline recover ONE specific, interpretable parameter set? | Use manually specified, interpretable parameter values that correspond to plausible behavioral regimes. The user sets explicit values in `get_simulation_params()`. |

---

## Feature Dependencies

```
Ground-Truth Simulation ──┬──> Fit to Simulated Data ──┬──> Parameter Recovery Metrics
                           │                            │     (correlation, RMSE, sign, bias)
                           │                            ├──> NLL Sanity Check
                           │                            ├──> Exploration/Choice Accuracy
                           │                            └──> Belief Trajectory Comparison
                           │                                       │
                           │                            ┌──────────┘
                           │                            ▼
                           └──> Ground-Truth Trajectories ──> Trajectory Overlay
                                                            (uncertainty + value, per node)
                                                                │
                                                                ▼
                                                        Trajectory Metrics (MATE)
                                                                │
                                                                ▼
                                                        Combined Recovery Figure
                                                        (integrates all of the above)
```

**Key dependency chains:**

1. **Multiple seeds (Differentiator #4) enables:** Bias detection (Differentiator #5), recovery stability reporting. Without multiple seeds, these features are impossible or uninformative.

2. **Trajectory overlay (Differentiator #1) enables:** Trajectory metrics (Differentiator #6). You need aligned ground-truth and fitted trajectories before you can compute quantitative deviation metrics.

3. **Parameter recovery metrics (Table stakes #3-5) feed into:** Per-parameter summary table (Differentiator #3) and combined recovery figure (Differentiator #7).

4. **Simulation metadata preservation (Differentiator #9) is a prerequisite for:** All diagnostic plotting. Without metadata, you can't verify that you're comparing apples to apples.

5. **Belief trajectory comparison (Table stakes #9) requires:** The simulation step to save full per-trial `mu_traj` and `sigma_traj` arrays, not just the final belief state. This is a minor extension of the existing `simulate_trial_fixed_length` function.

---

## MVP Recommendation

For the first iteration of the validation pipeline, prioritize:

1. **Ground-truth simulation with explicit parameter specification** (Table stakes #1) -- modify `get_simulation_params()` to accept explicit parameter overrides
2. **Fitting the same model back** (Table stakes #2) -- already works via existing scripts
3. **Per-parameter recovery table** (Differentiator #3) -- cheap to implement, high information value
4. **NLL sanity check** (Differentiator #2) -- trivial to compute, catches optimizer failures
5. **Ground-truth vs. fitted trajectory overlay** (Differentiator #1) -- the single highest-value visual diagnostic
6. **Combined recovery figure** (Differentiator #7) -- builds on existing `3.5.plot_combined_diagnostics.py` layout

**Defer to later iterations:**
- Multiple simulation seeds (Differentiator #4) -- add after the single-seed pipeline is verified
- Trajectory metrics / MATE (Differentiator #6) -- requires trajectory overlay to be working first
- Per-parameter scatter plots (Table stakes #6) -- less informative for single-parameter-set validation (no x-axis variation)

---

## Complexity Summary

| Feature | Complexity | Dependencies | Existing Code? |
|---------|------------|-------------|----------------|
| Simulation data generation | Low-Med | None | Yes (2.4simulate) |
| Fit to simulated data | Low | Simulation output | Yes (2.5fit) |
| Pearson correlation | Low | Fitted params | No |
| RMSE | Low | Fitted params | No |
| Sign agreement | Low | Fitted params | No |
| True vs. recovered scatter | Low-Med | Fitted params | No |
| Exploration accuracy | Low | Belief trajectories | Yes (3.1) |
| Choice accuracy | Low | Belief trajectories | Yes (3.1) |
| Belief trajectory plot | Low-Med | Belief trajectories | Yes (3.3) |
| Obs sigma profiles | Low | Exploration params | Yes (3.2) |
| Trajectory overlay (GT vs. fitted) | **Medium** | Sim trajectories + fitted trajectories | **Partial** |
| NLL sanity check | Low | True params + fitted params | **Partial** |
| Per-parameter recovery table | Low | Recovery metrics | No |
| Multiple seed stability | **Medium** | All of the above | No |
| Bias detection | Low | Multiple seeds | No |
| MATE trajectory metric | **Medium** | Trajectory overlay | No |
| Combined recovery figure | **High** | All of the above | **Partial** (layout exists) |
| Metadata preservation | Low | Simulation output | Yes |

---

## Sources

- Wilson, R. C. & Collins, A. G. E. (2019). Ten simple rules for the computational modeling of behavioral data. *eLife*, 8, e49547. [DOI: 10.7554/eLife.49547](https://doi.org/10.7554/eLife.49547) -- **HIGH confidence** (seminal reference, widely cited)
- Xiong, Ji-An, Mattar & Wilson (2025). Deep Learning Improves Parameter Estimation in Reinforcement Learning Models. *bioRxiv*. [DOI: 10.1101/2025.03.21.644663](https://www.biorxiv.org/content/10.1101/2025.03.21.644663v2) -- **MEDIUM confidence** (preprint, not yet peer-reviewed)
- Radboud University (2025). Improving parameter recovery in computational models: Employing outlier-insensitive loss functions. *Computational Brain & Behavior*. [Repository link](https://repository.ubn.ru.nl/handle/2066/325789) -- **MEDIUM confidence** (journal publication)
- Karvelis et al. / Max Planck Institute (2025). Developing a battery of reliable computational assays for studying psychopathology. Presented at OHBM 2025. [Link](https://pure.mpg.de/pubman/faces/ViewItemOverviewPage.jsp?itemId=item_3683188_2) -- **MEDIUM confidence** (conference presentation)
- EMC2 R package, `recovery()` function documentation. [rdrr.io/cran/EMC2/man/recovery.html](https://rdrr.io/cran/EMC2/man/recovery.html) -- **HIGH confidence** (CRAN package documentation)
- Schwartenbeck & Friston (2016). Computational Phenotyping in Psychiatry: A Worked Example. *eNeuro*, 3(4). [DOI: 10.1523/ENEURO.0049-16.2016](https://www.eneuro.org/content/3/4/ENEURO.0049-16.2016.full) -- **HIGH confidence** (peer-reviewed tutorial)
- Benrimoh et al. (2022). Barriers and Solutions to the Adoption of Clinical Tools for Computational Psychiatry. [arXiv:2301.04570](https://arxiv.org/abs/2301.04570) -- **MEDIUM confidence** (preprint)
- dRiftDM R package vignette: How To Perform a Model Recovery. [CRAN vignette](http://ftp.nara.wide.ad.jp/pub/CRAN/web/packages/dRiftDM/vignettes/model_recovery.html) -- **HIGH confidence** (CRAN package vignette)
