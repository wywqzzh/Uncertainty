# Architecture Patterns -- Simulation-Based Model Validation Pipeline

**Domain:** Computational cognitive model validation (parameter recovery + trajectory reconstruction)
**Researched:** 2026-04-25
**Confidence:** HIGH (verified against existing codebase and academic literature)

## Recommended Architecture

The validation pipeline is a **5-stage, disk-mediated data flow** organized as independently runnable scripts that compose into a single end-to-end validation:

```
                    SIMULATE                FIT                COMPARE             DIAGNOSE            VISUALIZE
                 ┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
  Real trial     │ 2.4simulate │     │ 2.5fit       │     │ (in-memory   │     │ (in-memory   │     │ 3.6plot      │
  structure  ──▶ │ _model_grid │ ──▶ │ _simulation  │ ──▶ │  comparison  │ ──▶ │  diagnostics  │ ──▶ │ _simulation  │ ──▶ paper-
  (joblib)       │ .py         │     │ _grid.py     │     │  metrics)    │     │  computation) │     │ _combined    │     quality
                 └─────────────┘     └──────────────┘     └──────────────┘     └──────────────┘     │ _diagnostics │     figures
                       │                    │                    │                    │              └──────────────┘
                       ▼                    ▼                    ▼                    ▼                    ▼
                 data/simulation/    outputs/simulation_fit/  ┌─────────────────────────────────────────────────┐
                 *_sim_clean.joblib  *_exploration_params.   │  Ground truth (sim metadata) vs fitted comparison  │
                 *_sim_metadata.jb   joblib                  │  done inside scripts, not serialized separately    │
                                     *_choice_params.joblib  └─────────────────────────────────────────────────┘
                                     *_exploration_belief.jb
```

### Design Philosophy

This architecture follows the Wilson & Collins (2019) "simulate and recover" framework (Rules 3-6), adapted to an **existing mature codebase** where the model, fitting, and plotting modules already exist. The validation pipeline is a **thin orchestration layer** that reuses these modules rather than duplicating them.

**Key principle:** Each stage is an independently runnable CLI script. Intermediate results are serialized to disk. This allows:
- Partial re-runs (re-fit without re-simulating)
- Inspection of intermediate artifacts
- Parallel execution across model variants (grid expansion)
- Clear provenance tracking

### Five Stages in Detail

#### Stage 1: SIMULATE -- Generate Synthetic Trial Data

**Script:** `scripts/2.4simulate_model_grid.py`
**Input:** Real trial structure from `data/*_clean.joblib` (trial templates with `node_rewards`)
**Output:** `data/simulation/<spec_suffix>/<dataset>_sim_clean.joblib` + `_sim_metadata.joblib`

**What it does:**
1. Read real trial templates (preserving trial count, reward structure, task geometry)
2. For each trial, run a fixed-length exploration simulation using ground-truth parameters
3. Record: fixation sequences, chosen paths, fixation probability vectors, choice probability vectors, raw regressor features, final belief state trajectories
4. Embed ground-truth parameters in metadata for later comparison
5. Save simulated DataFrame + metadata as serialized joblib files

**Integration points with existing code:**
| Existing Module | How Used |
|----------------|----------|
| `model/core.py` | `bayesian_update`, `fixation_prob`, `choice_prob`, `compute_path_stats`, `build_exploration_continuous_regressors`, `build_choice_continuous_regressors` |
| `model/forward.py` | `init_belief`, `_get_update_params` |
| `model/geometry.py` | `build_geometry` (dist_matrix, path_indices, side masks) |
| `model/utils.py` | `normalize_model_spec`, `model_spec_suffix`, `zscore_matrix_columns` |
| `model/fit.py` | `get_default_explore_params` (as starting point for simulation params) |

**Key design decision:** Simulation uses the _same_ core model functions as the fitting pipeline. This ensures the generative process and fitting process share identical model math -- a critical requirement for valid parameter recovery (Wilson & Collins Rule 5).

**Normalization handling:** When `global_scaling` normalization is active, the simulate stage runs a pilot pass with `raw` normalization to compute z-score statistics, then re-runs with those statistics applied. This mirrors exactly what the fitting pipeline does during real data fitting.

#### Stage 2: FIT -- Fit Model to Simulated Data

**Script:** `scripts/2.5fit_simulation_grid.py`
**Input:** `data/simulation/<spec_suffix>/<dataset>_sim_clean.joblib`
**Output:** `outputs/simulation_fit/<sim_spec>/<fit_spec>/<dataset>_sim_<optimizer>_exploration_params.joblib` + `_choice_params.joblib` + `_exploration_belief.joblib`

**What it does:**
1. Expands simulation data x model variant combinations into a task grid
2. For each task, shells out to `scripts/2.0fit_subject_stages.py` with the simulated joblib as input
3. The existing fit script treats simulated data exactly like real subject data -- same 3-stage pipeline (exploration -> stopping -> choice)
4. Runs tasks in parallel via `ThreadPoolExecutor` (each task pinned to 1 thread)
5. Writes a CSV summary of all fit results (status, timing, log paths)

**Integration points:**
| Existing Module | How Used |
|----------------|----------|
| `scripts/2.0fit_subject_stages.py` | Invoked as subprocess -- complete reuse of existing fitting pipeline |
| `model/fit.py` | `fit_exploration`, `fit_stopping`, `fit_choice` called by the subprocess |
| `model/batch.py` | Batch NLL computation for optimization |
| `model/forward.py` | Belief trajectory computation after fitting |

**Key design decision:** Fitting is done via subprocess invocation, not direct function calls. This is a pragmatic choice:
- The existing fit script is a CLI entry point with its own argparse interface
- Subprocess invocation provides full environment isolation (OMP/MKL/NUMBA thread limits)
- Each fit task gets its own log file for debugging
- Avoids Python-level import conflicts between fit script versions

**Tradeoff acknowledged:** Subprocess invocation adds overhead (~0.5-1s per task startup). This is acceptable because fitting tasks run for seconds to minutes each, making startup overhead negligible. For very rapid fitting scenarios, direct function calls would be faster.

#### Stage 3: COMPARE -- Ground Truth vs Fitted (In-Memory)

Not a standalone script -- comparison logic lives inside the DIAGNOSE stage and the VISUALIZE stage. However, conceptually it is a distinct stage:

**What it does:**
1. Load fitted parameters from Stage 2 output
2. Load ground-truth parameters from Stage 1 metadata
3. Compute recovery metrics:
   - **Parameter recovery:** correlation (Pearson/Spearman) between true and recovered parameters, signed bias, absolute error
   - **Sign agreement:** proportion of parameters where sign(true) == sign(recovered)
   - **Magnitude ordering:** whether the relative ordering of parameter values is preserved
   - **Trajectory recovery:** correlation between ground-truth and fitted mu/sigma belief trajectories at each fixation step

**Why in-memory:** The comparison is fast (O(params * trials)) and deterministic given the serialized inputs. Serializing comparison results would add complexity without enabling partial re-runs. The comparison is re-computed each time visualization runs, keeping provenance simple.

#### Stage 4: DIAGNOSE -- Compute Validation Metrics (In-Memory)

Not a standalone script. Diagnostic computation is done inside `scripts/3.6plot_simulation_combined_diagnostics.py` via module import of existing plotting scripts.

**What it computes:**
| Diagnostic | Source Module | What It Measures |
|-----------|--------------|------------------|
| Stepwise top-1 accuracy | `3.1.plot_model_summary.py` | How often the model's highest-probability fixation matches the simulated fixation |
| Choice accuracy metrics | `3.1.plot_model_summary.py` | How often the model selects the same path as the simulation |
| Behavioral parameter extraction | `3.1.plot_model_summary.py` | Summary statistics from fitted exploration/choice params |
| Belief over time | `3.3.plot_belief_over_time.py` | Evolution of value and uncertainty estimates across fixation steps |
| Observation sigma profiles | `3.2.plot_obs_sigma.py` | How observation noise parameters vary with inter-node distance |

**Integration pattern:** Module import via `importlib` -- the visualization script loads existing plot scripts as modules and calls their internal functions directly, bypassing their CLI interfaces. This is an existing pattern in the codebase (`3.5.plot_combined_diagnostics.py` does the same thing).

#### Stage 5: VISUALIZE -- Produce Paper-Quality Figures

**Script:** `scripts/3.6plot_simulation_combined_diagnostics.py`
**Input:** Simulation data + fit results + computed diagnostics
**Output:** `scripts/simulation_figs/<spec_suffix>/<dataset>__sim-<sim_spec>__<optimizer>_combined_diagnostics.png`

**What it produces:**
A multi-panel figure combining:
1. Parameter recovery scatter plots (true vs fitted for each parameter)
2. Belief trajectory comparison (ground-truth mu/sigma vs fitted mu/sigma over fixation steps)
3. Fixation prediction accuracy (top-1 and top-3 hit rates)
4. Choice prediction accuracy
5. Observation noise diagnostic plots

**Integration:** Delegates actual plotting to `3.5.plot_combined_diagnostics.py`'s `plot_combined_diagnostics()` function. The simulation-specific wrapper handles:
- Resolving simulation-specific file paths (dual spec nesting: sim_spec/fit_spec)
- Loading ground-truth parameters from metadata
- Adding ground-truth overlays to standard diagnostic plots
- Organizing output by simulation variant

### Component Boundaries

```
┌────────────────────────────────────────────────────────────────┐
│                     VALIDATION ORCHESTRATION                     │
│  scripts/2.4simulate_model_grid.py       (Stage 1: Simulate)   │
│  scripts/2.5fit_simulation_grid.py       (Stage 2: Fit)        │
│  scripts/3.6plot_simulation_combined_diagnostics.py (Stages 4-5)│
│  Tests: tests/test_simulate_model_grid.py                      │
│         tests/test_fit_simulation_grid.py                      │
│         tests/test_plot_simulation_combined_diagnostics.py     │
└───────────────┬────────────────────────────────────────────────┘
                │ imports / subprocess invokes
                ▼
┌────────────────────────────────────────────────────────────────┐
│                     EXISTING MODEL LIBRARY                       │
│  model/core.py         ── Bayesian update, probabilities       │
│  model/forward.py      ── Trial replay, belief trajectories    │
│  model/geometry.py     ── Task structure, distances            │
│  model/loss.py         ── Per-trial NLL                        │
│  model/batch.py        ── Batch NLL (numba+numpy backends)    │
│  model/fit.py          ── 3-stage optimization pipeline        │
│  model/simulate.py     ── Existing stochastic simulation       │
│  model/utils.py        ── Validation, normalization, spec      │
└────────────────────────────────────────────────────────────────┘
                │ imports (via importlib for scripts)
                ▼
┌────────────────────────────────────────────────────────────────┐
│                     EXISTING PLOTTING SCRIPTS                    │
│  scripts/3.1.plot_model_summary.py     ── Top-1 accuracy,      │
│                                           behavioral params    │
│  scripts/3.2.plot_obs_sigma.py         ── Observation noise    │
│                                           profiles             │
│  scripts/3.3.plot_belief_over_time.py  ── Belief trajectories  │
│  scripts/3.5.plot_combined_diagnostics.py ── Multi-panel       │
│                                              figure assembly   │
└────────────────────────────────────────────────────────────────┘
```

### Data Flow (Detailed)

```
STEP 1: SIMULATE
  Real trial template (DataFrame with node_rewards, trial_uid)
  │
  ├─ Build geometry (dist_matrix, path_indices, side masks)
  ├─ For global_scaling: pilot run with raw norm → compute zscore stats
  │
  └─ For each trial:
       ├─ init_belief(mu_prior, sigma_prior) → mu_0, sigma_0
       │
       └─ For each fixation step t in 0..exploration_length:
            ├─ build_exploration_continuous_regressors(mu_t, sigma_t, current_node)
            ├─ fixation_prob(...) → 14-way probability vector
            ├─ rng.choice(14, p=prob) → chosen fixation node
            ├─ bayesian_update(mu_t, sigma_t, chosen_node) → mu_{t+1}, sigma_{t+1}
            └─ Record: fixation_seq[t], fix_prob_seq[t], raw_features[t]
       │
       ├─ compute_path_stats(mu_final, sigma_final) → mu_path, sigma_path
       ├─ choice_prob(mu_path, sigma_path) → 8-way probability vector
       ├─ rng.choice(8, p=choice_probs) → chosen_path
       │
       └─ Output row: original trial columns + fixation_seq, chosen_path,
                      simulation metadata columns, hidden state trajectories

  Save: data/simulation/<spec>/<dataset>_sim_clean.joblib
        data/simulation/<spec>/<dataset>_sim_metadata.joblib
          ├─ ground_truth explore_params (dict)
          ├─ ground_truth choice_params (dict)
          ├─ model_spec used for simulation
          ├─ normalization_stats (if global_scaling)
          ├─ seed, exploration_length, n_trials

STEP 2: FIT
  For each (dataset × sim_spec × fit_spec) combination:
  │
  ├─ subprocess.run(python 2.0fit_subject_stages.py
  │     --joblib-path data/simulation/<sim_spec>/<dataset>_sim_clean.joblib
  │     --output-dir outputs/simulation_fit/<sim_spec>/
  │     --update-mode <fit_update_mode>
  │     --normalization <fit_normalization>
  │     --biases <fit_biases>
  │     --optimizer de_lbfgsb --backend numba --n-restarts 3)
  │
  └─ Output: outputs/simulation_fit/<sim_spec>/<fit_spec>/
              ├─ <dataset>_sim_<optimizer>_exploration_params.joblib
              │    └─ {param_name: fitted_value, ...}
              ├─ <dataset>_sim_<optimizer>_choice_params.joblib
              │    └─ {beta_choice_v: fitted_value, beta_choice_u: fitted_value}
              └─ <dataset>_sim_<optimizer>_exploration_belief.joblib
                   └─ [per-trial mu/sigma trajectories at each fixation step]

STEP 3-4: COMPARE + DIAGNOSE (in-memory inside Stage 5)
  │
  ├─ Load: simulation metadata (ground truth params)
  ├─ Load: fitted params (exploration + choice)
  ├─ Load: belief trajectories (from fit output)
  ├─ Load: simulation DataFrame (fixation sequences, chosen paths)
  │
  ├─ Compute recovery metrics:
  │    ├─ Parameter correlation: corr(true_params, fitted_params)
  │    ├─ Sign agreement: mean(sign(true) == sign(fitted))
  │    ├─ Relative magnitude: rank correlation of parameter vectors
  │    └─ Trajectory MSE: mean((mu_true - mu_fitted)^2) per step
  │
  ├─ Compute diagnostic metrics (via imported plot scripts):
  │    ├─ Stepwise top-1 accuracy: fraction of fixations correctly predicted
  │    ├─ Choice accuracy: fraction of path choices correctly predicted
  │    ├─ Belief over time: mu/sigma trajectories from fitted model
  │    └─ Obs sigma profiles: noise parameters vs distance
  │
  └─ Assemble into diagnostics dict (passed to plotting function)

STEP 5: VISUALIZE
  │
  ├─ Call 3.5's plot_combined_diagnostics(diagnostics_dict, output_path, title)
  │    ├─ Panel 1: Parameter recovery scatter (true vs fitted, colored by param group)
  │    ├─ Panel 2: Belief trajectory comparison (ground truth overlay on fitted trajectories)
  │    ├─ Panel 3: Fixation prediction accuracy (bar chart / confusion matrix)
  │    ├─ Panel 4: Choice prediction accuracy
  │    └─ Panel 5: Observation noise diagnostics
  │
  └─ Save: scripts/simulation_figs/<fit_spec>/
           <dataset>__sim-<sim_spec>__<optimizer>_combined_diagnostics.png
```

## Patterns to Follow

### Pattern 1: Script-as-Interface (CLI Entry Points)

**What:** Each pipeline stage is a standalone Python script with argparse. Stages communicate through serialized files on disk, not through Python module imports.

**When:** Every stage that produces or consumes persistent artifacts. This is the existing codebase convention.

**Why for validation pipeline:**
- Enables partial re-runs (re-fit without re-simulating; re-plot without re-fitting)
- Allows grid expansion: the fit script iterates over model variant combinations
- Preserves provenance: file paths encode simulation and fit specification
- Matches existing codebase conventions (numbered scripts, argparse interfaces)

**Example:**
```python
# Stage 2 invokes Stage 1's output as input:
python scripts/2.5fit_simulation_grid.py \
    --simulation-data-dir data/simulation \
    --fit-script scripts/2.0fit_subject_stages.py \
    --output-dir outputs/simulation_fit
```

### Pattern 2: Module Import via importlib (Cross-Script Reuse)

**What:** Visualization scripts import other scripts as modules using `importlib.util.spec_from_file_location` to call their internal functions directly.

**When:** When a script needs to reuse computation logic from another script without duplicating code.

**Why for validation pipeline:**
- The `3.6` script needs to compute the same diagnostics as `3.5` but with simulation-specific input paths
- Importing `3.5` as a module and calling its `plot_combined_diagnostics()` avoids duplicating the multi-panel figure assembly logic
- This pattern is already established in the codebase (3.5 imports from 3.1, 3.2, 3.3)

**Caveat:** This pattern couples scripts. Changes to imported scripts' internal APIs can break the importer. Mitigation: the test suite (`test_plot_simulation_combined_diagnostics.py`) verifies the import chain works.

### Pattern 3: Grid Expansion (Cartesian Product of Variants)

**What:** Validation tasks are generated as the Cartesian product of simulation variants and fitting variants, then executed in parallel.

**When:** When validating a model family (multiple `update_mode`, `normalization`, `enabled_biases` combinations).

**Why for validation pipeline:**
- Ensures parameter recovery works across the full model variant space
- Detects variant-specific failures (e.g., recovery succeeds for `init_sigma` but fails for `separate`)
- Parallel execution makes the grid tractable

**Implementation:**
```python
# In 2.5fit_simulation_grid.py:
for dataset in datasets:
    for sim_spec in simulation_specs:
        for fit_spec in fitting_specs:
            tasks.append(FitTask(dataset, sim_spec, fit_spec, ...))
# Execute in ThreadPoolExecutor
```

### Pattern 4: Dual Normalization Pass (global_scaling)

**What:** When normalization is `global_scaling`, simulation runs a pilot pass with `raw` normalization to compute z-score statistics, then re-runs with those statistics.

**When:** Any simulation or fitting using `global_scaling` normalization.

**Why for validation pipeline:**
- The fitting pipeline uses global_scaling normalization on real data
- For valid parameter recovery, the simulation must use the same normalization pipeline
- The two-pass approach ensures simulation normalization statistics are computed from the simulated data distribution, not from real data

**Implementation:** Already present in `scripts/2.4simulate_model_grid.py` (lines 229-247, 265-280).

## Anti-Patterns to Avoid

### Anti-Pattern 1: Simulation That Uses Different Math Than Fitting

**What:** Writing separate simulation code that does not go through the same core model functions used by the fitting pipeline.

**Why bad:** Parameter recovery is only valid if the generative model and the fitting model share identical mathematical structure. Any divergence means you are testing recovery of a _different_ model than the one you will interpret on real data.

**Instead:** Use the same `core.py` functions for both simulation and fitting. The `2.4simulate_model_grid.py` script imports from `model/core.py`, `model/forward.py`, and `model/geometry.py` -- the exact same modules used by the fitting pipeline.

**Detection:** If a parameter recovery correlation is low, first suspect: are simulation and fitting using the same functions? Check import statements.

### Anti-Pattern 2: Hardcoding Ground-Truth Parameters

**What:** Using fixed, manually-tuned parameter values for all simulations without documenting or varying them.

**Why bad:** Recovery that works for one parameter set may fail for others. Parameter identifiability is parameter-value-dependent (e.g., some parameters are only identifiable when they are far from bounds).

**Instead:** The `get_simulation_params()` function in `2.4simulate_model_grid.py` provides per-dataset, per-spec parameter customization. Document which parameter values were used. For rigorous validation, consider sampling parameters from empirically-informed ranges rather than using point values.

**Current state:** The codebase uses point values (hand-tuned). This is acceptable for initial validation against a known parameter set, but should be noted as a limitation.

### Anti-Pattern 3: Comparing Fitted Parameters Without Ground Truth in the Same Coordinate System

**What:** Loading fitted parameters and ground-truth parameters without verifying they are in the same parameter space (same keys, same normalization, same enabled biases).

**Why bad:** A model spec mismatch means fitted parameters might have different keys than ground-truth parameters, making comparison meaningless or silently wrong.

**Instead:** Validate that simulation and fit model specs are compatible before comparison. The metadata saves the simulation spec; the fit output directory encodes the fit spec. Compare only matching parameter keys.

### Anti-Pattern 4: Single-Thread Pitfall for Numba Code

**What:** Running multiple fit tasks with numba-accelerated batch computation in the same process without thread limiting.

**Why bad:** Numba's JIT-compiled functions can spawn threads for parallel operations. When multiple fit tasks run concurrently, thread contention causes severe slowdown (worse than sequential execution).

**Instead:** The `2.5fit_simulation_grid.py` script already handles this:
- Each fit task runs as a subprocess with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1`
- The orchestrator uses `ThreadPoolExecutor` with `max_workers = cpu_count // 2`
- Each subprocess is pinned to 1 thread, avoiding contention

## Scalability Considerations

| Concern | At 1 dataset, 1 spec | At 3 datasets, 3 specs | At 10 datasets, 5 specs |
|---------|---------------------|----------------------|------------------------|
| Simulation time | Seconds | Minutes | ~30 minutes |
| Fit tasks | 1 | 27 (3x3x3) | 250 (10x5x5) |
| Fit wall-clock (parallel) | Minutes | ~10 minutes | ~1-2 hours |
| Disk usage | ~10 MB | ~100 MB | ~1 GB |
| Plot generation | 1 figure | 27 figures | 250 figures |

**For the current milestone (single model variant, up to 3 datasets):** all stages run in < 30 minutes on a modern laptop.

**If scaling to larger grids:** consider:
- Running simulation on a compute cluster (each dataset is independent)
- Using the `--skip-existing` flag for fit tasks (avoids re-fitting)
- Batching plot generation with the existing grid iteration pattern

## Integration Points Summary

| Pipeline Stage | Integrates With | Integration Type | Data Direction |
|---------------|----------------|-----------------|----------------|
| Simulate (2.4) | `model/core.py` | Import | Reads model functions |
| Simulate (2.4) | `model/forward.py` | Import | Reads `init_belief`, `_get_update_params` |
| Simulate (2.4) | `model/geometry.py` | Import | Reads `build_geometry` |
| Simulate (2.4) | `model/utils.py` | Import | Reads normalization, spec helpers |
| Simulate (2.4) | `model/fit.py` | Import | Reads `get_default_explore_params` |
| Fit (2.5) | `scripts/2.0fit_subject_stages.py` | Subprocess | Passes CLI args, reads output files |
| Fit (2.5) | `model/utils.py` | Import | Reads `model_spec_suffix`, `normalize_model_spec` |
| Plot (3.6) | `scripts/3.5.plot_combined_diagnostics.py` | importlib | Calls `plot_combined_diagnostics()` |
| Plot (3.6) | `scripts/3.1.plot_model_summary.py` | importlib (via 3.5) | Calls compute functions |
| Plot (3.6) | `scripts/3.2.plot_obs_sigma.py` | importlib (via 3.5) | Calls compute functions |
| Plot (3.6) | `scripts/3.3.plot_belief_over_time.py` | importlib (via 3.5) | Calls compute functions |
| Plot (3.6) | `model/utils.py` | Import | Reads `model_spec_suffix`, `normalize_model_spec` |

## Build Order Implications

The pipeline stages have strict dependencies. This maps directly to phase ordering in the roadmap:

```
Phase dependency chain:
  model library (existing) ──▶ Simulate (2.4) ──▶ Fit (2.5) ──▶ Plot (3.6)
                                    │                   │              │
                                    ▼                   ▼              ▼
                              Requires:            Requires:       Requires:
                              core, forward,       existing fit    Stage 1 output +
                              geometry, utils,     script (2.0),   Stage 2 output +
                              fit (for defaults)   Stage 1 output  plot scripts
```

**Cannot be parallelized across stages** -- each stage consumes the output of the previous stage.

**Can be parallelized within stages:**
- Stage 1: Each dataset can be simulated independently
- Stage 2: Each (dataset, sim_spec, fit_spec) task is independent; already uses ThreadPoolExecutor
- Stage 3: Each (dataset, spec combination) can be plotted independently

**What already exists (as of 2026-04-25):**
- All three scripts (2.4, 2.5, 3.6) are already written
- All three test files are already written
- The simulation and fitting directories already exist with initial output
- What remains: integrate into the roadmap, verify correctness, produce paper-quality figures

## Sources

- Wilson, R. C., & Collins, A. G. (2019). "Ten simple rules for the computational modeling of behavioral data." *eLife*, 8, e49547. -- The canonical simulate-and-recover framework. Rules 3-6 define this pipeline.
- Zot, M. (2026). "Recovery-First Metacognitive Science: A Preregisterable Measurement-Standard and Claim-Licensing Protocol." *PhilArchive*. -- Four-gate recovery pipeline (G0-G3) providing the academic framework that this architecture instantiates.
- Existing codebase analysis: `.planning/codebase/ARCHITECTURE.md` -- Module boundaries, data flow, build order of the existing 3-stage model.
- Existing scripts: `scripts/2.4simulate_model_grid.py`, `scripts/2.5fit_simulation_grid.py`, `scripts/3.6plot_simulation_combined_diagnostics.py` -- Verified implementation matches this architecture document.
