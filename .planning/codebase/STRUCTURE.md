# Directory Structure

**Analyzed:** 2026-04-25

## Layout

```
Uncertainty/
├── data/                         # Raw & preprocessed experimental data
│   ├── explorationEyeTrackDemo_merged.csv
│   ├── explorationEyeTrackDemo_clean.joblib
│   └── explorationEyeTrackDemo_yy250402.mat
│
├── docs/                         # Project documentation (Chinese)
│   ├── task.md                   # Task definition (structured decision-making)
│   ├── model.md                  # Model problem definition
│   ├── procedural_design.md      # Procedural modeling design doc
│   ├── prompt.md                 # Prompt/instructions
│   └── slides/                   # LaTeX presentation source + compiled PDF
│
├── model/                        # Core model library (pure functions)
│   ├── __init__.py               # Public API — re-exports all symbols
│   ├── core.py                   # Bayesian update, probability, scoring
│   ├── forward.py                # Trial replay, belief trajectory I/O
│   ├── geometry.py               # Task geometry, legal paths, distance matrix
│   ├── loss.py                   # Per-trial negative log-likelihood
│   ├── batch.py                  # Batch NLL (numba + numpy backends)
│   ├── fit.py                    # Optimization pipeline (3-stage fitting)
│   ├── simulate.py               # Synthetic trial generation
│   └── utils.py                  # Validation, normalization, math helpers
│
├── scripts/                      # CLI entry points (numbered by pipeline stage)
│   ├── process_and_export_data.m # MATLAB data export
│   ├── 1.preprocess_data.py      # CSV → joblib preprocessing
│   ├── 2.0fit_subject_stages.py  # Single-subject 3-stage fit (v0)
│   ├── 2.1fit_subject_stages.py  # Variant (v1)
│   ├── 2.2fit_subject_stages.py  # Variant (v2)
│   ├── 2.3fit_model_grid.py      # Grid search over model variants
│   ├── 2.4simulate_model_grid.py # Grid simulation (NEW)
│   ├── 2.5fit_simulation_grid.py # Fit to simulated data (NEW)
│   ├── 2.9.plot_t0_belief_quality.py
│   ├── 3.1.plot_model_summary.py
│   ├── 3.2.plot_obs_sigma.py
│   ├── 3.3.plot_belief_over_time.py
│   ├── 3.4.analyze_exploration_left_right_ratio.py
│   ├── 3.5.plot_combined_diagnostics.py
│   ├── 3.6plot_simulation_combined_diagnostics.py  # (NEW)
│   └── figs_bak/                 # Backup of old figure outputs
│
├── tests/                        # Unit & integration tests
│   ├── test_model.py             # Core model unit tests
│   ├── test_batch.py             # Batch computation tests
│   ├── test_fit_script.py        # Script integration tests
│   ├── test_fit_model_grid.py
│   ├── test_fit_optimizer.py
│   ├── test_preprocess_data.py
│   ├── test_plot_model_summary.py
│   ├── test_plot_obs_sigma.py
│   ├── test_plot_combined_diagnostics.py
│   ├── test_plot_t0_belief_quality.py
│   ├── test_plot_uncertainty_over_time.py
│   ├── test_analyze_exploration_left_right_ratio.py
│   ├── test_fit_simulation_grid.py        # (NEW)
│   ├── test_simulate_model_grid.py        # (NEW)
│   └── test_plot_simulation_combined_diagnostics.py  # (NEW)
│
├── reference/                    # Reference implementation (older version)
│   ├── model/                    # Mirrors model/ structure
│   ├── scripts/                  # Mirrors scripts/ structure
│   ├── model.md
│   └── procedural_design.md
│
├── outputs/                      # Fitting results & figures
│   └── subject_fit/<spec_suffix>/  # Organized by model variant
│
├── figs/                         # Figures directory (mostly empty/gitignored)
├── environment.yaml              # Conda environment definition
├── .gitignore                    # Python-project gitignore
├── AGENTS.md                     # Developer/AI agent guide
└── .planning/                    # GSD planning artifacts (NEW)
    └── codebase/                 # This codebase map
```

## Naming Conventions

| Pattern | Usage |
|---------|-------|
| `test_<module>.py` | Tests mirror source module names |
| `scripts/<stage>.<sub>.py` | Pipeline stage numbering (`1.*` = preprocess, `2.*` = fit, `3.*` = plot) |
| `_private_function()` | Module-internal helpers (e.g., `_get_update_params`, `_jittered_start`) |
| `validate_*()` | Input validators in `utils.py` |
| `prepare_*()` | Data preparation functions in `batch.py` |
| `UPPER_CASE` | Constants: `LEGAL_PATHS`, `DEFAULT_MODEL_SPEC`, `EXPLORE_BOUNDS_BASE` |

## Key File Purposes

- `model/__init__.py` — The public API surface. All importable symbols are re-exported here with `__all__`.
- `AGENTS.md` — Developer onboarding. Contains project philosophy, run commands, code conventions, and anti-patterns.
- `docs/task.md` — The canonical task definition (Chinese). Defines the 14-node tree structure, trial flow, and reward rules.
- `docs/model.md` — The modeling problem definition. Establishes modeling stance (planning, not learning), model components, and current conventions.
- `reference/` — An older version of the `model/` and `scripts/` kept for comparison. NOT the active implementation.

## Unused/Stale Artifacts

- `scripts/figs_bak/` — Old PNG figures kept as backup, not regenerated
- `reference/` — Older model implementation, may diverge from active code
- `docs/slides/` — LaTeX aux files, compiled PDF — presentation artifacts, not code
- Three versions of fit scripts (`2.0`, `2.1`, `2.2`) — likely only one is primary
