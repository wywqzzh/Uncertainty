# Uncertainty — Computational Model Validation

## What This Is

A model validation pipeline for a 3-stage cognitive model of decision-making under uncertainty. Using simulated data from the model itself, we verify that fitting procedures can recover ground-truth parameters (magnitude and sign) and faithfully reconstruct the latent uncertainty/value trajectories that drive exploration behavior. Output is paper-quality diagnostic figures.

## Core Value

**Parameter recovery and trajectory validation** — prove the model fitting pipeline correctly recovers what it claims to measure before interpreting real behavioral data.

## Requirements

### Validated

- ✓ 3-stage model (exploration → stopping → choice) — existing
- ✓ Bayesian belief updating with multiple update modes — existing
- ✓ Multi-start L-BFGS-B optimization pipeline — existing
- ✓ Numba-accelerated batch NLL computation — existing
- ✓ Model spec system (update_mode, normalization, enabled_biases) — existing
- ✓ Task geometry and path definitions — existing
- ✓ Real data preprocessing and fitting scripts — existing

### Active

- [ ] Simulate synthetic trial data from a known model (ground truth parameters)
- [ ] Fit the same model back to simulated data
- [ ] Compare fitted uncertainty/value trajectories against ground truth trajectories
- [ ] Assess parameter recovery: relative magnitude ordering and sign agreement
- [ ] Produce paper-quality combined diagnostic figures

### Out of Scope

- Multi-model grid comparison — focus on a single model variant for this milestone
- Model structure changes (new update rules, new policies) — use existing model as-is
- Real data analysis — simulation validation first

## Context

- **Codebase:** Python 3.10 research codebase, ~14 model scripts, ~30 test files
- **Model:** 3-stage — exploration (14-way softmax), stopping (sigmoid boundary), choice (8-way softmax)
- **Key scripts already created:** `2.4simulate_model_grid.py`, `2.5fit_simulation_grid.py`, `3.6plot_simulation_combined_diagnostics.py`
- **Pipeline stage:** Model is built and fits real data. Next step is validation before interpreting results.
- **Language:** Chinese (docs, comments) mixed with English code

## Constraints

- **Model variant:** Single model variant (not grid) for this milestone
- **Quality:** Paper-ready figures — publication quality
- **Stack:** Must use existing model code in `model/`, no new dependencies
- **Python:** 3.10, conda environment `uncertainty`

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Single model variant for validation | Focus effort on validation quality, not model comparison | — Pending |
| Simulation-based validation | Gold standard for verifying parameter recovery before real data | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition:**
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone:**
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-04-25 after initialization*
