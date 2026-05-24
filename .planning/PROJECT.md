# Uncertainty — Computational Model Validation

## What This Is

A 3-stage cognitive model codebase undergoing comprehensive cleanup and hardening before building a simulation-based validation pipeline. v1 focuses on refactoring the existing model code (eliminating redundancy, tightening validation, increasing test coverage, fixing known inconsistencies) while preserving all existing functionality. Subsequent milestones will implement the validation pipeline.

## Core Value

**Code correctness and maintainability** — ensure the model codebase is clean, well-tested, and internally consistent before adding validation layers on top.

## Requirements

### Validated

- ✓ 3-stage model (exploration → stopping → choice) — existing
- ✓ Bayesian belief updating with multiple update modes — existing
- ✓ Multi-start L-BFGS-B optimization pipeline — existing
- ✓ Numba-accelerated batch NLL computation — existing
- ✓ Model spec system (update_mode, normalization, enabled_biases) — existing
- ✓ Task geometry and path definitions — existing
- ✓ Real data preprocessing and fitting scripts — existing
- ✓ Simulation, fitting, and diagnostic plotting scripts (2.4, 2.5, 3.6) — existing
- ✓ mu_prior consistency (3.5) across simulation and fitting — validated in Phase 1
- ✓ Redundant fit scripts eliminated; single canonical 2.fit_subject_stages.py — validated in Phase 1
- ✓ reference/ directory archived; stale code removed from repo — validated in Phase 1
- ✓ Script naming unified to {stage}.{sub}.py — validated in Phase 1
- ✓ New scripts and tests tracked; .gitignore covers stale directories — validated in Phase 1

### Active

- [ ] Eliminate hardcoded shape assumptions (VALID-02)
- [ ] Unify node indexing conventions (VALID-03)
- [ ] Ensure model_spec propagation through all call chains (VALID-04)
- [ ] Add scaler validation for global_scaling normalization (VALID-05)
- [ ] Unify model public API exports (STRUCT-04)
- [ ] Add tests for new scripts (TEST-01)
- [ ] Fix parallel configuration (CONF-02, CONF-03)
- [ ] Document model_spec usage (DOC-03)

### Out of Scope

- Multi-model grid comparison — focus on single model variant
- Model structure changes (new update rules, policies) — use existing model as-is
- Real data analysis — simulation validation first
- New package setup (setup.py/pyproject.toml) — stays as scripts-based research code
- Validation pipeline (SIM, FIT, DIAG reqs) — deferred to v2 milestone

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
| v1 scope = code cleanup, not validation pipeline | Code must be clean and consistent before building validation on top | Implemented — Phase 1 complete |
| Single model variant for validation | Focus effort on validation quality, not model comparison | — Pending |
| Simulation-based validation (v2+) | Gold standard for verifying parameter recovery before real data | — Pending |
| mu_prior = 3.5 | Fixed to 3.5 in both simulation and fitting | Implemented — EXPLORE_FIXED_MU_PRIOR = 3.5 |
| Procedural code style preserved | No OOP refactoring; keep pure functions per existing convention | — Pending |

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
*Last updated: 2026-04-26 — Phase 1 complete*
