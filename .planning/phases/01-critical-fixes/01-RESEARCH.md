# Phase 01 Research: critical-fixes

**Researched:** 2026-04-26  
**Confidence:** HIGH (codebase inspection + all canonical references verified)

## Research Questions

### Q1: Where exactly is the mu_prior bug?
**Finding:** In `scripts/1.simulate_model_grid.py` line 60, `default_simulation_explore_params()` sets `"mu_prior": 0.0`.  
**Impact:** Simulated agents start from zero-knowledge prior (mu0 = 0.0 for all nodes), while the fitting pipeline assumes mu0 = 3.5. This creates a structural data-generation mismatch. The fitted `sigma_prior` absorbs the error, distorting all belief-related parameter recovery.  
**Canonical source:** `model/batch.py:37` — `EXPLORE_FIXED_MU_PRIOR = 3.5` and `EXPLORE_FIXED_PARAMS = {"mu_prior": 3.5}` (line 38-40).  
**Affected downstream:** `model/forward.py:59` reads `mu_prior = float(explore_params["mu_prior"])` — correct and flexible, no change needed.  
**Resolution:** Change line 60 from `0.0` to `3.5` (or import `EXPLORE_FIXED_MU_PRIOR` from model).

### Q2: Can `EXPLORE_FIXED_MU_PRIOR` be imported directly from model?
**Finding:** `model/__init__.py` exports `EXPLORE_FIXED_PARAMS` (the dict, line 1-3, 81) but does NOT export `EXPLORE_FIXED_MU_PRIOR` (the scalar).  
**Options:** (a) Add `EXPLORE_FIXED_MU_PRIOR` to `model/__init__.py` exports, (b) import directly from `model.batch`, (c) hardcode `3.5` with a comment referencing the source. Agent's discretion per D-01.

### Q3: Which scripts violate the naming convention?
**Finding:** Only `scripts/3.6plot_simulation_combined_diagnostics.py` is missing the dot separator between stage number and description. All other scripts follow `{stage}.{sub}.py` pattern.  
**Rename target:** `scripts/3.6.plot_simulation_combined_diagnostics.py` (D-06).

### Q4: Is `reference/` tracked in git?
**Finding:** Yes. `git ls-files reference/` returns multiple files. All 9 .py files differ from the active `model/` copies per CONCERNS.md. The directory must be archived to `~/archives/uncertainty_ref/` and removed from git tracking with `git rm -r reference/`.

### Q5: What .gitignore patterns are missing?
**Finding:** `scripts/figs_bak/` and `scripts/simulation_figs/` exist on disk but are not explicitly gitignored (currently covered only by `*.png` rule which ignores the files inside but not the directory). `__pycache__/` is already covered by the existing `__pycache__/` rule. Need to add `**/figs_bak/` and `**/simulation_figs/`.

### Q6: Are new scripts (2.4, 2.5, 3.6) and their tests tracked?
**Finding:** `git status` is clean — no untracked files. All scripts and tests listed in D-09 are tracked. CONCERNS.md's report of untracked files is stale (dated 2026-04-25; files have since been committed).

### Q7: Is script consolidation (D-05) already complete?
**Finding:** Yes. Git history contains commit `e9ff945` ("脚本整理") which merged variants 2.0, 2.1, 2.2 into the single canonical `2.fit_subject_stages.py`. The old variants no longer exist on disk.

### Q8: What are the exact lines in model/batch.py that use EXPLORE_FIXED_MU_PRIOR?
**Finding:**
- Line 37: Definition — `EXPLORE_FIXED_MU_PRIOR = 3.5`
- Lines 38-40: Dictionary — `EXPLORE_FIXED_PARAMS = {"mu_prior": EXPLORE_FIXED_MU_PRIOR}`
- Lines ~160-175: numba kernel — uses `EXPLORE_FIXED_MU_PRIOR` for initial belief state (per CONTEXT.md §44-48)
- Lines ~670-680: batch vectorized — also uses `EXPLORE_FIXED_MU_PRIOR` (per CONTEXT.md §49)

### Q9: What tests exist and do they pass?
**Finding:** 15 test files in `tests/`, including tests for the new simulation scripts. All 15 tests in `test_model.py` pass (pytest: 15 passed in 0.77s). Broader test suite not run yet — should be verified after changes.

## Risk Assessment

| Risk | Severity | Mitigation |
|------|----------|------------|
| mu_prior: renaming `3.6plot` breaks imports in test files | Low | Test file is `test_plot_simulation_combined_diagnostics.py` — grep for old filename references before rename |
| Removing `reference/` breaks nothing | None | No code imports from `reference/` — all imports use `model/` |
| .gitignore changes cause unexpected exclusions | Low | Only adds patterns; existing exclusions unchanged |

## Out of Scope

- Adding `mu_prior` to optimization vector (D-02 explicitly defers)
- Comprehensive test suite run (belongs in verification step)
- Dependency pinning (Phase 3)
- Architecture changes beyond the listed fixes
