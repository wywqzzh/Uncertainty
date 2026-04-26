# Phase 1: critical-fixes - Context

**Gathered:** 2026-04-26
**Status:** Ready for planning

<domain>
## Phase Boundary

Eliminate critical inconsistencies and clean up the codebase: resolve the mu_prior mismatch between simulation and fitting, consolidate or remove redundant scripts/code, unify entry conventions, and commit all untracked work. After this phase, the codebase should be internally consistent — no silent parameter divergences, no stale clones, no untracked files.

</domain>

<decisions>
## Implementation Decisions

### mu_prior Resolution Strategy
- **D-01:** Fix mu_prior to 3.5 in both simulation and fitting. The constant `EXPLORE_FIXED_MU_PRIOR = 3.5` in `model/batch.py` is the single source of truth. The simulation script `scripts/1.simulate_model_grid.py` line 60 currently sets `"mu_prior": 0.0` — this must be changed to use `EXPLORE_FIXED_MU_PRIOR` or `3.5`.
- **D-02:** mu_prior remains a fixed parameter (not added to the optimization vector). Adding it to the optimization vector would increase parameter dimensionality and exacerbate existing identifiability issues with sigma_prior/sigma_min_init.
- **D-03:** The fix must update three locations: (1) `scripts/1.simulate_model_grid.py:60` — change `0.0` to `3.5` or import from batch, (2) verify `model/batch.py` `EXPLORE_FIXED_PARAMS` remains `3.5`, (3) verify `model/forward.py:59-64` reads `mu_prior` from `explore_params` dict (already correct).
- **D-04:** After the fix, the simulation will generate data with agents starting from a belief that node values are ~3.5 (near the mean reward), not from zero-knowledge. This is consistent with how the fitting pipeline interprets the prior.

### Script Consolidation and Naming
- **D-05:** Script consolidation (STRUCT-01) is complete — git commit `e9ff945` ("脚本整理") merged the three fit script variants (2.0, 2.1, 2.2) into a single `2.fit_subject_stages.py`. The old variants no longer exist on disk. Executor should verify the canonical version has no functional regressions.
- **D-06:** Script naming unified to `{stage}.{sub}.py` pattern. Fix `3.6plot_simulation_combined_diagnostics.py` → `3.6.plot_simulation_combined_diagnostics.py` (missing dot separator). Verify all scripts follow the convention.

### reference/ Directory Disposition
- **D-07:** Archive `reference/` to project-external location: `mv reference/ ~/archives/uncertainty_ref/`. The directory contains old model/ and scripts/ copies that have diverged from the active code (all 9 .py files differ from model/). Stale code is preserved for reference but removed from the active repo.

### Git and Configuration Cleanup
- **D-08:** Update `.gitignore` only — add patterns for `**/figs_bak/`, `**/simulation_figs/`. Do NOT delete existing stale files on disk (e.g., `scripts/figs_bak/*.png`), just ensure they are excluded from git tracking. `scripts/__pycache__/` is already covered by existing `__pycache__/` rule.
- **D-09:** All new scripts and tests are already tracked in git (verified 2026-04-26): `1.simulate_model_grid.py`, `2.fit_simulation_grid.py`, `3.6plot_simulation_combined_diagnostics.py`, `test_simulate_model_grid.py`, `test_fit_simulation_grid.py`, `test_plot_simulation_combined_diagnostics.py`.

### the agent's Discretion
- How to import `EXPLORE_FIXED_MU_PRIOR` in the simulation script (direct import from `model/batch.py` vs hardcoding the value with a comment) — agent decides, but the value must be 3.5 and traceable.
- Exact script rename target for `3.6plot` (e.g., `3.6.plot_simulation_combined_diagnostics.py` or `3.6.plot_X.py`) — agent decides, follows `{stage}.{sub}` pattern.
- Archive command details for `reference/` — agent ensures it ends up at `~/archives/uncertainty_ref/`.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Model Architecture and Data Flow
- `model/batch.py` §35-40 — `EXPLORE_FIXED_MU_PRIOR = 3.5` and `EXPLORE_FIXED_PARAMS` dict, the single source of truth for fixed exploration parameters
- `model/forward.py` §56-83 — `init_belief()` function that reads `mu_prior` from `explore_params` dict
- `model/batch.py` §160-175 — numba kernel using `EXPLORE_FIXED_MU_PRIOR` for initial belief state
- `model/batch.py` §670-680 — batch vectorized version using `EXPLORE_FIXED_MU_PRIOR`

### Simulation Pipeline
- `scripts/1.simulate_model_grid.py` §50-75 — `default_simulation_explore_params()` with `mu_prior: 0.0` (the bug location)

### Project Conventions
- `AGENTS.md` — Project structure, naming conventions, code style rules
- `.planning/codebase/CONVENTIONS.md` — Coding standards, validation philosophy, import patterns
- `.planning/codebase/CONCERNS.md` — Known technical debt and fragile areas
- `.planning/codebase/STRUCTURE.md` — Directory layout and naming patterns

### Research Findings
- `.planning/research/PITFALLS.md` — Pitfall #2: mu_prior mismatch details and resolution strategies
- `.planning/research/SUMMARY.md` — §Critical Pitfalls and §Phase 1 rationale

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/batch.py` `EXPLORE_FIXED_PARAMS` dict — already the canonical source for fixed params, just needs to be imported by simulation scripts
- `model/__init__.py` — re-exports all symbols; simulation scripts can import from `model` package
- `.gitignore` — already has Python-standard patterns; needs additions for research project artifacts

### Established Patterns
- **Procedural style**: All code is pure functions, no OOP. Changes must maintain this.
- **Validation philosophy**: "Fail early, fail loudly" — explicit shape/value checks on function entry. mu_prior fix should include a consistency check.
- **Parameter handling**: Model spec dict (`update_mode`, `normalization`, `enabled_biases`) + fitted params dict with string keys. Fixed params go in `EXPLORE_FIXED_PARAMS`.
- **Script naming**: Scripts use `{stage}.{sub}` pattern (stage 1=preprocess, 2=fit, 3=plot).

### Integration Points
- `model/batch.py` — Where EXPLORE_FIXED_MU_PRIOR is defined and used in numba kernels (2 locations)
- `model/forward.py` — Where `init_belief()` reads `mu_prior` from the params dict (already flexible, no change needed)
- `scripts/1.simulate_model_grid.py` — Where mu_prior is hardcoded to 0.0 (the bug location, line 60)

</code_context>

<specifics>
## Specific Ideas

- The mu_prior value 3.5 is close to the average node reward across all 14 nodes. This makes physical sense as a prior: before exploring, the agent believes each node is worth about 3.5. The simulation's current value of 0.0 represents a "zero-knowledge" prior that is inconsistent with the fitting assumption.

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 1-critical-fixes*
*Context gathered: 2026-04-26*