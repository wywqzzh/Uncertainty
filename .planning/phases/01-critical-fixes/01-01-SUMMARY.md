---
phase: 01-critical-fixes
plan: 01
subsystem: model-consistency
tags: [bugfix, simulation, exploration, mu_prior]
dependency_graph:
  requires: []
  provides: [mu_prior-consistency]
  affects: [simulation-pipeline, parameter-recovery]
tech-stack:
  added: []
  patterns: [single-source-of-truth, EXPLORE_FIXED_MU_PRIOR-export]
key-files:
  created: []
  modified:
    - scripts/1.simulate_model_grid.py
    - model/__init__.py
    - tests/test_simulate_model_grid.py
decisions:
  - "D-01: Mu_prior fixed to 3.5 in simulation, matching EXPLORE_FIXED_MU_PRIOR (model/batch.py:37)"
  - "D-03: Updated simulation script, model exports, and test assertions to use single source of truth"
metrics:
  duration: ~5 minutes
  completed_date: 2026-04-26T08:40:38Z
---

# Phase 1 Plan 1: Fix mu_prior Mismatch Summary

Fix the mu_prior inconsistency between simulation and fitting by aligning the simulation default from 0.0 to 3.5 and making `EXPLORE_FIXED_MU_PRIOR` importable from the model package.

## Deviations from Plan

None — plan executed exactly as written.

## TDD Gate Compliance

| Gate | Commit | Status |
|------|--------|--------|
| RED (Task 1) | — | Verified via inline check: `EXPLORE_FIXED_MU_PRIOR` not importable, simulation had `mu_prior: 0.0` |
| GREEN (Task 1) | `e7150f0` | feat(01-critical-fixes-01): fix mu_prior default to 3.5, export EXPLORE_FIXED_MU_PRIOR |
| RED (Task 2) | — | Verified: existing test failed with `AssertionError: 3.5 != 0.0` after Task 1 fix |
| GREEN (Task 2) | `5b0522d` | test(01-critical-fixes-01): update mu_prior test assertion from 0.0 to 3.5 |

## Known Stubs

None.

## Threat Flags

None — changes only modify a hardcoded numeric constant and add a public symbol export; both covered by plan's threat model (T-01-01 accept, T-01-02 accept).

## Self-Check

- `scripts/1.simulate_model_grid.py` exists and contains `"mu_prior": 3.5` at line 60
- `model/__init__.py` exists and exports `EXPLORE_FIXED_MU_PRIOR` at lines 2 and 82
- `tests/test_simulate_model_grid.py` exists and contains `params["mu_prior"], 3.5` at line 50
- All 5 tests pass with exit code 0
- Commits `e7150f0` and `5b0522d` exist in git log
- No file deletions in commits
- No untracked files requiring attention

## Self-Check: PASSED
