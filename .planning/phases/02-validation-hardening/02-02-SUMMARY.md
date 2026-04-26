---
phase: 02-validation-hardening
plan: 02
subsystem: model
tags: [refactoring, constants, numba, batch-pipeline, nll-wrappers]

# Dependency graph
requires:
  - phase: 02-validation-hardening
    plan: 01
    provides: "constants.py, refactored geometry.py, refactored utils.py"
provides:
  - "core.py uses constants.py for all shape checks — zero hardcoded shape literals"
  - "forward.py streamlined — batch pipeline only, run_trial_forward removed"
  - "loss.py deleted — per-trial NLL API preserved via batch.py wrappers"
  - "public API intact — negll_exploration, negll_stopping, negll_choice from model package"
affects: [fit.py integration, test imports]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Constants-derived shape checks: NODE_COUNT, PATH_COUNT, DIST_MATRIX_DIM used in all validation messages"
    - "Wrapper pattern: per-trial NLL convenience functions delegate to batch numba backend"
    - "Dynamic param keys: explore_keys list built from model_spec.update_mode"

key-files:
  created: []
  modified:
    - "model/core.py - constants imports, zero hardcoded shapes"
    - "model/forward.py - constants imports, run_trial_forward deleted"
    - "model/loss.py - DELETED (D-02, D-11)"
    - "model/batch.py - negll_*_trial_wrapper functions added"
    - "model/__init__.py - imports re-routed from .loss to .batch"
    - "tests/test_model.py - updated to use run_trials_forward + model.* imports"
    - "tests/test_batch.py - updated to use model.* imports"

key-decisions:
  - "Dynamic explore_keys based on update_mode (single/init_sigma/separate) — replaces hardcoded list"
  - "run_trial_forward removed from forward.py — tests migrated to run_trials_forward wrapper"
  - "Wrapper functions in batch.py preserve exact API of deleted loss.py functions"

patterns-established:
  - "Per-trial NLL convenience: single-trial callers use trial_wrapper functions that internally call batch numba backend"

requirements-completed:
  - VALID-02
  - VALID-04

# Metrics
duration: 16min
completed: 2026-04-26
---

# Phase 2 Plan 2: Core Refactoring — Constants, Forward Streamlining, Loss Deletion Summary

**Refactored core.py and forward.py to use constants.py, removed run_trial_forward per-trial path, deleted loss.py entirely — re-routing negll_exploration/stopping/choice to batch.py numba wrappers**

## Performance

- **Duration:** 16 min
- **Started:** 2026-04-26T10:21:59Z
- **Completed:** 2026-04-26T10:38:43Z
- **Tasks:** 3
- **Files modified:** 7 (3 model/*.py modified, 1 deleted, 2 tests updated, 1 __init__ updated)

## Accomplishments
- 28 hardcoded shape literals in `core.py` replaced with `NODE_COUNT`/`PATH_COUNT`/`DIST_MATRIX_DIM` from `constants.py`
- `forward.py` streamlined: `run_trial_forward()` deleted (D-05, D-13), all array sizes use constants, batch pipeline preserved
- `loss.py` completely deleted (D-02, D-11) — 149 lines removed
- Per-trial NLL API preserved via `negll_*_trial_wrapper` functions in `batch.py` using numba backend
- Public API intact: `from model import negll_exploration, negll_stopping, negll_choice` works identically
- All 84 tests pass (71s runtime)

## Task Commits

Each task was committed atomically:

1. **Task 1: Replace hardcoded shapes in model/core.py with constants.py imports** - `bab73b2` (refactor)
2. **Task 2: Streamline model/forward.py — remove non-batch paths and update shape checks** - `2a3106e` (refactor)
3. **Task 3: Delete model/loss.py and add per-trial NLL wrappers to batch.py** - `7334e8e` (refactor)

## Files Created/Modified
- `model/core.py` - 28 hardcoded values replaced with constants; `NODE_COUNT`, `PATH_COUNT`, `DIST_MATRIX_DIM` imported
- `model/forward.py` - Constants imported; `run_trial_forward` deleted; array allocations use `NODE_COUNT`/`PATH_COUNT`
- `model/loss.py` - **DELETED** (moved to batch.py wrappers)
- `model/batch.py` - 3 `negll_*_trial_wrapper` functions added + `_prepare_stopping_arrays` helper (104 new lines)
- `model/__init__.py` - Loss import replaced with batch wrapper imports; `run_trial_forward` removed from exports
- `tests/test_model.py` - Updated to use `run_trials_forward` (was `run_trial_forward`); imports from `model` (was `model.loss`)
- `tests/test_batch.py` - Updated imports from `model` (was `model.loss`)

## Decisions Made
- Dynamic explore_keys based on `model_spec.update_mode` — single mode uses `sigma_min`/`alpha_obs`, separate mode uses `sigma_min_init`/`alpha_obs_init`/`sigma_min_explore`/`alpha_obs_explore`
- `run_trial_forward` deletion required test migration to `run_trials_forward` — all 5 call sites updated
- Wrappers use inline `from .constants import STOP_BOUNDS`/`CHOICE_BOUNDS` to avoid polluting batch.py top-level imports

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Wrapper explore_keys hardcoded for "separate" mode**
- **Found during:** Task 3 (test_nondefault_model_spec_matches_reference_losses)
- **Issue:** `negll_exploration_trial_wrapper` had hardcoded keys `["sigma_prior", "sigma_min_init", ...]` — failed when model_spec used `update_mode: "single"` (keys `sigma_min` not `sigma_min_init`)
- **Fix:** Made explore_keys dynamic based on `spec["update_mode"]`: single→`sigma_min`/`alpha_obs`, init_sigma→`sigma_min_init`/`sigma_min_explore`/`alpha_obs`, separate→all four σ/α keys
- **Files modified:** `model/batch.py` (lines 1027-1033)
- **Verification:** Test `test_nondefault_model_spec_matches_reference_losses` now passes
- **Committed in:** `7334e8e` (Task 3 commit)

**2. [Rule 3 - Blocking] run_trial_forward deletion broke test_model.py imports**
- **Found during:** Task 2 verification
- **Issue:** Deleting `run_trial_forward` from `forward.py` caused 5 test methods and `__init__.py` import to fail
- **Fix:** Updated `tests/test_model.py` to use `run_trials_forward` instead; removed `run_trial_forward` from `__init__.py` imports and `__all__`
- **Files modified:** `tests/test_model.py`, `model/__init__.py`
- **Verification:** All 15 test_model.py tests pass after migration
- **Committed in:** `2a3106e` (Task 2 commit)

---

**Total deviations:** 2 auto-fixed (1 bug, 1 blocking)
**Impact on plan:** Both auto-fixes essential for correctness. No scope creep — all changes within plan's stated intent.

## Issues Encountered
- `loss.py` import chain blocked intermediate verification between Task 2 and Task 3 (expected — resolved atomically by Task 3 commit)
- Test infrastructure uses `unittest` (not `pytest`) — adapted verification commands accordingly

## Verification

All success criteria met:

- [x] `model/core.py` has zero hardcoded shape literals — all use NODE_COUNT, PATH_COUNT, DIST_MATRIX_DIM
- [x] `model/forward.py` has zero hardcoded shape literals — all use NODE_COUNT, PATH_COUNT
- [x] `model/loss.py` is deleted from disk and git index
- [x] `model/batch.py` has `negll_exploration_trial_wrapper`, `negll_stopping_trial_wrapper`, `negll_choice_trial_wrapper`
- [x] `model/__init__.py` no longer imports from `.loss`
- [x] `from model import negll_exploration, negll_stopping, negll_choice` works
- [x] All 84 tests pass with `python -m unittest discover -s tests`
- [x] No references to `model.loss` anywhere in codebase

## Threat Flags

None — all threat model mitigations from plan applied:
- T-02-04 (Tampering in as_float64_vector): All constants-derived shape checks preserved ✓
- T-02-05 (DoS in wrappers): Trial count bounded naturally ✓
- T-02-06 (Info Disclosure in loss.py deletion): No secrets in deleted file ✓

## Next Phase Readiness
- All plan dependencies satisfied: `VALID-02` (constants migration), `VALID-04` (public API preservation)
- Ready for plan 02-03 or 02-04 in the validation-hardening phase
- No blockers remaining

---
*Phase: 02-validation-hardening*
*Plan: 02*
*Completed: 2026-04-26*
