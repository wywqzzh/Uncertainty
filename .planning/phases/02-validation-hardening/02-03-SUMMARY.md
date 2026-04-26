---
phase: 02-validation-hardening
plan: 03
subsystem: model
tags: [refactor, batch-nll, numba-only, parallel-config, scaler-validation, constants]
depends_on: [02-01, 02-02]
requires:
  - model/constants.py
  - model/batch.py (numba kernels)
provides:
  - model/batch.py (numba-only, configurable parallel)
  - model/fit.py (CPU-aware n_jobs, parallel_backend, scaler guard)
  - model/simulate.py (constants.py integration)
  - tests/test_batch.py (numba-only tests)
affects:
  - scripts/2.fit_subject_stages.py (--backend choices)
  - scripts/2.fit_simulation_grid.py (--backend choices)
  - scripts/2.fit_model_grid.py (--backend choices)
  - model/__init__.py (exports)
tech-stack:
  added: []
  patterns: [constants-centralization, fail-early-validation, cpu-aware-defaults]
key-files:
  created: []
  modified:
    - model/batch.py
    - model/fit.py
    - model/simulate.py
    - model/constants.py
    - model/__init__.py
    - tests/test_batch.py
    - tests/test_fit_script.py
    - scripts/2.fit_subject_stages.py
    - scripts/2.fit_simulation_grid.py
    - scripts/2.fit_model_grid.py
decisions:
  - "D-03, D-12: numpy backend fully removed from batch.py; numba is the sole NLL path"
  - "CONF-02: parallel_backend configurable via DEFAULT_PARALLEL_BACKEND constant"
  - "CONF-03: n_jobs defaults to os.cpu_count() via _default_parallel_jobs()"
  - "VALID-05: global_scaling scaler validated at fit_exploration() entry (empty trials guard)"
  - "D-06: simulate.py uses NODE_COUNT/PATH_COUNT from constants.py"
  - "D-04: fit.py bounds and optimizer choices centralized to constants.py"
metrics:
  duration: "14m12s"
  completed-date: "2026-04-26T10:57:42Z"
---

# Phase 2 Plan 3: Remove numpy fallback, configurable parallel, scaler validation

Streamlines batch.py to numba-only path, makes parallel execution configurable (CONF-02, CONF-03), validates `global_scaling` scaler at fit-time entry (VALID-05), and updates remaining modules to use constants.py (D-03, D-04, D-06, D-12).

## Tasks Completed

| # | Task | Type | Commit | Files |
|---|------|------|--------|-------|
| 1 | Remove numpy fallback from batch.py, make parallel configurable | auto | `e462694` | `model/batch.py`, `model/__init__.py` |
| 2 | Update simulate.py and fit.py — constants, scaler validation, n_jobs | auto | `736ba28` | `model/simulate.py`, `model/fit.py` |
| 3 | Update test_batch.py — remove numpy tests, remove DEFAULT_N_JOBS | auto | `5992f85` | `tests/test_batch.py`, `tests/test_fit_script.py`, `model/constants.py`, `scripts/2.fit_subject_stages.py`, `scripts/2.fit_simulation_grid.py`, `scripts/2.fit_model_grid.py` |

## Verification Results

| # | Check | Result |
|---|-------|--------|
| 1 | `pytest tests/test_batch.py -x -q` | ✅ 3 passed |
| 2 | `from model.batch import negll_exploration_batch_numpy` → ImportError | ✅ |
| 3 | `_default_parallel_jobs() == os.cpu_count()` | ✅ 256 cores |
| 4 | `from model.simulate import simulate_trial, simulate_batch` | ✅ |
| 5 | `grep -rn 'batch_numpy' model/batch.py` → no matches | ✅ |
| 6 | `grep -rn 'from model.loss' tests/` → no matches | ✅ |
| 7 | `pytest tests/ -x -q` (full suite) | ✅ 84 passed |

## What Changed

### model/batch.py (e462694)
- **Removed:** `negll_exploration_batch_numpy()` (145 lines), `negll_stopping_batch_numpy()` (20 lines), `negll_choice_batch_numpy()` (33 lines), `_rowwise_zscore_numpy()` (8 lines) — 206 lines deleted
- **Removed:** Module-level constants `PARALLEL_BACKEND`, `_NODE_COUNT`, `_PATH_COUNT`, `_ZSCORE_EPS`, `EXPLORE_FIXED_MU_PRIOR` — replaced by imports from `constants.py`
- **Added:** `from .constants import DEFAULT_PARALLEL_BACKEND, EXPLORE_FIXED_MU_PRIOR, NODE_COUNT, PATH_COUNT, ZSCORE_EPS`
- **Changed:** All internal `_NODE_COUNT` → `NODE_COUNT` (~40 occurrences), `_PATH_COUNT` → `PATH_COUNT` (~12), `_ZSCORE_EPS` → `ZSCORE_EPS` (~15)
- **Changed:** `_validate_backend()` only accepts `"numba"` (was `{"numpy", "numba"}`)
- **Changed:** Chunk dispatch functions simplified — no backend branching, direct numba call
- **Added:** `parallel_backend` parameter to `negll_exploration_batch()`, `negll_stopping_batch()`, `negll_choice_batch()` with default `DEFAULT_PARALLEL_BACKEND` (`"loky"`)

### model/fit.py (736ba28)
- **Removed:** 30+ lines of locally-defined `EXPLORE_BOUNDS_BASE`, `STOP_BOUNDS`, `CHOICE_BOUNDS`, `OPTIMIZER_CHOICES` — now imported from `constants.py`
- **Added:** `_default_parallel_jobs()` returning `max(1, os.cpu_count() or 1)` (CONF-03)
- **Changed:** All fitting functions (`fit_exploration`, `fit_stopping`, `fit_choice`, `fit_subject`, `fit_subject_from_saved`) accept:
  - `n_jobs: int | None = None` — resolves to `_default_parallel_jobs()` (CONF-03)
  - `parallel_backend: str = DEFAULT_PARALLEL_BACKEND` — passed through to batch calls (CONF-02)
- **Added:** Early validation at `fit_exploration()` entry: `normalization='global_scaling'` with empty trials raises `ValueError` (VALID-05)

### model/simulate.py (736ba28)
- **Added:** `from .constants import NODE_COUNT, PATH_COUNT`
- **Changed:** Hardcoded `14` → `NODE_COUNT` (line 92), `8` → `PATH_COUNT` (line 132)

### model/constants.py (5992f85)
- **Removed:** `DEFAULT_N_JOBS = 1` — now a runtime function `_default_parallel_jobs()` in `fit.py`

### model/__init__.py (e462694)
- **Removed:** Exports for `negll_exploration_batch_numpy`, `negll_stopping_batch_numpy`, `negll_choice_batch_numpy` from imports and `__all__`

### tests/test_batch.py (5992f85)
- **Removed:** All imports of `*_batch_numpy` functions
- **Removed:** `*_batch_numba` direct imports (now via entry-point functions)
- **Changed:** Comparison tests use `negll_*_batch(..., backend="numba")` instead of numpy functions
- **Changed:** Backend loop from `("numpy", "numba")` to `("numba",)`

### tests/test_fit_script.py (5992f85)
- **Changed:** All 4 `backend="numpy"` → `backend="numba"` (blocked by backend validation change)

### scripts/ (5992f85)
- **Changed:** `2.fit_subject_stages.py`, `2.fit_simulation_grid.py`, `2.fit_model_grid.py` — `--backend` choices updated from `("numba", "numpy")` to `("numba",)`

## Threats Mitigated

| Threat ID | Category | Status | How |
|-----------|----------|--------|-----|
| T-02-07 | Tampering | ✅ Mitigated | `fit_exploration()` raises `ValueError` early for `global_scaling` with empty trials |
| T-02-08 | Elevation of Privilege | ✅ Accepted | Backend validated in `_validate_backend()` — only `"numba"` accepted |
| T-02-09 | Denial of Service | ✅ Accepted | `_default_parallel_jobs()` returns bounded value (≥1, `os.cpu_count()`) |

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] `backend="numpy"` breaks tests after numpy backend removal**
- **Found during:** Task 3 — full test suite run
- **Issue:** `tests/test_fit_script.py` had 4 occurrences of `backend="numpy"` that passed to `fit_exploration()` / `fit_exploration_stage()` which now raises `ValueError` since `_validate_backend` only accepts `"numba"`
- **Fix:** Changed all 4 occurrences to `backend="numba"`. Also updated `--backend` argparse choices in 3 scripts to remove `"numpy"`.
- **Files modified:** `tests/test_fit_script.py`, `scripts/2.fit_subject_stages.py`, `scripts/2.fit_simulation_grid.py`, `scripts/2.fit_model_grid.py`
- **Commit:** `5992f85`

## Decisions Made

- **D-03, D-12 confirmed:** Numba is the sole NLL backend. No numpy fallback exists in batch.py.
- **CONF-02 implemented:** `parallel_backend` defaults to `"loky"` (from `DEFAULT_PARALLEL_BACKEND`), configurable per function call.
- **CONF-03 implemented:** `n_jobs` defaults to `None` (auto-detect CPU count), overridable by callers.
- **VALID-05 implemented:** `global_scaling` scaler requirement validated at `fit_exploration()` entry, not deep in the per-trial loop.

## Requirements Satisfied

- **CONF-02:** Parallel backend no longer hardcoded — configurable via `parallel_backend` parameter
- **CONF-03:** `n_jobs` default detects CPU count via `_default_parallel_jobs()`
- **VALID-05:** Scaler validation at fit-time entry for `global_scaling` normalization

## Self-Check

All files exist, all commits verified in git log, all 84 tests pass.
