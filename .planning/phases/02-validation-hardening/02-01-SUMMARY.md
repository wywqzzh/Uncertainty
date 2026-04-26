---
phase: 02-validation-hardening
plan: "01"
subsystem: model
type: execute
tags: [refactoring, constants, geometry, utils, validation]
requires: []
provides:
  - model/constants.py
affects:
  - model/geometry.py
  - model/utils.py
tech-stack:
  added: []
  patterns:
    - "Single source of truth: constants.py is zero-dep, all other modules import from it"
    - "Module-level validation: len(LEGAL_PATHS)==PATH_COUNT checked at import time"
    - "Runtime validation: node_coords.shape and dist_matrix.shape verified in build_geometry()"
    - "Node indexing boundary functions: node_to_internal/external with ValueError on out-of-range"
key-files:
  created:
    - "model/constants.py"
  modified:
    - "model/geometry.py"
    - "model/utils.py"
key-decisions:
  - "D-01: constants.py as single source of truth with zero internal model dependencies"
  - "D-06: geometry.py uses constants.py for all numeric literals"
  - "D-07: utils.py imports constants from constants.py; node indexing functions added per VALID-03"
metrics:
  plan_start: "2026-04-26T10:09:47Z"
  completed_date: "2026-04-26"
  duration: "8m19s"
  tasks_completed: 3
  total_tasks: 3
---

# Phase 2 Plan 01: Constants Extraction and Geometry/Utils Hardening Summary

**One-liner:** Extracted all module-wide constants into `constants.py` (zero internal deps), refactored `geometry.py` to validate against them with runtime shape checks, and refactored `utils.py` to import from constants plus added explicit node indexing boundary functions.

## Completed Tasks

| Task | Name | Commit | Files |
|------|------|--------|-------|
| 1 | Create model/constants.py with all global constants per D-01 | `b139446` | `model/constants.py` (new) |
| 2 | Update model/geometry.py — export NODE_COUNT, PATH_COUNT, validate against constants.py | `b9309bf` | `model/geometry.py` (modified) |
| 3 | Refactor model/utils.py — move constants out, add node indexing boundary functions | `4b9fb10` | `model/utils.py` (modified) |

## What Was Built

### 1. `model/constants.py` (64 lines, new)
Single source of truth with zero internal `model/` dependencies. Contains:
- **Task geometry:** `NODE_COUNT=14`, `PATH_COUNT=8`, `DIST_MATRIX_DIM=15`
- **Fixed model params:** `EXPLORE_FIXED_MU_PRIOR=3.5`, `EXPLORE_FIXED_PARAMS`
- **Model spec:** `DEFAULT_MODEL_SPEC`, `VALID_UPDATE_MODES`, `VALID_NORMALIZATION_MODES`, `VALID_BIASES`
- **Numerical stability:** `EPS`, `LOG_EPS`, `EXP_CLIP`, `ZSCORE_EPS`
- **Parameter bounds:** `EXPLORE_BOUNDS_BASE` (15 keys), `STOP_BOUNDS` (2 keys), `CHOICE_BOUNDS` (2 keys)
- **Runtime config:** `OPTIMIZER_CHOICES`, `DEFAULT_PARALLEL_BACKEND`, `DEFAULT_N_JOBS`

### 2. `model/geometry.py` (modified)
- Added import: `from .constants import DIST_MATRIX_DIM, NODE_COUNT, PATH_COUNT`
- Module-level validation: `len(LEGAL_PATHS) == PATH_COUNT` checked at import time
- Replaced hardcoded `range(1, 15)` with `range(1, NODE_COUNT + 1)`
- Replaced hardcoded `np.empty(14, ...)` with `np.empty(NODE_COUNT, ...)`
- Added `build_geometry()` runtime validations for `node_coords.shape` and `dist_matrix.shape`
- `NODE_COUNT` and `PATH_COUNT` now accessible as `from model.geometry import NODE_COUNT, PATH_COUNT`

### 3. `model/utils.py` (modified)
- Removed local definitions of `EPS`, `LOG_EPS`, `EXP_CLIP`, `VALID_*`, `DEFAULT_MODEL_SPEC`
- Added import: `from .constants import (...)`
- Replaced `EPS` with `ZSCORE_EPS` in `zscore_vector()`, `zscore_matrix_columns()`, `apply_column_scaler()` for semantic clarity
- Added `node_to_internal(external_node)` — converts 1-based node IDs (1..14) to 0-based indices (0..13) with bounds validation
- Added `node_to_external(internal_index)` — inverse conversion with bounds validation
- Maintains backward-compatible exports (`LOG_EPS`, `EXP_CLIP`, etc. still accessible from utils)

## Verification Results

| Check | Result |
|-------|--------|
| All 84 existing tests pass | ✅ `84 passed, 39 warnings` |
| `from model.geometry import NODE_COUNT, PATH_COUNT` → outputs `14 8` | ✅ |
| `node_to_internal(1) == 0`, `node_to_external(13) == 14` | ✅ |
| `node_to_internal(0)` raises `ValueError` | ✅ |
| `node_to_external(14)` raises `ValueError` | ✅ |
| `EXPLORE_FIXED_MU_PRIOR == 3.5` | ✅ |
| `build_geometry(l=-1.0)` raises `ValueError` | ✅ |
| `normalize_model_spec(None)` returns correct defaults | ✅ |
| `constants.py` has zero internal model deps (`grep 'from \.'` == 0) | ✅ |

## Deviations from Plan

### Auto-fixed Issues

None — plan executed exactly as written. Minor note: The plan's acceptance criteria for Task 1 states `EXPLORE_BOUNDS_BASE` has "exactly 13 key-value pairs," but the actual constant (matching the plan's own template and `fit.py` source) has 15 entries. The 15-key version was implemented to match the authoritative source (`fit.py`).

## Threat Model Compliance

| Threat ID | Disposition | Verification |
|-----------|-------------|--------------|
| T-02-01 (Tampering, constants.py) | accept | Pure constants module — no runtime input, no functions, no IO |
| T-02-02 (Spoofing, node_to_internal/external) | mitigated | Bounds validation on [1,NODE_COUNT] / [0,NODE_COUNT-1] with ValueError |
| T-02-03 (DoS, geometry.py module-level) | mitigated | `len(LEGAL_PATHS) == PATH_COUNT` checked at import — fails fast |

## Known Stubs

None. All constants are fully defined, all functions have complete implementations, no placeholder values flow to any UI or computation path.

## Threat Flags

None. No new network endpoints, auth paths, file access patterns, or schema changes at trust boundaries beyond what the plan's threat model accounts for.

## Self-Check: PASSED

- `model/constants.py` exists ✅
- `model/geometry.py` imports from `.constants` ✅
- `model/utils.py` imports from `.constants` ✅
- Commits `b139446`, `b9309bf`, `4b9fb10` all exist ✅
- All 84 tests pass ✅
