# Phase 2: validation-hardening - Context

**Gathered:** 2026-04-26
**Status:** Ready for planning

<domain>
## Phase Boundary

Holistic architecture refactoring of the `model/` directory. The goal is high cohesion and low coupling — fundamentally restructure module boundaries by first-principles analysis, not incremental patches. Keep what is well-designed (geometry.py, core.py math), fix what is coupled (batch.py god module, fit.py circular imports), remove what is redundant (loss.py per-trial loops, batch.py numpy fallback).

Must preserve: all existing functionality, all public API surface through `model/__init__.py`, all passing tests. Follow the AGENTS.md core philosophy: KISS, deep analysis, fact-based, disciplined collaboration.

</domain>

<decisions>
## Implementation Decisions

### Target Architecture (First-Principles Analysis)
- **D-01:** New `constants.py` module — single source of truth for all global constants: `_NODE_COUNT=14`, `_PATH_COUNT=8`, `EXPLORE_FIXED_MU_PRIOR=3.5`, `EXPLORE_FIXED_PARAMS`, `DEFAULT_MODEL_SPEC`, `ZSCORE_EPS`, all parameter bounds (`EXPLORE_BOUNDS_BASE`, `STOP_BOUNDS`, `CHOICE_BOUNDS`). Zero dependencies.
- **D-02:** `loss.py` — REMOVED entirely. Its 6 per-trial loop functions (`negll_exploration_trial`, `negll_exploration`, `negll_stopping_trial`, `negll_stopping`, `negll_choice_trial`, `negll_choice`) are only imported by `model/__init__.py`. The batch numba versions in `batch.py` are the actual NLL path used by `fit.py`. Re-route `__init__.py` exports to batch equivalents or deprecate them.
- **D-03:** `batch.py` — streamlined to be the ONLY NLL computation module. Remove the numpy fallback path (keep only numba). Remove per-trial loop variants. Absorb any unique logic from `loss.py` if needed (but verify batch already covers it). Keep: numba kernels, data preparation functions, parallel chunk execution, NLL entry points.
- **D-04:** `fit.py` — fix the circular import: `fit.py` imports from `model.__init__` (which imports everything), and `__init__` imports from `fit`. Solution: `fit.py` should import only from specific modules (`batch`, `forward`, `constants`, `utils`), never from `__init__`.
- **D-05:** `forward.py` — remove non-batch multi-loop paths. Keep only functions needed by the batch pipeline: `init_belief`, `compute_belief_trajectories`, trial replay. Remove any Python-loop-based per-trial forward paths.
- **D-06:** `core.py`, `geometry.py`, `simulate.py` — mostly well-scoped. Update imports to use new `constants.py` source. Remove any hardcoded constants.
- **D-07:** `utils.py` — keep pure math utilities (softmax, sigmoid, safe_log, zscore), validation functions, and model_spec configuration. Move constants out. Move non-utility functions to where they belong.
- **D-08:** `model/__init__.py` — update all re-exports to match new module layout. Keep ALL public API symbols identical or provide clear deprecation path.

### Execution Order
- **D-09:** Modules must be refactored in dependency order: `constants.py` (zero deps) → `geometry.py` → `utils.py` → `core.py` → `forward.py` → `batch.py` → `simulate.py` → `fit.py` → `__init__.py`.
- **D-10:** After each module refactor, run `python -m pytest tests/ -x -q` to confirm no regressions. Commit atomically per module.

### Removals
- **D-11:** `loss.py` — DELETE. Verify no external scripts import from it (confirmed: only `__init__.py` references it).
- **D-12:** `batch.py` numpy fallback — REMOVE `negll_exploration_batch_numpy`, `negll_stopping_batch_numpy`, `negll_choice_batch_numpy` and related numpy-only helpers. Keep only numba path.
- **D-13:** `forward.py` non-batch paths — REMOVE any Python-loop-based forward functions not used by batch pipeline.

### Guarantees
- **D-14:** All `model/__init__.py` public symbols preserved or explicitly deprecated with equivalent available.
- **D-15:** All existing tests pass after each commit. No behavioral changes to model computation.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Architecture and Dependencies
- `.planning/codebase/ARCHITECTURE.md` — Current module boundaries, data flow, build order
- `.planning/codebase/STRUCTURE.md` — Directory layout, key file purposes
- `.planning/codebase/CONCERNS.md` — Known technical debt (redundant fit scripts fixed in P1, parallel defaults, stale backups)
- `.planning/codebase/CONVENTIONS.md` — Coding standards, import patterns, validation philosophy

### Current Module Source
- `model/__init__.py` — Public API surface, re-exports all symbols
- `model/geometry.py` — Task structure (96 lines, zero dep on other model/ modules)
- `model/core.py` — Bayesian update, probability (399 lines)
- `model/forward.py` — Trial replay, belief trajectories (355 lines)
- `model/loss.py` — Per-trial NLL loops (149 lines, to be removed)
- `model/batch.py` — Batch NLL, numba kernels, pipeline (1009 lines)
- `model/fit.py` — 3-stage optimization (621 lines)
- `model/simulate.py` — Synthetic generation (175 lines)
- `model/utils.py` — Validation, model_spec, math tools (189 lines)

### Project Context
- `AGENTS.md` — Developer guide, core philosophy (KISS, fact-based, etc.)
- `.planning/PROJECT.md` — Project vision and constraints
- `.planning/REQUIREMENTS.md` — Phase 2 requirements (STRUCT-04, VALID-02~05, TEST-01, CONF-02~03, DOC-03)
- `.planning/phases/01-critical-fixes/01-CONTEXT.md` — Phase 1 decisions carried forward

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `model/batch.py` numba kernels — well-optimized, correct. Keep as-is, only relocate constants.
- `model/core.py` Bayesian math — well-scoped, well-tested. Minimal changes.
- `model/geometry.py` — exemplary module design: single responsibility, zero intra-model deps.
- `model/utils.py` pure math functions — well-tested numerical stability patterns.

### Established Patterns
- **Procedural/functional only** — no OOP. All changes must maintain this.
- **Validation philosophy**: "Fail early, fail loudly" — explicit checks on entry.
- **Model spec dict** — central configuration pattern. After refactoring, `normalize_model_spec()` lives in `utils.py`, defaults in `constants.py`.
- **Two-backend pattern** — currently numba + numpy. After refactoring: only numba. Decision: the numpy fallback was for environments without numba. Removal is acceptable since numba is already a core dependency (numba kernels are the default path).

### Integration Points
- `model/__init__.py` — THE public API contract. Any import changes here affect external scripts and tests.
- `scripts/*.py` — CLI scripts import from `model` package. API must remain stable.
- `tests/*.py` — Tests import from `model` package. Must still pass.

### Known Risks
- `fit.py` → `__init__` → `fit.py` circular import. Breaking this may reveal implicit assumptions about module loading order.
- `batch.py` numpy fallback: some tests may explicitly test both backends. Check `test_batch.py`.
- `loss.py` removal: 6 functions. Confirm no external code depends on them beyond `__init__.py`.

</code_context>

<specifics>
## Specific Ideas

- **Module dependency order is non-negotiable**: The refactoring MUST proceed bottom-up (constants → geometry → utils → core → forward → batch → simulate → fit → __init__). Any other order risks breaking imports mid-refactoring.
- **One commit per module**: Each module refactor is an atomic commit with test verification. This enables `git bisect` and rollback.
- **loss.py removal is the highest-impact change**: The 6 per-trial loop functions have no test coverage outside the batch numba path. Verifying no behavioral change is straightforward — tests already pass on the batch path.
- **numpy fallback removal scope**: If `test_batch.py` tests the numpy path explicitly, those specific tests can be removed (the numba path provides equivalent coverage).

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 2-validation-hardening*
*Context gathered: 2026-04-26*