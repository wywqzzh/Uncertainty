# Roadmap: Uncertainty

## Overview

Clean up and harden an existing 3-stage cognitive model codebase (exploration → stopping → choice). Phase 1 eliminates critical inconsistencies (mu_prior mismatch, redundant scripts, stale code) and commits untracked work. Phase 2 hardens the model internals — shape assumptions, node indexing, model_spec propagation, parallel configuration. Phase 3 locks in correctness with comprehensive tests and documents the public API.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work

- [x] **Phase 1: critical-fixes** - Eliminate showstopper bugs, remove redundancy, commit untracked files
- [x] **Phase 2: validation-hardening** - Harden model internals, configuration, and API contracts
- [ ] **Phase 3: tests-and-docs** - Comprehensive test coverage, dependency pinning, public API documentation

## Phase Details

### Phase 1: critical-fixes
**Goal**: Critical inconsistencies are resolved and the codebase is clean — no redundant clones, no mu_prior mismatch, no untracked files
**Depends on**: Nothing (first phase)
**Requirements**: STRUCT-01, STRUCT-02, STRUCT-03, STRUCT-05, VALID-01, CONF-04, CONF-05
**Success Criteria** (what must be TRUE):
  1. Running fitting on any subject produces identical results regardless of which fit script is invoked — only one canonical version exists
  2. `reference/` directory no longer exists in the repo and all imports resolve to `model/`
  3. All scripts in `scripts/` follow the same argparse pattern and respond to `python scripts/X.py --help`
  4. `mu_prior` has a single explicit value used consistently in both simulation and fitting code (no silent 0.0-vs-3.5 divergence)
  5. All new scripts (2.4, 2.5, 3.6) and their tests are tracked in git, and `.gitignore` covers `__pycache__/` and `figs_bak/`
**Plans**: 3 plans

Plans:
- [ ] 01-01-PLAN.md — Fix mu_prior mismatch: change simulation default from 0.0 to 3.5, export EXPLORE_FIXED_MU_PRIOR from model package
- [ ] 01-02-PLAN.md — Archive reference/ directory to ~/archives/uncertainty_ref/, update .gitignore with figs_bak/ and simulation_figs/ patterns
- [ ] 01-03-PLAN.md — Rename 3.6plot_simulation_combined_diagnostics.py to add dot separator, update test reference, verify canonical fit script

### Phase 2: validation-hardening
**Goal**: Model internals are robust, correctly parameterized, and safely configurable — no silent fallbacks or hardcoded assumptions
**Depends on**: Phase 1
**Requirements**: STRUCT-04, VALID-02, VALID-03, VALID-04, VALID-05, TEST-01, CONF-02, CONF-03, DOC-03
**Success Criteria** (what must be TRUE):
  1. All hardcoded shape literals (`(14,)`, `(8,)`, `(15,15)`) are replaced with constants derived from the geometry module
  2. Node indexing is unambiguous — boundary conversion functions exist, and no code path mixes 1-based external and 0-based internal indices in the same call
  3. `model_spec` is propagated explicitly through all call chains; no function silently falls back to `DEFAULT_MODEL_SPEC` without the caller's knowledge
  4. `normalization="global_scaling"` raises a clear error at fit time if `scaler` is missing rather than failing deep in computation
  5. Parallel backend and job count are configurable via `model_spec` or CLI flags instead of being hardcoded
**Plans**: 4 plans

Plans:
- [ ] 02-01-PLAN.md — Create constants.py as single source of truth, refactor geometry.py and utils.py (VALID-02, VALID-03)
- [ ] 02-02-PLAN.md — Replace hardcoded shapes in core.py, streamline forward.py, delete loss.py, add batch wrappers (VALID-02, VALID-04)
- [ ] 02-03-PLAN.md — Remove numpy fallback from batch.py, configurable parallel backend/n_jobs, scaler validation (CONF-02, CONF-03, VALID-05)
- [ ] 02-04-PLAN.md — Finalize __init__.py public API, document model_spec, verify all tests (STRUCT-04, TEST-01, DOC-03)

### Phase 3: tests-and-docs
**Goal**: Core model logic is well-tested and the public API is fully documented — the codebase is ready to build validation on top
**Depends on**: Phase 2
**Requirements**: TEST-02, TEST-03, TEST-04, TEST-05, CONF-01, DOC-01, DOC-02
**Success Criteria** (what must be TRUE):
  1. Running `python -m pytest tests/` passes all tests including new boundary, forward, indexing, and model_spec propagation tests
  2. Every public function in `model/core.py` has docstrings with parameter descriptions and return type annotations
  3. Parameter bound constants (`EXPLORE_BOUNDS_BASE` etc.) have inline comments explaining meaning, units, and reasonable ranges
  4. Dependencies are pinned in a requirements file; the conda environment is reproducible from a single command
**Plans**: TBD

Plans:
- [ ] 03-01: Add boundary and forward tests for fit.py and forward.py
- [ ] 03-02: Add node indexing integration tests and model_spec propagation end-to-end tests
- [ ] 03-03: Pin dependencies, document public API, and annotate parameter bounds

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. critical-fixes | 3/3 | Complete | 2026-04-26 |
| 2. validation-hardening | 4/4 | Complete | 2026-04-26 |
| 3. tests-and-docs | 0/3 | Not started | - |