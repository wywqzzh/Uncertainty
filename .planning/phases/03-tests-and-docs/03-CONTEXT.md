# Phase 3: tests-and-docs - Context

**Gathered:** 2026-04-26
**Status:** Ready for planning

<domain>
## Phase Boundary

Test coverage expansion for the refactored model/ codebase plus dependency version pinning. Phase 3 is test-only — documentation tasks (DOC-01, DOC-02) are deferred to a future milestone.

Must preserve: all 84 existing tests passing, the refactored architecture from Phase 2. Add tests for previously untested paths: fit.py core functions, forward.py computation, node indexing boundary functions, model_spec propagation end-to-end.

</domain>

<decisions>
## Implementation Decisions

### Test Scope
- **D-01:** Add boundary condition tests for fit.py core functions (TEST-02): `fit_exploration()`, `fit_stopping()`, `fit_choice()` — test with empty trials, single trial, extreme parameter values.
- **D-02:** Add control tests for forward.py computation (TEST-03): `compute_belief_trajectories()` — given known parameters and trial data, verify output trajectories match expected values.
- **D-03:** Add integration tests for node indexing conversion (TEST-04): `node_to_internal()`, `node_to_external()` — verify round-trip consistency, boundary values, 1-based/0-based alignment.
- **D-04:** Add end-to-end tests for model_spec propagation (TEST-05): verify that changing model_spec parameters (update_mode, normalization, biases) produces different results; verify no silent DEFAULT_MODEL_SPEC fallback.
- **D-05:** Dependency version pinning (CONF-01): Generate environment.yaml with exact versions or requirements.txt from current conda environment.

### Execution Efficiency
- **D-06:** Documentation-only changes (if any) — skip full test suite. Only run tests for test-related commits.
- **D-07:** Test tasks may batch multiple related test additions into one commit, since tests don't affect production code.

### Documentation (Deferred)
- **D-08:** DOC-01 (core.py docstrings) and DOC-02 (parameter bounds annotations) are DEFERRED to a future milestone. Not in Phase 3 scope.

### Scope from Phase 3 Requirements
- **D-09:** TEST-02 → boundary tests for fit.py
- **D-10:** TEST-03 → control tests for forward.py
- **D-11:** TEST-04 → integration tests for node_to_internal/external
- **D-12:** TEST-05 → end-to-end model_spec propagation tests
- **D-13:** CONF-01 → dependency version pinning

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Test Patterns
- `tests/test_model.py` — Unit test patterns, uses `unittest.TestCase`, imports from model package
- `tests/test_batch.py` — Batch computation tests, backend testing patterns (now numba-only)
- `tests/test_fit_script.py` — Script integration test patterns
- `AGENTS.md` — Test conventions: call public functions, no script logic duplication

### Target Modules (post-refactoring)
- `model/fit.py` — `fit_exploration()`, `fit_stopping()`, `fit_choice()` — no direct unit tests exist
- `model/forward.py` — `compute_belief_trajectories()`, `init_belief()` — no direct unit tests exist
- `model/utils.py` — `node_to_internal()`, `node_to_external()` — added in Phase 2, no dedicated tests
- `model/batch.py` — batch NLL wrappers — existing tests in test_batch.py cover batch path

### Configuration
- `environment.yaml` — Current conda environment definition (may need version pinning)

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `tests/test_model.py` (416 lines) — established test class structure, imports model package functions
- `tests/test_batch.py` (234 lines) — numba backend testing, prepared data construction patterns

### Established Patterns
- **unittest.TestCase** — AGENTS.md says "优先使用标准库 unittest"
- **Test imports**: `from model import ...` — import tested functions directly
- **Data fixtures**: Test data is minimal (1-3 trials) with hand-crafted parameters
- **Assertion style**: `self.assertEqual()`, `self.assertTrue()`, `self.assertAlmostEqual()`

### Test Gaps
- `model/fit.py` — no direct unit tests. Existing tests (`test_fit_script.py`) test script-level integration, not the optimization functions themselves.
- `model/forward.py` — no direct unit tests. Belief trajectory computation is tested indirectly through batch.py tests.
- `node_to_internal/external` — new functions, no tests yet.

</code_context>

<specifics>
## Specific Ideas

- **Test data should be minimal**: 1-3 trials, hand-crafted parameters. Avoid loading real data in unit tests.
- **Boundary tests**: empty trial list, single trial, extreme parameter values (sigma_prior → 0, very large beta_v)
- **Control tests**: compute belief trajectories with known parameters, verify mu/sigma arrays match hand-computed expected values
- **Dependency pinning**: prefer `python -m pip freeze > requirements.txt` or equivalent for conda `environment.yaml`

</specifics>

<deferred>
## Deferred Ideas

- DOC-01 (core.py docstrings) — deferred to future milestone
- DOC-02 (parameter bounds annotations) — deferred to future milestone

</deferred>

---

*Phase: 3-tests-and-docs*
*Context gathered: 2026-04-26*