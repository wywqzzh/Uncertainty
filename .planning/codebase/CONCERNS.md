# Concerns

**Analyzed:** 2026-04-25

## Technical Debt

| Issue | Severity | Location | Notes |
|-------|----------|----------|-------|
| No dependency version pins | Medium | `environment.yaml` | Reproducibility depends on conda env snapshot; no lock file |
| Three fit script variants | Medium | `scripts/2.0`, `2.1`, `2.2` | Unclear which is canonical; likely divergent |
| Reference module duplication | Low | `reference/` | Older copy of `model/` and `scripts/`; risk of confusion |
| Windows-only conda env | Low | `environment.yaml` | Paths and mirror URLs are Windows-specific |
| Stale figure backups | Low | `scripts/figs_bak/` | Accumulated PNG files not regenerated |
| Parallel jobs default to 1 | Low | `scripts/2.0fit_subject_stages.py:53` | `_default_parallel_jobs()` always returns 1 regardless of CPU count |
| `Parallel` backend locked to `"loky"` | Low | `model/batch.py:33` | Cannot use threading backend even if beneficial |

## Fragile Areas

1. **Fixed-shape assumptions** — The codebase hardcodes shapes `(14,)`, `(8,)`, `(15, 15)` throughout. Changes to task geometry require coordinated updates across `geometry.py`, `core.py`, `batch.py`, `forward.py`, and all tests.

2. **Node indexing dual convention** — Task nodes are 1-based externally (`fixation_seq`, `chosen_path`) but 0-based internally (array indexing). `validate_fixation_node()` enforces `[0, 14]` while `as_fixation_list()` enforces `[1, 14]`. Mixing these is a latent bug source.

3. **Model spec propagation** — The `model_spec` dict flows through many function calls. Missing a pass-through anywhere causes silent fallback to `DEFAULT_MODEL_SPEC` via `normalize_model_spec(None)`.

4. **Global scaling coupling** — When `normalization="global_scaling"`, the scaler must be computed from all trials first, then passed to per-trial functions. Forgetting to pass the scaler raises `ValueError`, but only at runtime.

5. **CMA-ES optional dependency** — `import cma` is deferred to function call time. If a user selects `optimizer="cmaes"` without installing `cma`, the error only surfaces after exploration fitting completes.

## Security

Minimal concerns — this is a research codebase with no network services:
- No credentials, API keys, or secrets in the codebase
- `.gitignore` covers `.env`, data files (`.mat`, `.csv`, `.joblib`), and images
- Data files contain animal subject data — not human PII, but should remain private

## Performance

| Area | Current State | Risk |
|------|--------------|------|
| Numba kernels | `@njit(cache=True)` — fast path | Numba compilation overhead on first call |
| Numpy fallback | Slower but correct | Acceptable for small datasets |
| Multi-core | `n_jobs` parameter exists but defaults to 1 | Underutilized on multi-core machines |
| Grid search (`2.3`) | Fits many model variants × subjects | Potentially very long runtime |

## Missing/Incomplete

- No CI/CD pipeline configuration
- No code coverage measurement setup
- No formal release or versioning scheme
- No `setup.py` / `pyproject.toml` — not installable as a package
- 3 new scripts (`2.4`, `2.5`, `3.6`) and their tests are untracked/not yet committed
- `fit.py` has a pending modification (per git status) — not yet committed

## Git Status (2026-04-25)

Modified files not yet committed:
- `docs/prompt.md` — staged
- `model/fit.py` — unstaged
- `model/__pycache__/fit.cpython-310.pyc` — unstaged (should be gitignored)
- `scripts/2.0fit_subject_stages.py` — renamed from `scripts/2.fit_subject_stages.py` per git history

New untracked files:
- `scripts/2.4simulate_model_grid.py`
- `scripts/2.5fit_simulation_grid.py`
- `scripts/3.6plot_simulation_combined_diagnostics.py`
- `tests/test_fit_simulation_grid.py`
- `tests/test_plot_simulation_combined_diagnostics.py`
- `tests/test_simulate_model_grid.py`
