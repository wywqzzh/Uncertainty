# Coding Conventions

**Analyzed:** 2026-04-25

## Style

- **Procedural / functional only** — no classes, no OOP. All logic in pure functions.
- **`from __future__ import annotations`** — used in every module for PEP 604 style unions.
- **Type hints on public functions** — `model/` modules use type annotations extensively (e.g., `-> np.ndarray`, `-> tuple[np.ndarray, np.ndarray]`, `-> dict`).
- **Chinese documentation** — `docs/` files are in Chinese. Code comments and `AGENTS.md` are mixed Chinese/English.

## Data Conventions

- **`np.float64` everywhere** — arrays are explicitly cast via `np.asarray(..., dtype=np.float64)`.
- **Node indexing** — task nodes are 1-based (`1..14`) in data. Center point `O` is index `0` only in geometry internals.
- **Shape validation** — public functions validate input shapes with descriptive error messages:
  ```python
  if dist_array.shape != (15, 15):
      raise ValueError(f"dist_matrix must have shape (15, 15), got {dist_array.shape}.")
  ```
- **Finite checks** — `as_float64_vector()` rejects non-finite (NaN/inf) values.
- **`pathlib.Path`** for all filesystem operations.

## Numerical Stability Patterns

Located primarily in `model/utils.py`:
- `softmax()` — subtract max before exp, clip with `EXP_CLIP=700.0`
- `sigmoid()` — branch on sign to avoid overflow
- `safe_log()` — clip to `LOG_EPS=1e-300` before `np.log`
- `zscore_vector()` — zero-return when `std <= EPS`
- Division guards — denominators clipped to `1e-16` minimum throughout

## Validation Philosophy

"Fail early, fail loudly" — explicit validation on function entry, not silent tolerance:
- `validate_fixation_node()` — ensures node index in `[0, 14]`
- `as_fixation_list()` — ensures all nodes in `[1, 14]`
- `normalize_model_spec()` — validates all config values against allowed sets
- All validators raise `ValueError` with descriptive messages

## Error Handling

- No try/except in core logic — errors propagate upward
- `ValueError` for invalid inputs, `ImportError` for missing optional deps (numba, cma)
- No custom exception hierarchy

## Imports

- Standard library → third-party → local, with `noqa: E402` for delayed imports in scripts
- `model/__init__.py` re-exports everything via explicit `__all__`
- Scripts inject `PROJECT_ROOT` into `sys.path` rather than using relative imports

## Parameter Handling

- **Model spec dict** — central configuration pattern (`update_mode`, `normalization`, `enabled_biases`)
- **Fitted params** — always dicts with string keys, packed to arrays only for optimizer interface
- **Random seeds** — every function involving randomness exposes a `seed` parameter
- **Default parameters** — centralized in `model/fit.py` constants (`EXPLORE_BOUNDS_BASE`, `STOP_BOUNDS`, `CHOICE_BOUNDS`)

## Anti-Patterns (from AGENTS.md)

- No hardcoded local paths in `model/`
- No changing `LEGAL_PATHS` order or node numbering semantics without updating tests
- No copying script logic into tests — tests call public functions
- No overwriting raw data files in `data/`
