# Architecture

**Analyzed:** 2026-04-25

## System Pattern

**Procedural / functional decomposition** — no classes, no inheritance, no OOP patterns. All logic lives in pure functions organized by concern across modules.

## Architectural Layers

```
┌──────────────────────────────────────────────┐
│  Scripts (scripts/*.py)                      │  ← CLI entry points, I/O, orchestration
├──────────────────────────────────────────────┤
│  Fitting (model/fit.py)                      │  ← 3-stage optimization pipeline
├──────────────────────────────────────────────┤
│  Batch NLL (model/batch.py)                  │  ← Vectorized loss for optimization
├──────────────────────────────────────────────┤
│  Forward / Loss / Simulate                   │  ← Per-trial computation
│  (model/forward.py, loss.py, simulate.py)    │
├──────────────────────────────────────────────┤
│  Core (model/core.py)                        │  ← Bayesian update, probabilities, scores
├──────────────────────────────────────────────┤
│  Geometry (model/geometry.py)                │  ← Task structure, distances, paths
├──────────────────────────────────────────────┤
│  Utilities (model/utils.py)                  │  ← Validation, normalization, config
└──────────────────────────────────────────────┘
```

## Data Flow (Single Subject Fit)

```
1. Load trials → scripts/2.x
2. Build geometry → model/geometry.py (dist_matrix, path_indices, side masks)
3. Prepare data → model/batch.py (padding + masking arrays for batch NLL)
4. fit_exploration() → model/fit.py
   └─ objective calls negll_exploration_batch() → model/batch.py
      └─ Runs forward pass inline (belief update + fixation probabilities)
5. compute_belief_trajectories() → model/forward.py
   └─ Replays trials with fitted explore params, saves mu/sigma trajectories
6. fit_stopping() → model/fit.py
   └─ Uses D_seq from belief trajectories, fits stopping boundary
7. fit_choice() → model/fit.py
   └─ Uses final belief states, fits choice parameters
```

## Key Abstractions

### Model Spec (`model/utils.py`)
A dict controlling model family variants:
- `update_mode`: `"single"` | `"init_sigma"` | `"separate"` — how many observation-noise parameter sets
- `normalization`: `"raw"` | `"stepwise_zscore"` | `"global_scaling"` — regressor normalization strategy
- `enabled_biases`: subset of `("side", "switch", "class")` — which discrete biases are active

### Three-Stage Model
1. **Exploration** — which node to fixate next (14-way softmax over value, uncertainty, distance, biases)
2. **Stopping** — when to end exploration (sigmoid of decision certainty vs threshold)
3. **Choice** — which path to select (8-way softmax over path value and uncertainty)

### Two Backend Paths (`model/batch.py`)
- **numba** (default): `@njit(cache=True)` compiled kernels, fast but requires numba
- **numpy**: Pure numpy fallback, functionally identical but slower

## Component Boundaries

| Module | Owns | Does NOT own |
|--------|------|--------------|
| `geometry.py` | Node coordinates, distance matrix, path definitions | No belief computation |
| `core.py` | Bayesian update math, probability functions | No trial-level orchestration |
| `forward.py` | Trial replay, belief trajectory generation | No optimization |
| `loss.py` | Per-trial NLL (uses forward.py) | No batch computation |
| `batch.py` | Batch NLL, data preparation for optimization | No optimization logic |
| `fit.py` | Optimizer strategies, multi-start, 3-stage pipeline | No model math |
| `simulate.py` | Synthetic trial generation | No fitting |
| `utils.py` | Validation, normalization, model spec | No domain math |

## Build Order Implications

1. `geometry.py` + `utils.py` — zero dependencies, must exist first
2. `core.py` — depends on `utils.py`
3. `forward.py` — depends on `core.py`, `utils.py`
4. `loss.py` — depends on `forward.py`, `core.py`
5. `simulate.py` — depends on `core.py`, `forward.py`
6. `batch.py` — depends on `core.py`, `forward.py`, `utils.py`
7. `fit.py` — depends on `batch.py`, `forward.py`
8. Scripts — depend on all of the above
