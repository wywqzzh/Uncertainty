# Technology Stack

**Analyzed:** 2026-04-25

## Language & Runtime

| Layer | Choice | Notes |
|-------|--------|-------|
| Language | Python 3.10 | Pinned in `environment.yaml` via conda |
| Package manager | conda (environment.yaml) + pip | No lock file; dependencies listed in AGENTS.md |
| Primary environment | `conda activate uncertainty` | Windows prefix in `.yaml` (`C:\Users\hua\.conda\envs\uncertainty`) |

## Core Dependencies

| Package | Version | Used For |
|---------|---------|----------|
| `numpy` | unspecified | All array math, float64 numerical kernels |
| `scipy` | unspecified | `scipy.optimize.minimize` (L-BFGS-B), `scipy.optimize.differential_evolution`, `scipy.spatial.distance_matrix` |
| `pandas` | unspecified | CSV data loading/preprocessing in `scripts/1.preprocess_data.py` |
| `numba` | unspecified (optional) | JIT-compiled batch NLL kernels (`njit(cache=True)`) for performance |
| `joblib` | unspecified | Serialization of belief trajectories, fitted params; `Parallel`/`delayed` for multi-core batch objectives |
| `cma` | unspecified (optional) | CMA-ES optimizer (`model/fit.py` — `_run_cmaes`) |

## Build / Test

| Tool | Usage |
|------|-------|
| `unittest` (stdlib) | Primary test runner: `python -m unittest discover -s tests -p "test_*.py"` |
| `pytest` | Optional alternative: `python -m pytest tests` |

## Configuration

- No `pyproject.toml`, `setup.py`, or `setup.cfg` — this is a research codebase, not a package
- `environment.yaml` defines conda environment but is platform-specific (Windows paths, Tsinghua mirrors)
- No version pins in any dependency — reproducibility depends on conda environment snapshot

## Key Technical Decisions

1. **`float64` throughout** — all numerical arrays explicitly use `np.float64` for correctness in log/exp/softmax chains
2. **Numba as default backend** — `negll_*_batch()` defaults to `backend="numba"` with numpy fallback when numba is absent
3. **Multi-start L-BFGS-B with restart jitter** — `_jittered_start()` adds 5%-scale Gaussian noise for each restart
4. **CMA-ES as optional global optimizer** — `model/fit.py` imports `cma` only when `optimizer="cmaes"` is selected
5. **joblib for trajectory persistence** — `save_belief_trajs()` / `load_belief_trajs()` use `joblib.dump(compress=3)`
