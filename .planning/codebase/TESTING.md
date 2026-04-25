# Testing

**Analyzed:** 2026-04-25

## Framework

- **Primary:** `unittest` (stdlib) — `python -m unittest discover -s tests -p "test_*.py"`
- **Optional:** `pytest` — `python -m pytest tests`

## Test Structure

```
tests/
├── test_model.py                              # Core model unit tests
├── test_batch.py                              # Batch NLL computation tests
├── test_fit_script.py                         # Script-level integration tests
├── test_fit_model_grid.py                     # Grid search tests
├── test_fit_optimizer.py                      # Optimizer behavior tests
├── test_preprocess_data.py                    # Data preprocessing tests
├── test_plot_model_summary.py                 # Plot script tests
├── test_plot_obs_sigma.py                     # Obs noise plot tests
├── test_plot_combined_diagnostics.py          # Combined diagnostics tests
├── test_plot_t0_belief_quality.py             # T0 belief quality tests
├── test_plot_uncertainty_over_time.py         # Uncertainty time series tests
├── test_analyze_exploration_left_right_ratio.py # Left/right ratio tests
├── test_fit_simulation_grid.py                # Simulation fit tests (NEW)
├── test_simulate_model_grid.py                # Grid simulation tests (NEW)
└── test_plot_simulation_combined_diagnostics.py # Sim diagnostics tests (NEW)
```

## Testing Patterns

### Unit Tests (`test_model.py`)
- Uses `unittest.TestCase` with `setUp()` creating shared `geom` and trial fixtures
- Tests shape correctness (e.g., `dist_matrix.shape == (15, 15)`)
- Tests numerical invariants (e.g., symmetry of distance matrix, specific distances)
- Tests multiple model specs (update_mode variations, normalization variations, bias combos)
- Tests probability sum-to-one invariants for softmax outputs
- Tests belief update properties (uncertainty always decreases)

### Script Tests
- Tests for each numbered script verify CLI argument handling and output structure
- Pattern: test that scripts run end-to-end with sample data, check output files exist

### Fixture Pattern
```python
def setUp(self) -> None:
    self.geom = build_geometry(l=1.0)
    self.node_rewards = np.array([3, 1, 5, 2, 6, 4, 1, 3, 2, 5, 4, 1, 6, 2], dtype=np.float64)
    self.trial = {"trial_id": 1, "node_rewards": self.node_rewards, "fixation_seq": [1, 3, 8], "chosen_path": (1, 3, 8)}
```

## Coverage Characteristics

- **Well-tested:** geometry construction, model spec normalization, Bayesian update, belief trajectories, fixation probability computation
- **Moderately tested:** loss functions, fit pipeline stages, optimizer selection
- **Lightly tested:** plot scripts, simulation, grid search
- **Not tested:** MATLAB export script, LaTeX slides

## Test Quality Notes

- Tests use hardcoded expected values (not golden files), which is appropriate for mathematical invariants
- No mocking — tests call real functions with synthetic data
- No performance/benchmark tests
- No CI configuration present in the repository
- 3 test files are untracked (new): `test_fit_simulation_grid.py`, `test_simulate_model_grid.py`, `test_plot_simulation_combined_diagnostics.py`
