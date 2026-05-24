# Technology Stack: Simulation-Based Model Validation

**Project:** Uncertainty -- Computational Model Validation Pipeline
**Researched:** 2026-04-25
**Overall Confidence:** HIGH

## Executive Summary

The model validation pipeline sits on top of an existing Python 3.10 codebase (numpy 2.2.6, scipy 1.15.3, numba 0.65.0, matplotlib 3.10.8, pandas 2.3.3). The validation workflow simulates synthetic data from the 3-stage cognitive model using known ground-truth parameters, fits the model back via the existing L-BFGS-B optimizer, then compares recovered parameters and latent trajectories against ground truth. The stack recommendations below are driven by three constraints: (1) the existing model code in `model/` is the source of truth and must remain unchanged, (2) we are validating a single model variant (not a grid), and (3) output is publication-quality static figures.

**Three additions to the conda environment are recommended: seaborn, corner, and scikit-learn.** Everything else uses what is already installed.

---

## Core Stack (Existing -- Verified Versions)

| Technology | Version | Role | Why |
|------------|---------|------|-----|
| Python | 3.10 | Runtime | Project requirement; seaborn development branch targets 3.10+ as minimum |
| numpy | 2.2.6 | Numerical compute | Foundation for all array operations; trajectory computation |
| scipy | 1.15.3 | Optimization, statistics | L-BFGS-B optimizer (existing); `scipy.stats.pearsonr`, `scipy.stats.spearmanr` for recovery correlation metrics |
| numba | 0.65.0 | JIT compilation | Accelerates batch NLL computation; critical for fitting speed |
| pandas | 2.3.3 | Data wrangling | Loading/storing simulation results as DataFrames; parameter tables |
| matplotlib | 3.10.8 | Core plotting | GridSpec-based multi-panel figures; existing plotting scripts already use it |
| joblib | 1.5.3 | Parallelization | Parallel simulation runs and fitting loops across subjects/datasets |

**Confidence: HIGH** -- All versions verified via `conda run -n uncertainty pip list` on 2026-04-25.

---

## Recommended Additions

### Visualization

| Library | Version | Purpose | Why |
|---------|---------|---------|-----|
| **seaborn** | 0.13.2 | Statistical visualization layer | Clean default styling (`"whitegrid"` theme, `"colorblind"` palette); `sns.regplot()` for trajectory correlation with confidence bands; `sns.kdeplot()` for parameter distribution overlays; `sns.heatmap()` for correlation matrices. Built on matplotlib -- composable with existing GridSpec figures |
| **corner** | 2.2.3 | Parameter recovery corner plots | De facto standard for visualizing multidimensional parameter recovery (JOSS publication: Foreman-Mackey 2016). Shows 1D marginal histograms on diagonal, 2D joint scatter plots off-diagonal, with ground-truth overlay lines. Essential for a "does fitting recover the true parameters?" figure |

**Why not alternatives:**
- **Plotly / Altair / Bokeh**: Interactive web-focused libraries. Produces HTML output, not journal-ready PDF/EPS. Overhead of JavaScript rendering. Not composable with existing matplotlib-based plotting pipeline.
- **pypubfigs**: Released April 2025, too new to trust. Adds a dependency for functionality easily achieved with `plt.rcParams` and seaborn's built-in themes.
- **scorner**: Newer seaborn-based corner plot alternative. Less mature than corner.py, smaller user base, fewer citation precedents in cognitive science.

**Confidence: HIGH** -- seaborn 0.13.2 is the current stable release (PyPI confirms), supports Python 3.10, declared matplotlib dependency `>=3.4, !=3.6.1` (compatible with 3.10.8). corner 2.2.3 released November 2024, requires Python >=3.9.

### Statistical Metrics

| Library | Version | Purpose | Why |
|---------|---------|---------|-----|
| **scikit-learn** | 1.6+ | Standardized metrics | `sklearn.metrics.mean_squared_error`, `r2_score` -- well-tested implementations with consistent API. Avoids ad-hoc numpy one-liners that diverge between scripts |

**Why scikit-learn rather than raw numpy:**
- `mean_squared_error` with `squared=False` gives RMSE directly (readable intent)
- `r2_score` handles edge cases (constant predictions, NaN) that ad-hoc implementations miss
- Standard API makes code self-documenting for peer review

**If adding scikit-learn is blocked** (project constraint: "no new dependencies"), all required metrics are trivially computable from numpy/scipy:
- **RMSE**: `np.sqrt(np.mean((recovered - true)**2))`
- **MAE**: `np.mean(np.abs(recovered - true))`
- **R-squared**: `1 - np.sum((recovered - true)**2) / np.sum((true - np.mean(true))**2)`
- **Bias**: `np.mean(recovered - true)`
- **Pearson r**: `scipy.stats.pearsonr(true, recovered)`
- **Spearman rho**: `scipy.stats.spearmanr(true, recovered)`
- **Sign agreement**: `np.mean(np.sign(recovered) == np.sign(true))`

**Confidence: MEDIUM for scikit-learn** (not yet installed; whether the constraint permits it needs clarification). **HIGH for numpy/scipy fallback** (all metrics proven, verified in scipy 1.15.3).

---

## What NOT to Use (and Why)

| Category | Library | Reason to Avoid |
|----------|---------|-----------------|
| **Interactive viz** | plotly, altair, bokeh | Produce HTML/JS output. Journals require PDF/EPS/TIFF. Can't compose with existing matplotlib pipeline |
| **Neural SBI** | BayesFlow, sbi, lampe | Neural network-based simulation-based inference frameworks. Massive overkill -- we already have a working L-BFGS-B optimizer. These add TensorFlow/PyTorch dependencies, GPU requirements, and training complexity. For classical parameter recovery (simulate from known params, fit back with existing optimizer, compare), they provide zero benefit |
| **DDM-specific** | HDDM, HSSM, PyDDM | Domain-specific to drift-diffusion models. Irrelevant to our 3-stage exploration-stopping-choice model |
| **Bayesian diagnostics** | ArviZ, PyMC | Adds heavy dependency tree (arviz alone pulls in xarray, netCDF4). Our fitting is maximum-likelihood (L-BFGS-B), not MCMC. SBC diagnostics require posterior samples we don't have |
| **R interop** | rpy2, reticulate | Adds R runtime dependency. All needed metrics exist in scipy/numpy |
| **New style packages** | pypubfigs, scorner, spiffyplots | Too new/niche for a publication pipeline. Risk of abandonment or API churn. seaborn + corner.py are stable, widely cited, and well-maintained |
| **Colormap anti-pattern** | `jet`, `rainbow` colormaps | Perceptually non-uniform; create artificial features in smooth data; 8% of male readers can't distinguish. Use `viridis`, `plasma`, or seaborn's `colorblind` palette |

**Confidence: HIGH** -- all exclusions based on verified capability overlap or documented anti-patterns.

---

## Installation

```bash
# Activate project environment
conda activate uncertainty

# Minimal additions (only seaborn + corner)
pip install seaborn==0.13.2 corner==2.2.3

# If scikit-learn is permitted
pip install scikit-learn

# Verify
python -c "
import seaborn; print('seaborn:', seaborn.__version__)
import corner; print('corner:', corner.__version__)
import matplotlib; print('matplotlib:', matplotlib.__version__)
print('Seaborn-matplotlib compatible:', matplotlib.__version__ not in ('3.6.1',))
"
```

### Dependency Compatibility Matrix

| Package | Required By | Matplotlib Dependency | Compatible with 3.10.8? |
|---------|------------|----------------------|--------------------------|
| seaborn 0.13.2 | - | `>=3.4, !=3.6.1` | YES |
| corner 2.2.3 | - | No explicit dep (uses whatever is installed) | YES |
| matplotlib 3.10.8 | seaborn, corner, existing scripts | - | (baseline) |
| scikit-learn 1.6 | - | No matplotlib dep | YES |

**Note:** Debian and openSUSE have backported patches for seaborn + matplotlib 3.10 compatibility. If issues arise with seaborn 0.13.2 + matplotlib 3.10.8, the fix is typically updating seaborn to the latest patch from the distribution's package manager, not downgrading matplotlib.

**Confidence:** HIGH for seaborn 0.13.2 + matplotlib 3.10.8 compatibility (backported patches exist). MEDIUM for corner.py (no explicit matplotlib version constraint -- it uses whatever is installed).

---

## Recommended Figure Architecture

The combined diagnostics figure (output of `3.6plot_simulation_combined_diagnostics.py`) should be structured as follows:

```
Figure (PDF, A4 landscape or double-column width)
|
+-- Row 1: Trajectory Comparison (GridSpec with shared time axis)
|   +-- Panel A: Uncertainty trajectory -- ground truth vs recovered (line plot with CI band)
|   +-- Panel B: Value trajectory -- ground truth vs recovered (line plot with CI band)
|   +-- Panel C: Scatter of recovered vs true trajectory values (sns.regplot with identity line)
|
+-- Row 2: Parameter Recovery (GridSpec + corner)
|   +-- Panel D: Parameter recovery corner plot (corner.corner with ground-truth lines)
|   +-- Panel E: Recovery metrics table or bar chart (Pearson r, RMSE, bias per parameter)
```

**Implementation approach:**
- Use `matplotlib.gridspec.GridSpec` with `constrained_layout=True` for the outer layout
- Use `corner.corner()` for Panel D (it creates its own subplot axes)
- Use `seaborn.regplot()` for Panel C (built on matplotlib, composable)
- Use raw `matplotlib` for Panels A, B (line plots with fill_between for CI bands)
- Use `seaborn.set_theme(style="whitegrid", palette="colorblind", context="paper")` for consistent styling
- Export as PDF (vector) with 300 DPI: `fig.savefig('diagnostics.pdf', bbox_inches='tight', dpi=300)`

**Key Matplotlib rcParams for publication quality:**
```python
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.format': 'pdf',
})
```

**Confidence: HIGH** -- this pattern is standard in computational cognitive science publications (see Schumacher et al. 2025, Computational Brain & Behavior; Pan & Hu 2025, Journal of Psychological Science).

---

## Trajectory Comparison Metrics

For quantifying how well the recovered latent trajectories match ground truth:

| Metric | Formula | What It Measures | Use When |
|--------|---------|-----------------|----------|
| **Pearson r** | `scipy.stats.pearsonr(true, recovered)` | Linear correlation | Standard; sensitive to outliers |
| **Spearman rho** | `scipy.stats.spearmanr(true, recovered)` | Rank correlation / monotonicity | Robust to nonlinear relationships and outliers |
| **RMSE** | `np.sqrt(np.mean((true - recovered)**2))` | Absolute error in original units | Interpretable error magnitude |
| **MAE** | `np.mean(np.abs(true - recovered))` | Average absolute deviation | Less sensitive to outliers than RMSE |
| **R-squared** | `1 - SS_res / SS_tot` | Proportion of variance explained | Overall fit quality |
| **Bias** | `np.mean(recovered - true)` | Systematic over/under-estimation | Detecting directional errors |

**Recommendation:** Report Pearson r for the main text (most common in the literature). Include RMSE and Spearman rho in supplementary materials. Plot all three on the combined diagnostics figure.

**Confidence: HIGH** -- all metrics computable from scipy 1.15.3 + numpy 2.2.6 (verified available). These are the standard metrics used in parameter recovery literature (bioRxiv 2025 parameter recovery studies; Schumacher et al. 2025).

---

## Parameter Recovery Assessment

For quantifying how well fitting recovers ground-truth parameters across N simulated datasets:

| Metric | Computation | Interpretation |
|--------|------------|----------------|
| **Per-parameter Pearson r** | `pearsonr(true_params[i], recovered_params[i])` across N sims | Linear recovery quality per parameter |
| **Per-parameter RMSE** | `np.sqrt(mean((true - recovered)**2))` across N sims | Absolute recovery error per parameter |
| **Per-parameter bias** | `mean(recovered - true)` across N sims | Systematic bias direction and magnitude |
| **Sign agreement rate** | `mean(sign(recovered) == sign(true))` | Critical for parameters whose sign has theoretical meaning |
| **Rank order recovery** | `spearmanr(true_params, recovered_params)` for each sim | Does fitting recover the relative importance ordering of parameters? |

**Critical insight from the literature:** Predictive accuracy (NLL) does not guarantee parameter validity. Multiple 2025 studies (bioRxiv: "Deep Learning Improves Parameter Estimation"; Avitan & Golan, arXiv:2510.23321) show models can match behavior perfectly while producing parameter estimates that are uncorrelated with ground truth. The parameter recovery analysis is therefore not optional -- it is the primary validation that the L-BFGS-B fitting pipeline is trustworthy.

**Confidence: HIGH** -- this methodology is gold-standard in cognitive modeling validation.

---

## Sources

- [seaborn 0.13.2 on PyPI](https://pypi.org/project/seaborn/0.13.2/) -- verified version and Python 3.10 compatibility
- [corner.py 2.2.3 on PyPI](https://pypi.org/project/corner/2.2.3/) -- verified version and Python >=3.9 requirement
- [Schumacher et al. (2025) -- "Validation and Comparison of Non-stationary Cognitive Models"](https://link.springer.com/article/10.1007/s42113-024-00218-4) -- Computational Brain & Behavior; simulation-based validation with parameter trajectory comparison
- [Pan & Hu (2025) -- "Neural Simulation-based Inference Approach to Cognitive Modelling"](https://jps.ecnu.edu.cn/EN/10.16719/j.cnki.1671-6981.20250406) -- Journal of Psychological Science; reviews modern model validation pipeline
- [Foreman-Mackey (2016) -- "corner.py: Scatterplot matrices in Python"](https://joss.theoj.org/papers/10.21105/joss.00024) -- JOSS; the canonical corner plot tool
- [Matplotlib GridSpec tutorial](https://matplotlib.org/stable/tutorials/intermediate/gridspec.html) -- official documentation for multi-panel figure layout
- [Seaborn installation guide](https://seaborn.pydata.org/installing.html) -- official dependency declarations
- [bioRxiv 2025 -- "Deep Learning Improves Parameter Estimation in RL Models"](https://www.biorxiv.org/content/10.1101/2025.03.21.644663v2) -- demonstrates parameter recovery metrics in cognitive modeling
- [Modrak et al. (2025) -- Simulation-Based Calibration in Bayesian Analysis](https://arviz-devs.github.io/EABM/Chapters/Simulation_based_calibration.html) -- ArviZ/SBC documentation for calibration checking
