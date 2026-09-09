"""Estimate dataset-level dynamic-switch constants before seed optimization."""

import numpy as np
from scipy.optimize import least_squares


def switch_statistics(
    fixations: np.ndarray, lengths: np.ndarray, side: np.ndarray,
) -> dict:
    """Count at-risk transitions and completed same-side runs.

    Terminal runs are censored: they contribute observed transitions, but are
    not included in the completed-run mean. No transition crosses trial bounds.
    """
    opportunities = np.zeros(fixations.shape[1] + 1, dtype=np.int64)
    switches = np.zeros_like(opportunities)
    completed = []
    for sequence, length in zip(fixations, lengths):
        run = 1
        for step in range(1, int(length)):
            opportunities[run] += 1
            if side[sequence[step]] != side[sequence[step - 1]]:
                switches[run] += 1
                completed.append(run)
                run = 1
            else:
                run += 1
    if not completed:
        raise ValueError("Switch calibration needs at least one completed same-side run.")
    r = np.flatnonzero(opportunities)
    return {
        "center": float(np.mean(completed)),
        "completed_runs": len(completed),
        "run_lengths": r.tolist(),
        "opportunities": opportunities[r].tolist(),
        "switches": switches[r].tolist(),
    }


def estimate_switch_parameters(
    fixations: np.ndarray, lengths: np.ndarray, side: np.ndarray,
) -> dict:
    """Fit an increasing exponential hazard, weighted by observed opportunities."""
    statistics = switch_statistics(fixations, lengths, side)
    r = np.asarray(statistics["run_lengths"])
    opportunities = np.asarray(statistics["opportunities"])
    switches = np.asarray(statistics["switches"])
    if len(r) < 3:
        raise ValueError("Switch calibration needs at least three observed run lengths.")
    rates = switches / opportunities
    weights = np.sqrt(opportunities / opportunities.sum())
    span = float(r[-1] - r[0])
    lower, upper = np.log(span * 1e-3), np.log(span * 1e3)

    def curve(parameters):
        start, fraction, log_tau = parameters
        tau = np.exp(log_tau)
        # Stable version of expm1((r-r_min)/tau) / expm1(span/tau).
        shape = (np.exp((r - r[-1]) / tau) * -np.expm1(-(r - r[0]) / tau)
                 / -np.expm1(-span / tau))
        return start + (1.0 - start) * fraction * shape

    candidates = []
    for scale in (.2, 1., 5.):
        result = least_squares(
            lambda parameters: weights * (curve(parameters) - rates),
            [np.clip(rates[0], .01, .99), .5, np.log(span * scale)],
            bounds=([0., 0., lower], [1., 1., upper]),
            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000,
        )
        if result.success:
            candidates.append(result)
    if not candidates:
        raise ValueError("Exponential switch calibration did not converge.")
    best = min(candidates, key=lambda result: result.cost)
    start, fraction, log_tau = best.x
    constant_error = np.sum(weights**2 * (rates - np.average(rates, weights=opportunities))**2)
    if (constant_error - 2.0 * best.cost <= 1e-10
            or (1.0 - start) * fraction < 1e-6
            or min(log_tau - lower, upper - log_tau) < 1e-3):
        raise ValueError("Switch tau is not identifiable (flat or limiting curve); use fixed switch settings.")
    tau = float(np.exp(log_tau))
    if (fixations.shape[1] - statistics["center"]) / tau >= np.log(np.finfo(float).max):
        raise ValueError("Calibrated tau would overflow the dynamic switch feature; use fixed switch settings.")
    return {
        **statistics,
        "method": "weighted_exponential_v1",
        "tau": tau,
        "fitted_rates": curve(best.x).tolist(),
        "weighted_squared_error": float(2.0 * best.cost),
    }
