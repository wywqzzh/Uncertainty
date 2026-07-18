# -*- coding: utf-8 -*-
"""Plot parameter-distance vs function-distance for observation noise curves."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.model.primitives import sigma_min_max_from_log_fraction  # noqa: E402
from uncertainty.model.descriptive.params import (  # noqa: E402
    DESCRIPTIVE_SIGMA_MAX_CAP,
    get_update_params,
    normalize_model_spec,
)
from uncertainty.paths import ANALYSIS_FIGURES_DIR, DESCRIPTIVE_OUTPUT_DIR  # noqa: E402
from uncertainty.outputs import exploration_params_payload, load_fit_result  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402


DEFAULT_OUTPUT_PATH = (
    ANALYSIS_FIGURES_DIR
    / "obs_noise_parameter_function_distance_scatter.png"
)


def _parse_bounds(text: str, label: str, *, allow_zero_lower: bool = False) -> tuple[float, float]:
    values = [part.strip() for part in str(text).split(",") if part.strip()]
    if len(values) != 2:
        raise ValueError(f"{label} must contain exactly two comma-separated values.")
    lower, upper = (float(values[0]), float(values[1]))
    finite = np.isfinite(lower) and np.isfinite(upper)
    lower_ok = lower >= 0.0 if allow_zero_lower else lower > 0.0
    if not finite or not lower_ok or upper <= lower:
        op = "0 <= lower < upper" if allow_zero_lower else "0 < lower < upper"
        raise ValueError(f"{label} must satisfy {op}, got {text!r}.")
    return lower, upper


def _task_distance_values(l: float) -> np.ndarray:
    geom = build_geometry(l=float(l))
    return np.asarray(geom["dist_matrix"], dtype=np.float64).reshape(-1)


def _distance_grid(l: float, n_grid: int) -> np.ndarray:
    geom = build_geometry(l=float(l))
    max_distance = float(np.max(np.asarray(geom["dist_matrix"], dtype=np.float64)))
    return np.linspace(0.0, max_distance, int(n_grid), dtype=np.float64)


def _sample_params(
    *,
    rng: np.random.Generator,
    n_params: int,
    first_bounds: tuple[float, float],
    second_bounds: tuple[float, float],
    sampling: str,
    enforce_monotonic: bool,
) -> np.ndarray:
    if sampling == "log":
        first = np.exp(rng.uniform(np.log(first_bounds[0]), np.log(first_bounds[1]), int(n_params)))
        second = np.exp(rng.uniform(np.log(second_bounds[0]), np.log(second_bounds[1]), int(n_params)))
    elif sampling == "uniform":
        first = rng.uniform(first_bounds[0], first_bounds[1], int(n_params))
        second = rng.uniform(second_bounds[0], second_bounds[1], int(n_params))
    else:
        raise ValueError(f"sampling must be 'log' or 'uniform', got {sampling!r}.")
    if enforce_monotonic:
        low = np.minimum(first, second)
        high = np.maximum(first, second)
        first, second = low, high
    return np.column_stack([first, second]).astype(np.float64)


def _param_vectors(
    params: np.ndarray,
    *,
    first_bounds: tuple[float, float],
    second_bounds: tuple[float, float],
    transform: str,
    gamma_bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    if params.ndim != 2 or params.shape[1] not in {2, 3}:
        raise ValueError(f"params must have shape (n, 2) or (n, 3), got {params.shape}.")
    first = np.asarray(params[:, 0], dtype=np.float64)
    second = np.asarray(params[:, 1], dtype=np.float64)
    gamma = np.asarray(params[:, 2], dtype=np.float64) if params.shape[1] == 3 else None
    if gamma is not None and gamma_bounds is None:
        raise ValueError("gamma_bounds are required for three-parameter vectors.")
    if transform == "raw":
        columns = [first, second] if gamma is None else [first, second, gamma]
        return np.column_stack(columns).astype(np.float64)
    if transform == "log":
        columns = [np.log(first), np.log(second)]
        if gamma is not None:
            columns.append(np.log(gamma))
        return np.column_stack(columns).astype(np.float64)
    if transform == "normalized_log":
        first_vec = (np.log(first) - np.log(first_bounds[0])) / (
            np.log(first_bounds[1]) - np.log(first_bounds[0])
        )
        second_vec = (np.log(second) - np.log(second_bounds[0])) / (
            np.log(second_bounds[1]) - np.log(second_bounds[0])
        )
        columns = [first_vec, second_vec]
        if gamma is not None:
            assert gamma_bounds is not None
            gamma_vec = (gamma - gamma_bounds[0]) / (gamma_bounds[1] - gamma_bounds[0])
            columns.append(gamma_vec)
        return np.column_stack(columns).astype(np.float64)
    raise ValueError(
        "param_transform must be one of 'raw', 'log', or 'normalized_log', "
        f"got {transform!r}."
    )


def _random_pairs(rng: np.random.Generator, n_params: int, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    left = rng.integers(0, int(n_params), size=int(n_pairs), dtype=np.int64)
    right = rng.integers(0, int(n_params), size=int(n_pairs), dtype=np.int64)
    same = left == right
    while np.any(same):
        right[same] = rng.integers(0, int(n_params), size=int(np.sum(same)), dtype=np.int64)
        same = left == right
    return left, right


def _pair_distance(vectors: np.ndarray, left: np.ndarray, right: np.ndarray, metric: str) -> np.ndarray:
    left_vectors = np.asarray(vectors[left], dtype=np.float64)
    right_vectors = np.asarray(vectors[right], dtype=np.float64)
    if metric == "euclidean":
        return np.linalg.norm(left_vectors - right_vectors, axis=1)
    if metric == "cosine":
        left_norm = np.linalg.norm(left_vectors, axis=1)
        right_norm = np.linalg.norm(right_vectors, axis=1)
        denom = np.clip(left_norm * right_norm, 1e-300, None)
        cosine_similarity = np.sum(left_vectors * right_vectors, axis=1) / denom
        return 1.0 - np.clip(cosine_similarity, -1.0, 1.0)
    raise ValueError(f"param_distance must be 'euclidean' or 'cosine', got {metric!r}.")


def _log_sigma_values(
    params: np.ndarray,
    distances: np.ndarray,
    *,
    curve_form: str,
    distance_power: float,
) -> np.ndarray:
    first = np.asarray(params[:, 0], dtype=np.float64)[:, None]
    second = np.asarray(params[:, 1], dtype=np.float64)[:, None]
    distance_array = np.asarray(distances, dtype=np.float64)
    if curve_form == "endpoint":
        dmax = float(np.max(distance_array))
        if dmax <= 0.0:
            raise ValueError("endpoint curve requires at least one positive distance.")
        d_ratio = (distance_array / dmax)[None, :]
        return np.log(first) + d_ratio * (np.log(second) - np.log(first))
    if curve_form == "additive_power":
        if params.shape[1] == 3:
            gamma = np.asarray(params[:, 2], dtype=np.float64)[:, None]
        else:
            gamma = float(distance_power)
        if np.any(np.asarray(gamma) <= 0.0):
            raise ValueError(f"distance_power must be positive, got {distance_power}.")
        dmax = float(np.max(distance_array))
        if dmax <= 0.0:
            raise ValueError("additive_power curve requires at least one positive distance.")
        d_ratio = np.clip(distance_array / dmax, 0.0, 1.0)[None, :]
        sigma = first + (second - first) * np.power(d_ratio, gamma, dtype=np.float64)
        return np.log(np.clip(sigma, 1e-300, None))
    if curve_form == "power_exp":
        power = float(distance_power)
        if power <= 0.0:
            raise ValueError(f"distance_power must be positive, got {distance_power}.")
        distance_term = np.power(distance_array, power, dtype=np.float64)[None, :]
        return np.log(first) + 0.5 * second * distance_term
    raise ValueError(
        "curve_form must be 'endpoint', 'additive_power', or 'power_exp', "
        f"got {curve_form!r}."
    )


def _weighted_rmse(diff: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(np.square(diff, dtype=np.float64) * weights[None, :], axis=1))


def _function_distances(
    params: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    distances: np.ndarray,
    weights: np.ndarray,
    curve_form: str,
    distance_power: float,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    sigma_rmse = np.empty(left.shape[0], dtype=np.float64)
    log_sigma_rmse = np.empty(left.shape[0], dtype=np.float64)

    for start in range(0, left.shape[0], int(chunk_size)):
        stop = min(start + int(chunk_size), left.shape[0])
        p_left = params[left[start:stop]]
        p_right = params[right[start:stop]]
        log_left = _log_sigma_values(
            p_left,
            distances,
            curve_form=curve_form,
            distance_power=distance_power,
        )
        log_right = _log_sigma_values(
            p_right,
            distances,
            curve_form=curve_form,
            distance_power=distance_power,
        )
        sigma_left = np.exp(np.clip(log_left, -700.0, 700.0))
        sigma_right = np.exp(np.clip(log_right, -700.0, 700.0))
        sigma_rmse[start:stop] = _weighted_rmse(sigma_left - sigma_right, weights)
        log_sigma_rmse[start:stop] = _weighted_rmse(log_left - log_right, weights)

    return sigma_rmse, log_sigma_rmse


def _load_fit_params(fit_dir: Path) -> list[tuple[str, float, float, float]]:
    if not fit_dir.exists():
        return []
    rows: list[tuple[str, float, float, float]] = []
    for path in sorted(fit_dir.glob("*.joblib")):
        try:
            payload = exploration_params_payload(load_fit_result(path))
        except (OSError, TypeError, ValueError):
            continue
        params = payload.get("params", {})
        metadata = payload.get("metadata", {})
        try:
            spec = normalize_model_spec(metadata.get("model_spec"))
            log_sigma_min, sigma_max_frac, gamma = get_update_params(
                params,
                "explore",
                spec,
            )
        except (KeyError, TypeError, ValueError):
            continue
        sigma_min_obs, sigma_max_obs = sigma_min_max_from_log_fraction(
            log_sigma_min,
            sigma_max_frac,
            DESCRIPTIVE_SIGMA_MAX_CAP,
        )
        label = path.name.split("__", 1)[0]
        rows.append((label, float(sigma_min_obs), float(sigma_max_obs), float(gamma)))
    return rows


def _fit_pair_distances(
    fit_params: list[tuple[str, float, float, float]],
    *,
    first_bounds: tuple[float, float],
    second_bounds: tuple[float, float],
    param_transform: str,
    param_distance_metric: str,
    distances: np.ndarray,
    weights: np.ndarray,
    curve_form: str,
    distance_power: float,
    gamma_bounds: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if len(fit_params) < 2:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, []

    labels = [row[0] for row in fit_params]
    params = np.array([[row[1], row[2], row[3]] for row in fit_params], dtype=np.float64)
    vectors = _param_vectors(
        params,
        first_bounds=first_bounds,
        second_bounds=second_bounds,
        transform=param_transform,
        gamma_bounds=gamma_bounds,
    )
    left: list[int] = []
    right: list[int] = []
    pair_labels: list[str] = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            left.append(i)
            right.append(j)
            pair_labels.append(f"{labels[i]} vs {labels[j]}")
    left_idx = np.asarray(left, dtype=np.int64)
    right_idx = np.asarray(right, dtype=np.int64)
    param_dist = _pair_distance(vectors, left_idx, right_idx, param_distance_metric)
    sigma_rmse, log_rmse = _function_distances(
        params,
        left_idx,
        right_idx,
        distances,
        weights,
        curve_form,
        distance_power,
        chunk_size=max(1, len(left_idx)),
    )
    return param_dist, sigma_rmse, log_rmse, pair_labels


def _plot_scatter(
    *,
    param_distance: np.ndarray,
    sigma_rmse: np.ndarray,
    log_sigma_rmse: np.ndarray,
    fit_param_distance: np.ndarray,
    fit_sigma_rmse: np.ndarray,
    fit_log_sigma_rmse: np.ndarray,
    output_path: Path,
    param_transform: str,
    param_distance_metric: str,
    distance_mode: str,
    curve_form: str,
    distance_power: float,
    n_params: int,
    n_pairs: int,
    gamma_bounds: tuple[float, float] | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), constrained_layout=True)

    panels = [
        (axes[0], sigma_rmse, fit_sigma_rmse, "Function Euclidean distance: RMSE in sigma(d)", "log"),
        (axes[1], log_sigma_rmse, fit_log_sigma_rmse, "Function Euclidean distance: RMSE in log sigma(d)", "linear"),
    ]
    for ax, y_values, fit_y, ylabel, yscale in panels:
        ax.scatter(
            param_distance,
            y_values,
            s=4,
            alpha=0.06,
            color="#3c5488",
            linewidths=0,
            rasterized=True,
        )
        if fit_param_distance.size:
            ax.scatter(
                fit_param_distance,
                fit_y,
                s=70,
                color="#c43c39",
                edgecolor="white",
                linewidth=0.8,
                marker="X",
                label="current fitted pairs",
                zorder=5,
            )
            ax.legend(frameon=False, loc="best")
        corr = float(np.corrcoef(param_distance, y_values)[0, 1])
        ax.text(
            0.03,
            0.96,
            f"Pearson r={corr:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10,
        )
        ax.set_xlabel(f"Parameter distance ({param_transform}, {param_distance_metric})")
        ax.set_ylabel(ylabel)
        ax.set_yscale(yscale)
        ax.grid(True, alpha=0.25)

    if curve_form == "additive_power" and gamma_bounds is not None:
        shape_text = f", gamma=free[{gamma_bounds[0]:g},{gamma_bounds[1]:g}]"
    elif curve_form == "additive_power":
        shape_text = f", gamma={distance_power:g}"
    else:
        shape_text = ""
    fig.suptitle(
        "Observation-noise degeneracy search: "
        f"curve={curve_form}{shape_text}, n_params={n_params}, "
        f"n_pairs={n_pairs}, distances={distance_mode}",
        fontsize=13.5,
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scatter plot of observation-noise parameter distance vs function distance."
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--fit-dir", type=Path, default=DESCRIPTIVE_OUTPUT_DIR)
    parser.add_argument("--n-params", type=int, default=4000)
    parser.add_argument("--n-pairs", type=int, default=120000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--curve-form",
        choices=("endpoint", "additive_power", "power_exp"),
        default="additive_power",
        help=(
            "endpoint uses sigma(d)=sigma_0*(sigma_max/sigma_0)^(d/dmax); "
            "additive_power uses sigma(d)=sigma_min+(sigma_max-sigma_min)*(d/dmax)^gamma; "
            "power_exp is a generic two-parameter exponential comparison curve."
        ),
    )
    parser.add_argument(
        "--sigma-bounds",
        type=str,
        default="0.005,10.0",
        help="Bounds for sigma_min in additive-power mode, or the first parameter in other modes.",
    )
    parser.add_argument(
        "--sigma-max-bounds",
        type=str,
        default="0.005,30.0",
        help="Bounds for sigma_max in endpoint mode.",
    )
    parser.add_argument(
        "--alpha-bounds",
        type=str,
        default="0.0,5.0",
        help="Bounds for alpha in power_exp mode.",
    )
    parser.add_argument(
        "--allow-decreasing",
        action="store_true",
        help="In endpoint mode, allow sigma_max < sigma_0 instead of enforcing monotone growth.",
    )
    parser.add_argument("--sampling", choices=("log", "uniform"), default="uniform")
    parser.add_argument("--param-transform", choices=("raw", "log", "normalized_log"), default="raw")
    parser.add_argument("--param-distance", choices=("euclidean", "cosine"), default="euclidean")
    parser.add_argument("--distance-mode", choices=("task", "grid"), default="task")
    parser.add_argument(
        "--distance-power",
        type=float,
        default=1.0,
        help=(
            "Gamma for --curve-form=additive_power, or the exponent applied to "
            "distance for --curve-form=power_exp."
        ),
    )
    parser.add_argument(
        "--fit-gamma",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include gamma in the sampled parameter vector for additive_power curves.",
    )
    parser.add_argument(
        "--gamma-bounds",
        type=str,
        default="1.0,2.0",
        help="Uniform sampling bounds for gamma when --fit-gamma is enabled.",
    )
    parser.add_argument("--distance-grid-size", type=int, default=250)
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--l", type=float, default=1.0)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        sigma_bounds = _parse_bounds(args.sigma_bounds, "sigma_bounds")
        gamma_bounds = _parse_bounds(args.gamma_bounds, "gamma_bounds")
        if args.fit_gamma and args.curve_form != "additive_power":
            raise ValueError("--fit-gamma requires --curve-form=additive_power.")
        if args.curve_form in {"endpoint", "additive_power"}:
            second_bounds = _parse_bounds(args.sigma_max_bounds, "sigma_max_bounds")
            first_bounds = sigma_bounds
            fit_params = (
                _load_fit_params(Path(args.fit_dir))
                if args.curve_form == "additive_power" and args.fit_gamma
                else []
            )
            enforce_monotonic = not bool(args.allow_decreasing)
        else:
            second_bounds = _parse_bounds(args.alpha_bounds, "alpha_bounds", allow_zero_lower=True)
            first_bounds = sigma_bounds
            fit_params: list[tuple[str, float, float, float]] = []
            enforce_monotonic = False
        if args.sampling == "log" and (first_bounds[0] <= 0.0 or second_bounds[0] <= 0.0):
            raise ValueError("log sampling requires strictly positive lower bounds.")
        if args.n_params < 2:
            raise ValueError("--n-params must be >= 2.")
        if args.n_pairs < 1:
            raise ValueError("--n-pairs must be >= 1.")
        if args.chunk_size < 1:
            raise ValueError("--chunk-size must be >= 1.")
        if args.distance_grid_size < 2:
            raise ValueError("--distance-grid-size must be >= 2.")
        if args.distance_power <= 0.0:
            raise ValueError("--distance-power must be positive.")
    except ValueError as exc:
        parser.error(str(exc))

    rng = np.random.default_rng(int(args.seed))
    params = _sample_params(
        rng=rng,
        n_params=int(args.n_params),
        first_bounds=first_bounds,
        second_bounds=second_bounds,
        sampling=args.sampling,
        enforce_monotonic=enforce_monotonic,
    )
    active_gamma_bounds: tuple[float, float] | None = None
    if args.fit_gamma:
        gamma = rng.uniform(gamma_bounds[0], gamma_bounds[1], int(args.n_params))
        params = np.column_stack([params, gamma]).astype(np.float64)
        active_gamma_bounds = gamma_bounds
    vectors = _param_vectors(
        params,
        first_bounds=first_bounds,
        second_bounds=second_bounds,
        transform=args.param_transform,
        gamma_bounds=active_gamma_bounds,
    )
    left, right = _random_pairs(rng, int(args.n_params), int(args.n_pairs))
    param_distance = _pair_distance(vectors, left, right, str(args.param_distance))

    if args.distance_mode == "task":
        distances = _task_distance_values(float(args.l))
        weights = np.full(distances.shape[0], 1.0 / float(distances.shape[0]), dtype=np.float64)
    else:
        distances = _distance_grid(float(args.l), int(args.distance_grid_size))
        weights = np.full(distances.shape[0], 1.0 / float(distances.shape[0]), dtype=np.float64)

    sigma_rmse, log_sigma_rmse = _function_distances(
        params,
        left,
        right,
        distances,
        weights,
        curve_form=str(args.curve_form),
        distance_power=float(args.distance_power),
        chunk_size=int(args.chunk_size),
    )
    (
        fit_param_distance,
        fit_sigma_rmse,
        fit_log_sigma_rmse,
        fit_pair_labels,
    ) = _fit_pair_distances(
        fit_params,
        first_bounds=first_bounds,
        second_bounds=second_bounds,
        param_transform=args.param_transform,
        param_distance_metric=str(args.param_distance),
        distances=distances,
        weights=weights,
        curve_form=str(args.curve_form),
        distance_power=float(args.distance_power),
        gamma_bounds=active_gamma_bounds,
    )
    output_path = _plot_scatter(
        param_distance=param_distance,
        sigma_rmse=sigma_rmse,
        log_sigma_rmse=log_sigma_rmse,
        fit_param_distance=fit_param_distance,
        fit_sigma_rmse=fit_sigma_rmse,
        fit_log_sigma_rmse=fit_log_sigma_rmse,
        output_path=Path(args.output_path),
        param_transform=str(args.param_transform),
        param_distance_metric=str(args.param_distance),
        distance_mode=str(args.distance_mode),
        curve_form=str(args.curve_form),
        distance_power=float(args.distance_power),
        n_params=int(args.n_params),
        n_pairs=int(args.n_pairs),
        gamma_bounds=active_gamma_bounds,
    )

    print(f"Saved figure: {output_path}")
    print(f"Random-pair Pearson r, sigma_rmse: {np.corrcoef(param_distance, sigma_rmse)[0, 1]:.6f}")
    print(f"Random-pair Pearson r, log_sigma_rmse: {np.corrcoef(param_distance, log_sigma_rmse)[0, 1]:.6f}")
    if fit_pair_labels:
        for label, pdist, sdist, ldist in zip(
            fit_pair_labels,
            fit_param_distance,
            fit_sigma_rmse,
            fit_log_sigma_rmse,
            strict=True,
        ):
            print(
                f"Fitted pair {label}: param_dist={pdist:.6g} "
                f"sigma_rmse={sdist:.6g} "
                f"log_sigma_rmse={ldist:.6g}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
