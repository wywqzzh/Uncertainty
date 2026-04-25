from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.utils import model_spec_suffix, normalize_model_spec

FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit"
_NODE_COUNT = 14
_LAYER_GROUPS = (
    ("Layer 1", (1, 2)),
    ("Layer 2", (3, 4, 5, 6)),
    ("Layer 3", (7, 8, 9, 10, 11, 12, 13, 14)),
)
_LAYER_COLORS = (
    ("#1f77b4", "#4c9ed9"),
    ("#ff7f0e", "#f2a65a", "#d95f02", "#8c510a"),
    ("#2ca02c", "#66bd63", "#1b9e77", "#7570b3", "#e7298a", "#e6ab02", "#a6761d", "#666666"),
)


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _result_prefix(file_prefix: str, optimizer: str) -> str:
    return f"{_normalize_pipeline_prefix(file_prefix)}_{str(optimizer).lower()}"


def _parse_biases_text(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def _parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def _parse_choice_values(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    values = _parse_csv_values(value, label)
    invalid = [item for item in values if item not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return values


def _parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def _result_dir(
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    model_spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": _parse_biases_text(biases),
        }
    )
    return Path(output_dir) / model_spec_suffix(model_spec)


def _figure_dir(
    figs_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    model_spec = normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": _parse_biases_text(biases),
        }
    )
    return Path(figs_dir) / model_spec_suffix(model_spec)


def _belief_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    candidate = _result_dir(output_dir, update_mode, normalization, biases) / (
        f"{_result_prefix(file_prefix, optimizer)}_exploration_belief.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration belief file: {candidate}")


def _params_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    candidate = _result_dir(output_dir, update_mode, normalization, biases) / (
        f"{_result_prefix(file_prefix, optimizer)}_exploration_params.joblib"
    )
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration params file: {candidate}")


def _infer_prefix_from_belief_path(belief_path: str | Path) -> str:
    stem = Path(belief_path).stem
    suffix = "_exploration_belief"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def load_belief_payload(belief_path: str | Path) -> dict[str, Any]:
    path = Path(belief_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration belief file: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration belief file must contain a dict, got {type(payload).__name__}."
        )

    if "belief_trajs" not in payload:
        raise ValueError("Exploration belief file is missing key 'belief_trajs'.")
    return payload


def _model_spec_from_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict) or "model_spec" not in metadata:
        return None
    return normalize_model_spec(metadata["model_spec"])


def load_params_payload(params_path: str | Path) -> dict[str, Any]:
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration params file: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration params file must contain a dict, got {type(payload).__name__}."
        )
    if "params" not in payload or not isinstance(payload["params"], dict):
        raise ValueError("Exploration params payload must contain dict key 'params'.")
    return payload


def _sem_over_trials(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != _NODE_COUNT:
        raise ValueError(f"values must have shape (n_trials, 14), got {values.shape}.")
    if values.shape[0] <= 1:
        return np.zeros(_NODE_COUNT, dtype=np.float64)
    return values.std(axis=0, ddof=1) / np.sqrt(float(values.shape[0]))


def compute_belief_over_time(
    belief_payload: dict[str, Any],
    params_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    belief_trajs = belief_payload["belief_trajs"]
    if not isinstance(belief_trajs, list) or not belief_trajs:
        raise ValueError("belief_trajs must be a non-empty list.")

    mu_trajs: list[np.ndarray] = []
    sigma_trajs: list[np.ndarray] = []
    max_time = 0
    for belief_traj in belief_trajs:
        mu_traj = np.asarray(belief_traj["mu_traj"], dtype=np.float64)
        sigma_traj = np.asarray(belief_traj["sigma_traj"], dtype=np.float64)
        if mu_traj.ndim != 2 or mu_traj.shape[1] != _NODE_COUNT:
            raise ValueError(f"mu_traj must have shape (T, 14), got {mu_traj.shape}.")
        if sigma_traj.ndim != 2 or sigma_traj.shape[1] != _NODE_COUNT:
            raise ValueError(f"sigma_traj must have shape (T, 14), got {sigma_traj.shape}.")
        if sigma_traj.shape != mu_traj.shape:
            raise ValueError(
                f"sigma_traj must match mu_traj shape, got {sigma_traj.shape} vs {mu_traj.shape}."
            )
        mu_trajs.append(mu_traj)
        sigma_trajs.append(sigma_traj)
        max_time = max(max_time, int(sigma_traj.shape[0]))

    mean_mu_diff = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    sem_mu_diff = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    mean_sigma = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    sem_sigma = np.full((max_time, _NODE_COUNT), np.nan, dtype=np.float64)
    counts_by_time = np.zeros(max_time, dtype=np.int64)

    for time_idx in range(max_time):
        mu_rows = [
            mu_traj[time_idx] - mu_traj[-1]
            for mu_traj in mu_trajs
            if mu_traj.shape[0] > time_idx
        ]
        sigma_rows = [
            sigma_traj[time_idx] for sigma_traj in sigma_trajs if sigma_traj.shape[0] > time_idx
        ]
        if not mu_rows or not sigma_rows:
            continue
        mu_stack = np.vstack(mu_rows)
        sigma_stack = np.vstack(sigma_rows)
        counts_by_time[time_idx] = mu_stack.shape[0]
        mean_mu_diff[time_idx] = mu_stack.mean(axis=0)
        sem_mu_diff[time_idx] = _sem_over_trials(mu_stack)
        mean_sigma[time_idx] = sigma_stack.mean(axis=0)
        sem_sigma[time_idx] = _sem_over_trials(sigma_stack)

    time_index = np.arange(max_time, dtype=np.int64)
    n_trials = len(mu_trajs)

    if params_payload is not None:
        params = params_payload["params"]
        if "mu_prior" not in params or "sigma_prior" not in params:
            raise KeyError("Exploration params must contain 'mu_prior' and 'sigma_prior'.")
        mu_prior = float(params["mu_prior"])
        sigma_prior = float(params["sigma_prior"])
        prior_mu_rows = np.vstack(
            [np.full(_NODE_COUNT, mu_prior, dtype=np.float64) - mu_traj[-1] for mu_traj in mu_trajs]
        )
        time_index = np.concatenate([np.array([-1], dtype=np.int64), time_index])
        mean_mu_diff = np.vstack([prior_mu_rows.mean(axis=0, keepdims=True), mean_mu_diff])
        sem_mu_diff = np.vstack([_sem_over_trials(prior_mu_rows)[None, :], sem_mu_diff])
        mean_sigma = np.vstack([np.full((1, _NODE_COUNT), sigma_prior, dtype=np.float64), mean_sigma])
        sem_sigma = np.vstack([np.zeros((1, _NODE_COUNT), dtype=np.float64), sem_sigma])
        counts_by_time = np.concatenate([np.array([n_trials], dtype=np.int64), counts_by_time])

    return {
        "time_index": time_index,
        "mean_mu_diff": mean_mu_diff,
        "sem_mu_diff": sem_mu_diff,
        "mean_sigma": mean_sigma,
        "sem_sigma": sem_sigma,
        "counts_by_time": counts_by_time,
        "n_trials": n_trials,
    }


def compute_uncertainty_over_time(belief_payload: dict[str, Any]) -> dict[str, Any]:
    metrics = compute_belief_over_time(belief_payload)
    return {
        "time_index": metrics["time_index"],
        "mean_sigma": metrics["mean_sigma"],
        "sem_sigma": metrics["sem_sigma"],
        "counts_by_time": metrics["counts_by_time"],
        "n_trials": metrics["n_trials"],
    }


def _plot_layer_panel(
    ax: plt.Axes,
    time_index: np.ndarray,
    mean_values: np.ndarray,
    sem_values: np.ndarray,
    node_ids: tuple[int, ...],
    colors: tuple[str, ...],
    ylabel: str,
    title: str,
    errorevery: int,
    show_xlabel: bool,
) -> None:
    for color, node_id in zip(colors, node_ids, strict=True):
        node_idx = node_id - 1
        ax.errorbar(
            time_index,
            mean_values[:, node_idx],
            yerr=sem_values[:, node_idx],
            color=color,
            linewidth=1.6,
            elinewidth=0.8,
            capsize=2,
            errorevery=errorevery,
            alpha=0.95,
            label=f"Node {node_id}",
        )

    if show_xlabel:
        ax.set_xlabel("Time step")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", linewidth=0.8, alpha=0.25)
    ax.set_xticks(time_index)
    ax.legend(
        frameon=False,
        fontsize=8.5,
        ncol=2 if len(node_ids) > 4 else 1,
        loc="upper right",
    )


def plot_belief_over_time(
    metrics: dict[str, Any],
    output_path: str | Path,
    title: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    time_index = np.asarray(metrics["time_index"], dtype=np.int64)
    mean_mu_diff = np.asarray(metrics["mean_mu_diff"], dtype=np.float64)
    sem_mu_diff = np.asarray(metrics["sem_mu_diff"], dtype=np.float64)
    mean_sigma = np.asarray(metrics["mean_sigma"], dtype=np.float64)
    sem_sigma = np.asarray(metrics["sem_sigma"], dtype=np.float64)
    counts_by_time = np.asarray(metrics["counts_by_time"], dtype=np.int64)
    errorevery = max(1, int(np.ceil(len(time_index) / 10.0)))

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.8), sharex=True)
    fig.suptitle(f"{title} (Trials used at t=0 = {metrics['n_trials']})", fontsize=14)

    for col_idx, ((layer_name, node_ids), colors) in enumerate(zip(_LAYER_GROUPS, _LAYER_COLORS, strict=True)):
        _plot_layer_panel(
            axes[0, col_idx],
            time_index,
            mean_mu_diff,
            sem_mu_diff,
            node_ids,
            colors,
            ylabel=r"Mean value diff ($\mu_t - \mu_{final}$)",
            title=f"{layer_name}: value diff",
            errorevery=errorevery,
            show_xlabel=False,
        )
        _plot_layer_panel(
            axes[1, col_idx],
            time_index,
            mean_sigma,
            sem_sigma,
            node_ids,
            colors,
            ylabel="Mean uncertainty (sigma)",
            title=f"{layer_name}: uncertainty",
            errorevery=errorevery,
            show_xlabel=True,
        )

    final_counts = counts_by_time[counts_by_time > 0]
    if final_counts.size > 0:
        fig.text(
            0.99,
            0.01,
            f"Trials used at final step = {int(final_counts[-1])}",
            ha="right",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()
    fig.subplots_adjust(top=0.90, bottom=0.07, hspace=0.32, wspace=0.22)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output


def plot_uncertainty_over_time(
    metrics: dict[str, Any],
    output_path: str | Path,
    title: str,
) -> Path:
    belief_like_metrics = {
        "time_index": metrics["time_index"],
        "mean_mu_diff": np.full_like(metrics["mean_sigma"], np.nan),
        "sem_mu_diff": np.full_like(metrics["sem_sigma"], np.nan),
        "mean_sigma": metrics["mean_sigma"],
        "sem_sigma": metrics["sem_sigma"],
        "counts_by_time": metrics["counts_by_time"],
        "n_trials": metrics["n_trials"],
    }
    return plot_belief_over_time(belief_like_metrics, output_path, title)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot value and uncertainty trajectories over time by tree layer."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated file prefixes, e.g. Xixi,eyeMovement_Yaya_20sessions.",
    )
    parser.add_argument(
        "--belief-path",
        type=Path,
        default=None,
        help="Path to *_exploration_belief.joblib. If omitted, resolved from --file-prefix.",
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=None,
        help="Path to *_exploration_params.joblib. If omitted, resolved from --file-prefix.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_belief_over_time.png.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="de_lbfgsb",
        help="Optimizer suffix used to resolve fitted result files.(lbfgsb, de, de_lbfgsb, cmaes)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SUBJECT_FIT_DIR,
        help="Root directory that contains per-model result subdirectories.",
    )
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        default="single,init_sigma,separate",
        help="Comma-separated update modes.",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        default="raw,global_scaling,stepwise_zscore",
        help="Comma-separated normalization modes.",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="side,switch,class",
        help="Bias spec. Use ';' to run multiple specs, e.g. 'side,switch,class;side;none'.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Value and Uncertainty Over Time",
        help="Figure title.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        file_prefixes = [_normalize_pipeline_prefix(item) for item in _parse_csv_values(args.file_prefixes, "file_prefix")]
        update_modes = _parse_choice_values(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = _parse_choice_values(
            args.normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = _parse_bias_specs(args.biases)
    except ValueError as exc:
        parser.error(str(exc))

    n_tasks = len(file_prefixes) * len(update_modes) * len(normalizations) * len(bias_specs)
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")
    if (args.belief_path is not None or args.params_path is not None) and n_tasks != 1:
        parser.error("--belief-path/--params-path can only be used when exactly one plot is requested.")

    if args.belief_path is not None:
        file_prefixes = [_infer_prefix_from_belief_path(args.belief_path)]

    for file_prefix in file_prefixes:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    if args.belief_path is not None:
                        belief_path = args.belief_path
                    else:
                        belief_path = _belief_path_from_prefix(
                            file_prefix,
                            args.optimizer,
                            args.output_dir,
                            update_mode,
                            normalization,
                            biases,
                        )
                    params_path = (
                        args.params_path
                        if args.params_path is not None
                        else _params_path_from_prefix(
                            file_prefix,
                            args.optimizer,
                            args.output_dir,
                            update_mode,
                            normalization,
                            biases,
                        )
                    )

                    belief_payload = load_belief_payload(belief_path)
                    params_payload = load_params_payload(params_path)
                    metrics = compute_belief_over_time(belief_payload, params_payload=params_payload)
                    payload_model_spec = _model_spec_from_payload(belief_payload)
                    effective_update_mode = update_mode
                    effective_normalization = normalization
                    effective_biases = biases
                    if payload_model_spec is not None:
                        effective_update_mode = str(payload_model_spec["update_mode"])
                        effective_normalization = str(payload_model_spec["normalization"])
                        enabled_biases = tuple(payload_model_spec["enabled_biases"])
                        effective_biases = ",".join(enabled_biases) if enabled_biases else "none"

                    if args.output_path is None:
                        output_path = _figure_dir(
                            FIGS_DIR,
                            effective_update_mode,
                            effective_normalization,
                            effective_biases,
                        ) / f"{file_prefix}_{str(args.optimizer).lower()}_belief_over_time.png"
                    else:
                        output_path = args.output_path

                    saved_path = plot_belief_over_time(metrics, output_path, args.title)
                    print(f"Belief file: {belief_path}")
                    print(f"Params file: {params_path}")
                    print(f"Trials used at t=0: {metrics['n_trials']}")
                    print(f"Max time steps: {len(metrics['time_index'])}")
                    print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
