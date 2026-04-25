from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.core import obs_noise_sq
from model.geometry import build_geometry
from model.utils import model_spec_suffix, normalize_model_spec

FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
SUBJECT_FIT_DIR = PROJECT_ROOT / "outputs" / "subject_fit"
FIX_COLOR = "#d62728"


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
    raise FileNotFoundError(f"Could not find exploration result file: {candidate}")


def load_exploration_result(params_path: str | Path) -> dict[str, Any]:
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration result file: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration result file must contain a dict, got {type(payload).__name__}."
        )
    if "params" not in payload:
        raise ValueError("Exploration result payload must contain 'params'.")
    params = payload["params"]
    if not isinstance(params, dict):
        raise TypeError("payload['params'] must be a dict.")
    return payload


def _model_spec_from_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict) or "model_spec" not in metadata:
        return None
    return normalize_model_spec(metadata["model_spec"])


def compute_obs_sigma_profile(
    payload: dict[str, Any],
    fixation_node: int,
    stage: str,
    l: float = 1.0,
) -> dict[str, Any]:
    if stage not in {"init", "explore"}:
        raise ValueError(f"stage must be 'init' or 'explore', got {stage!r}.")
    if fixation_node < 0 or fixation_node > 14:
        raise ValueError(f"fixation_node must be in [0, 14], got {fixation_node}.")

    params = payload["params"]
    if "sigma_min" in params and "alpha_obs" in params:
        sigma_min_key = "sigma_min"
        alpha_key = "alpha_obs"
    elif stage == "init" and "sigma_min_init" in params and "alpha_obs" in params:
        sigma_min_key = "sigma_min_init"
        alpha_key = "alpha_obs"
    elif stage == "explore" and "sigma_min_explore" in params and "alpha_obs" in params:
        sigma_min_key = "sigma_min_explore"
        alpha_key = "alpha_obs"
    else:
        sigma_min_key = f"sigma_min_{stage}"
        alpha_key = f"alpha_obs_{stage}"
    if sigma_min_key not in params or alpha_key not in params:
        raise KeyError(f"params must contain {sigma_min_key!r} and {alpha_key!r}.")

    sigma_min = float(params[sigma_min_key])
    alpha_obs = float(params[alpha_key])
    sigma_prior = float(params["sigma_prior"]) if "sigma_prior" in params else None
    geom = build_geometry(l=l)

    noise_sq = obs_noise_sq(
        fixation_node=fixation_node,
        dist_matrix=geom["dist_matrix"],
        sigma_min=sigma_min,
        alpha_obs=alpha_obs,
    )
    obs_sigma = np.sqrt(noise_sq, dtype=np.float64)
    distances = np.asarray(geom["dist_matrix"][fixation_node, 1:15], dtype=np.float64)
    node_ids = np.arange(1, 15, dtype=np.int64)
    coords = np.asarray(geom["node_coords"], dtype=np.float64)

    return {
        "params": params,
        "stage": stage,
        "fixation_node": int(fixation_node),
        "sigma_min": sigma_min,
        "alpha_obs": alpha_obs,
        "sigma_prior": sigma_prior,
        "node_ids": node_ids,
        "coords": coords,
        "distances": distances,
        "obs_sigma": obs_sigma,
        "all_coords": np.asarray(geom["all_coords"], dtype=np.float64),
    }


def plot_obs_sigma_profile(
    profile: dict[str, Any],
    output_path: str | Path,
    title: str,
    trim_largest: int = 3,
) -> Path:
    return plot_obs_sigma_profiles([profile], output_path, title, trim_largest=trim_largest)


def _plot_obs_sigma_profile_on_axis(
    ax: plt.Axes,
    profile: dict[str, Any],
    title: str,
    trim_largest: int,
) -> None:
    fixation_node = int(profile["fixation_node"])
    distances = np.asarray(profile["distances"], dtype=np.float64)
    sigma_min = float(profile["sigma_min"])
    alpha_obs = float(profile["alpha_obs"])
    sigma_prior = profile.get("sigma_prior")
    stage = str(profile["stage"])

    unique_distances = np.unique(np.round(distances, decimals=12))
    if trim_largest > 0 and unique_distances.size > trim_largest:
        unique_distances = unique_distances[: unique_distances.size - trim_largest]
    sigma_values = sigma_min * np.exp(
        0.5 * alpha_obs * np.square(unique_distances, dtype=np.float64)
    )

    ax.plot(
        unique_distances,
        sigma_values,
        color="#1f77b4",
        linewidth=2.2,
        marker="o",
        markersize=5.5,
    )

    ax.set_xlabel("Euclidean distance from current fixation")
    ax.set_ylabel(r"$\sigma_{obs}$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", linewidth=0.8, alpha=0.3)

    fixation_label = "O" if fixation_node == 0 else str(fixation_node)
    ax.set_title(
        f"{title} ({stage}, fix={fixation_label})\n"
        + rf"$\sigma_{{min}}={sigma_min:.3f}$, $\alpha={alpha_obs:.3f}$",
        fontsize=12.5,
    )
    ax.set_xticks(unique_distances)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.tick_params(axis="x", labelsize=8.5, pad=4)
    ax.set_xlim(left=max(0.0, float(unique_distances.min()) - 0.05), right=float(unique_distances.max()) + 0.05)

    if stage == "init":
        if sigma_prior is None:
            raise KeyError("init stage profile must contain 'sigma_prior'.")
        ax.text(
            0.03,
            0.97,
            rf"exploration parameter: $\sigma_{{prior}}={float(sigma_prior):.3f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", alpha=0.92),
        )


def plot_obs_sigma_profiles(
    profiles: list[dict[str, Any]],
    output_path: str | Path,
    title: str,
    trim_largest: int = 3,
) -> Path:
    if not profiles:
        raise ValueError("profiles must be non-empty.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    n_profiles = len(profiles)
    fig, axes = plt.subplots(
        1,
        n_profiles,
        figsize=(7.6 * n_profiles, 5.2),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, profile in zip(axes[0], profiles, strict=True):
        _plot_obs_sigma_profile_on_axis(ax, profile, title, trim_largest)

    if n_profiles > 1:
        fig.suptitle(title, fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _stages_for_update_mode(update_mode: str) -> tuple[str, ...]:
    if update_mode == "single":
        return ("explore",)
    if update_mode in {"init_sigma", "separate"}:
        return ("init", "explore")
    raise ValueError(f"Unknown update_mode {update_mode!r}.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot observation sigma as a function of fixation position and distance."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi",
        help="Comma-separated file prefixes.",
    )
    parser.add_argument(
        "--fixation-node",
        type=int,
        default=3,
        help="Current fixation node in geometry index space. Use 0 for the center point O, or 1..14 for task nodes.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<model_spec>/<prefix>_obs_sigma_fix<node>.png.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="de_lbfgsb",
        help="Optimizer suffix used to resolve fitted result files.",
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
        default="Observation Sigma Profile",
        help="Figure title.",
    )
    parser.add_argument(
        "--trim-largest",
        type=int,
        default=9,
        help="Hide the largest N unique distance values on the x-axis. Defaults to 3.",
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

    for file_prefix in file_prefixes:
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    params_path = _params_path_from_prefix(
                        file_prefix,
                        args.optimizer,
                        args.output_dir,
                        update_mode,
                        normalization,
                        biases,
                    )

                    payload = load_exploration_result(params_path)
                    payload_model_spec = _model_spec_from_payload(payload)
                    effective_update_mode = update_mode
                    effective_normalization = normalization
                    effective_biases = biases
                    if payload_model_spec is not None:
                        effective_update_mode = str(payload_model_spec["update_mode"])
                        effective_normalization = str(payload_model_spec["normalization"])
                        enabled_biases = tuple(payload_model_spec["enabled_biases"])
                        effective_biases = ",".join(enabled_biases) if enabled_biases else "none"

                    stages = _stages_for_update_mode(effective_update_mode)
                    profiles = [
                        compute_obs_sigma_profile(
                            payload=payload,
                            fixation_node=args.fixation_node,
                            stage=stage,
                            l=1.0,
                        )
                        for stage in stages
                    ]

                    fixation_label = "O" if args.fixation_node == 0 else str(args.fixation_node)
                    if args.output_path is None:
                        output_path = _figure_dir(
                            FIGS_DIR,
                            effective_update_mode,
                            effective_normalization,
                            effective_biases,
                        ) / f"{file_prefix}_{str(args.optimizer).lower()}_obs_sigma_fix{fixation_label}.png"
                    else:
                        output_path = args.output_path

                    saved_path = plot_obs_sigma_profiles(
                        profiles,
                        output_path,
                        args.title,
                        trim_largest=args.trim_largest,
                    )
                    print(f"Params file: {params_path}")
                    print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
