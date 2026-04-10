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


def _params_path_from_prefix(file_prefix: str, optimizer: str) -> Path:
    candidate = SUBJECT_FIT_DIR / f"{_result_prefix(file_prefix, optimizer)}_exploration_params.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find exploration result file: {candidate}")


def _infer_prefix_from_params_path(params_path: str | Path) -> str:
    stem = Path(params_path).stem
    suffix = "_exploration_params"
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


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
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fixation_node = int(profile["fixation_node"])
    distances = np.asarray(profile["distances"], dtype=np.float64)
    sigma_min = float(profile["sigma_min"])
    alpha_obs = float(profile["alpha_obs"])
    sigma_prior = profile.get("sigma_prior")
    stage = str(profile["stage"])
    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)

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
        f"{title}\n"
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

    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot observation sigma as a function of fixation position and distance."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="eyeMovement_Yaya_20sessions",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402 or eyeMovement_Xixi_5sessions",
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=None,
        help="Path to *_exploration_params.joblib. If omitted, the script resolves it from --file-prefix.",
    )
    parser.add_argument(
        "--fixation-node",
        type=int,
        default=3,
        help="Current fixation node in geometry index space. Use 0 for the center point O, or 1..14 for task nodes.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=("init", "explore"),
        default="init",
        help="Which update stage to visualize.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_obs_sigma_<stage>_fix<node>.png.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="de_lbfgsb",
        help="Optimizer suffix used to resolve fitted result files.",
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
        default=5,
        help="Hide the largest N unique distance values on the x-axis. Defaults to 3.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.params_path is not None:
        params_path = args.params_path
        file_prefix = _infer_prefix_from_params_path(params_path)
    else:
        file_prefix = _normalize_pipeline_prefix(args.file_prefix)
        params_path = _params_path_from_prefix(file_prefix, args.optimizer)

    payload = load_exploration_result(params_path)
    profile = compute_obs_sigma_profile(
        payload=payload,
        fixation_node=args.fixation_node,
        stage=args.stage,
        l=1.0,
    )

    fixation_label = "O" if args.fixation_node == 0 else str(args.fixation_node)
    if args.output_path is None:
        output_path = FIGS_DIR / (
            f"{file_prefix}_{str(args.optimizer).lower()}_obs_sigma_{args.stage}_fix{fixation_label}.png"
        )
    else:
        output_path = args.output_path

    saved_path = plot_obs_sigma_profile(
        profile,
        output_path,
        args.title,
        trim_largest=args.trim_largest,
    )
    print(f"Params file: {params_path}")
    print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
