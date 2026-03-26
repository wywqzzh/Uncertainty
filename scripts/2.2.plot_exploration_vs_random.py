from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _resolve_default_params_path() -> Path:
    candidates = sorted(
        (PROJECT_ROOT / "outputs").rglob("*_exploration_params.joblib"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            "No *_exploration_params.joblib file was found under outputs/."
        )
    return candidates[0]


def _params_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    for prefix in (normalized_prefix, f"{normalized_prefix}_clean"):
        candidate = PROJECT_ROOT / "outputs" / "subject_fit" / f"{prefix}_exploration_params.joblib"
        if candidate.exists():
            return candidate

    matches = sorted(
        (PROJECT_ROOT / "outputs").rglob(f"{normalized_prefix}*_exploration_params.joblib"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find exploration result file for prefix {file_prefix!r} under outputs/."
    )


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

    required_keys = {"ll", "metadata"}
    missing = required_keys.difference(payload.keys())
    if missing:
        raise ValueError(f"Exploration result file is missing keys: {sorted(missing)}")

    metadata = payload["metadata"]
    if not isinstance(metadata, dict):
        raise TypeError("payload['metadata'] must be a dict.")
    if "n_fixations" not in metadata:
        raise ValueError("payload['metadata'] must contain 'n_fixations'.")
    return payload


def compute_exploration_comparison_metrics(payload: dict[str, Any]) -> dict[str, float]:
    total_ll = float(payload["ll"])
    n_fixations = int(payload["metadata"]["n_fixations"])
    if n_fixations <= 0:
        raise ValueError(f"n_fixations must be positive, got {n_fixations}.")

    model_mean_ll = total_ll / float(n_fixations)
    model_mean_nll = -model_mean_ll
    model_geom_prob = math.exp(model_mean_ll)

    random_prob = 1.0 / 14.0
    random_mean_ll = math.log(random_prob)
    random_mean_nll = -random_mean_ll

    return {
        "total_ll": total_ll,
        "n_fixations": float(n_fixations),
        "model_mean_ll_per_fixation": model_mean_ll,
        "model_mean_nll_per_fixation": model_mean_nll,
        "model_geom_mean_prob": model_geom_prob,
        "random_mean_ll_per_fixation": random_mean_ll,
        "random_mean_nll_per_fixation": random_mean_nll,
        "random_prob": random_prob,
    }


def plot_exploration_vs_random(
    metrics: dict[str, float],
    output_path: str | Path,
    title: str,
) -> Path:
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    labels = ["Random baseline", "Current model"]
    mean_nll = [
        metrics["random_mean_nll_per_fixation"],
        metrics["model_mean_nll_per_fixation"],
    ]
    geom_probs = [
        metrics["random_prob"],
        metrics["model_geom_mean_prob"],
    ]
    colors = ["#b0b7c3", "#1f77b4"]

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    bars = ax.bar(labels, mean_nll, color=colors, width=0.58)

    ax.set_ylabel("Mean NLL per fixation")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax.set_axisbelow(True)

    for bar, nll_value, prob_value in zip(bars, mean_nll, geom_probs, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.03,
            f"NLL={nll_value:.3f}\nP={prob_value * 100:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    footer = (
        f"Model total LL = {metrics['total_ll']:.3f}    "
        f"Total fixations = {int(metrics['n_fixations'])}"
    )
    fig.text(0.5, 0.02, footer, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot exploration model performance against a random baseline."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="explorationEyeTrackDemo_yy250402",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402.",
    )
    parser.add_argument(
        "--params-path",
        type=Path,
        default=None,
        help="Path to *_exploration_params.joblib. If omitted, the script uses --file-prefix or the newest matching file under outputs/.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_vs_random.png.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Exploration Model vs Random Baseline",
        help="Figure title.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.params_path is not None:
        params_path = args.params_path
        file_prefix = _infer_prefix_from_params_path(params_path)
    elif args.file_prefix is not None:
        file_prefix = _normalize_pipeline_prefix(args.file_prefix)
        params_path = _params_path_from_prefix(file_prefix)
    else:
        params_path = _resolve_default_params_path()
        file_prefix = _infer_prefix_from_params_path(params_path)

    payload = load_exploration_result(params_path)
    metrics = compute_exploration_comparison_metrics(payload)

    if args.output_path is None:
        output_path = FIGS_DIR / f"{file_prefix}_vs_random.png"
    else:
        output_path = args.output_path

    saved_path = plot_exploration_vs_random(metrics, output_path, args.title)

    print(f"Params file: {params_path}")
    print(f"Saved figure: {saved_path}")
    print(f"Model total LL: {metrics['total_ll']:.6f}")
    print(f"Model mean NLL per fixation: {metrics['model_mean_nll_per_fixation']:.6f}")
    print(f"Model geometric mean P(true next fixation): {metrics['model_geom_mean_prob'] * 100:.2f}%")
    print(f"Random mean NLL per fixation: {metrics['random_mean_nll_per_fixation']:.6f}")
    print(f"Random P(true next fixation): {metrics['random_prob'] * 100:.2f}%")


if __name__ == "__main__":
    main()
