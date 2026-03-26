from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"


def _load_script_module(script_name: str, module_name: str):
    script_path = PROJECT_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load script module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLOT_RANDOM_SCRIPT = _load_script_module(
    "2.2.plot_exploration_vs_random.py",
    "plot_exploration_vs_random",
)


def _choice_params_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = PLOT_RANDOM_SCRIPT._normalize_pipeline_prefix(file_prefix)
    candidate = PROJECT_ROOT / "outputs" / "subject_fit" / f"{normalized_prefix}_choice_params.joblib"
    if candidate.exists():
        return candidate

    matches = sorted(
        (PROJECT_ROOT / "outputs").rglob(f"{normalized_prefix}*_choice_params.joblib"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find choice result file for prefix {file_prefix!r} under outputs/."
    )


def _load_params_payload(path: str | Path, required_stage: str) -> dict[str, Any]:
    payload = joblib.load(Path(path))
    if not isinstance(payload, dict):
        raise TypeError(f"Parameter file must contain a dict, got {type(payload).__name__}.")
    if payload.get("stage") != required_stage:
        raise ValueError(
            f"Expected stage {required_stage!r}, got {payload.get('stage')!r} in {path}."
        )
    params = payload.get("params")
    if not isinstance(params, dict):
        raise ValueError(f"Parameter file {path} does not contain a valid 'params' dict.")
    return payload


def extract_behavioral_params(
    exploration_payload: dict[str, Any],
    choice_payload: dict[str, Any],
) -> dict[str, list[tuple[str, float]]]:
    exploration_params = exploration_payload["params"]
    choice_params = choice_payload["params"]

    return {
        "exploration": [
            ("beta_u", float(exploration_params["beta_u"])),
            ("beta_v", float(exploration_params["beta_v"])),
            ("beta_class1", float(exploration_params["beta_class1"])),
            ("beta_class2", float(exploration_params["beta_class2"])),
            ("beta_class3", float(exploration_params["beta_class3"])),
            ("beta_side", float(exploration_params["beta_side"])),
            ("beta_d", float(exploration_params["beta_d"])),
        ],
        "choice": [
            ("beta_choice_v", float(choice_params["beta_choice_v"])),
            ("beta_choice_u", float(choice_params["beta_choice_u"])),
        ],
    }


def plot_behavioral_params(
    behavioral_params: dict[str, list[tuple[str, float]]],
    output_path: str | Path,
    title: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    exploration_items = behavioral_params["exploration"]
    choice_items = behavioral_params["choice"]

    fig, (ax_explore, ax_choice) = plt.subplots(
        1,
        2,
        figsize=(11.0, 5.4),
        gridspec_kw={"width_ratios": [1.8, 1.0]},
    )

    explore_names = [name for name, _ in exploration_items]
    explore_values = np.array([value for _, value in exploration_items], dtype=np.float64)
    explore_y = np.arange(len(explore_names))
    ax_explore.axvline(0.0, color="#8a8f98", linestyle="--", linewidth=1.2)
    ax_explore.hlines(explore_y, 0.0, explore_values, color="#1f77b4", linewidth=2.0)
    ax_explore.scatter(explore_values, explore_y, color="#1f77b4", s=50, zorder=3)
    ax_explore.set_yticks(explore_y, labels=explore_names)
    ax_explore.invert_yaxis()
    ax_explore.set_xlabel("Parameter value")
    ax_explore.set_title("Exploration")
    ax_explore.spines["top"].set_visible(False)
    ax_explore.spines["right"].set_visible(False)
    ax_explore.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_explore.set_axisbelow(True)

    choice_names = [name for name, _ in choice_items]
    choice_values = np.array([value for _, value in choice_items], dtype=np.float64)
    choice_y = np.arange(len(choice_names))
    ax_choice.axvline(0.0, color="#8a8f98", linestyle="--", linewidth=1.2)
    ax_choice.hlines(choice_y, 0.0, choice_values, color="#ff7f0e", linewidth=2.0)
    ax_choice.scatter(choice_values, choice_y, color="#ff7f0e", s=55, zorder=3)
    ax_choice.set_yticks(choice_y, labels=choice_names)
    ax_choice.invert_yaxis()
    ax_choice.set_xlabel("Parameter value")
    ax_choice.set_title("Choice")
    ax_choice.spines["top"].set_visible(False)
    ax_choice.spines["right"].set_visible(False)
    ax_choice.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_choice.set_axisbelow(True)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot key behavioral parameters for exploration and choice stages."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="explorationEyeTrackDemo_yy250402",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402.",
    )
    parser.add_argument(
        "--exploration-path",
        type=Path,
        default=None,
        help="Optional direct path to *_exploration_params.joblib.",
    )
    parser.add_argument(
        "--choice-path",
        type=Path,
        default=None,
        help="Optional direct path to *_choice_params.joblib.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_behavioral_params.png.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Behavioral Policy Parameters",
        help="Figure title.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    file_prefix = PLOT_RANDOM_SCRIPT._normalize_pipeline_prefix(args.file_prefix)
    exploration_path = args.exploration_path or PLOT_RANDOM_SCRIPT._params_path_from_prefix(file_prefix)
    choice_path = args.choice_path or _choice_params_path_from_prefix(file_prefix)
    output_path = (
        args.output_path
        if args.output_path is not None
        else FIGS_DIR / f"{file_prefix}_behavioral_params.png"
    )

    exploration_payload = _load_params_payload(exploration_path, "exploration")
    choice_payload = _load_params_payload(choice_path, "choice")
    behavioral_params = extract_behavioral_params(exploration_payload, choice_payload)
    saved_path = plot_behavioral_params(behavioral_params, output_path, args.title)

    print(f"Exploration params file: {exploration_path}")
    print(f"Choice params file: {choice_path}")
    print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
