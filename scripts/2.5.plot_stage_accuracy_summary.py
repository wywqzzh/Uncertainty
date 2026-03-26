from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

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


EXPLORE_SCRIPT = _load_script_module(
    "2.3.plot_exploration_accuracy.py",
    "plot_exploration_accuracy",
)
CHOICE_SCRIPT = _load_script_module(
    "2.4.plot_choice_accuracy.py",
    "plot_choice_accuracy",
)


def plot_stage_accuracy_summary(
    exploration_metrics: dict,
    choice_metrics: dict,
    output_path: str | Path,
    title: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    step_index = np.asarray(exploration_metrics["step_index"], dtype=np.int64)
    step_accuracy = np.asarray(exploration_metrics["accuracy"], dtype=np.float64)
    random_explore = float(exploration_metrics["random_accuracy"])
    overall_explore = float(exploration_metrics["overall_accuracy"])

    choice_accuracy = float(choice_metrics["overall_accuracy"])
    random_choice = float(choice_metrics["random_accuracy"])
    choice_labels = ["Random", "Model"]
    choice_values = [random_choice, choice_accuracy]

    fig = plt.figure(figsize=(11.2, 4.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0])
    ax_explore = fig.add_subplot(gs[0, 0])
    ax_choice = fig.add_subplot(gs[0, 1])

    ax_explore.plot(
        step_index,
        step_accuracy,
        color="#1f77b4",
        marker="o",
        linewidth=2.0,
        label="Model",
    )
    ax_explore.axhline(
        random_explore,
        color="#8a8f98",
        linestyle="--",
        linewidth=1.5,
        label="Random (1/14)",
    )
    ax_explore.set_xlabel("Exploration fixation step")
    ax_explore.set_ylabel("Accuracy")
    ax_explore.set_title("Exploration")
    ax_explore.spines["top"].set_visible(False)
    ax_explore.spines["right"].set_visible(False)
    ax_explore.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_explore.set_axisbelow(True)
    ax_explore.legend(frameon=False, loc="upper right")
    ax_explore.text(
        0.02,
        0.97,
        f"Overall = {overall_explore * 100:.2f}%",
        transform=ax_explore.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    bars = ax_choice.bar(choice_labels, choice_values, color=["#b0b7c3", "#ff7f0e"], width=0.6)
    ax_choice.set_ylabel("Accuracy")
    ax_choice.set_ylim(0.0, max(0.2, max(choice_values) * 1.25))
    ax_choice.set_title("Choice")
    ax_choice.spines["top"].set_visible(False)
    ax_choice.spines["right"].set_visible(False)
    ax_choice.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_choice.set_axisbelow(True)
    for bar, value in zip(bars, choice_values, strict=True):
        ax_choice.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{value * 100:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot exploration and choice accuracy in a single summary figure."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="eyeMovement_Yaya_20sessions",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_stage_accuracy_summary.png.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Model Accuracy Summary",
        help="Figure title.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    file_prefix = EXPLORE_SCRIPT._normalize_pipeline_prefix(args.file_prefix)
    data_path = EXPLORE_SCRIPT._data_path_from_prefix(file_prefix)
    belief_path = EXPLORE_SCRIPT._belief_path_from_prefix(file_prefix)
    choice_path = CHOICE_SCRIPT._choice_params_path_from_prefix(file_prefix)

    df = EXPLORE_SCRIPT.load_trial_dataframe(data_path)
    belief_payload = EXPLORE_SCRIPT.load_belief_payload(belief_path)
    exploration_metrics = EXPLORE_SCRIPT.compute_stepwise_top1_accuracy(belief_payload, df)

    choice_payload = CHOICE_SCRIPT.load_choice_payload(choice_path)
    choice_metrics = CHOICE_SCRIPT.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)

    output_path = (
        args.output_path
        if args.output_path is not None
        else FIGS_DIR / f"{file_prefix}_stage_accuracy_summary.png"
    )
    saved_path = plot_stage_accuracy_summary(exploration_metrics, choice_metrics, output_path, args.title)

    print(f"Data file: {data_path}")
    print(f"Belief file: {belief_path}")
    print(f"Choice file: {choice_path}")
    print(f"Saved figure: {saved_path}")
    print(f"Exploration overall accuracy: {exploration_metrics['overall_accuracy'] * 100:.2f}%")
    print(f"Choice accuracy: {choice_metrics['overall_accuracy'] * 100:.2f}%")


if __name__ == "__main__":
    main()
