from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
EXPLORE_COLOR = "#1f77b4"
CHOICE_COLOR = "#ff7f0e"
BASELINE_COLOR = "#8a8f98"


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
PARAM_SCRIPT = _load_script_module(
    "2.6.plot_behavioral_params.py",
    "plot_behavioral_params",
)


def _format_param_label(name: str) -> str:
    label_map = {
        "beta_u": r"$\beta_u^{explore}$",
        "beta_choice_u": r"$\beta_u^{choice}$",
        "beta_v": r"$\beta_v^{explore}$",
        "beta_choice_v": r"$\beta_v^{choice}$",
        "beta_class1": r"$\beta_{class1}$",
        "beta_class2": r"$\beta_{class2}$",
        "beta_class3": r"$\beta_{class3}$",
        "beta_side": r"$\beta_{left}$",
        "beta_d": r"$\beta_d$",
    }
    return label_map.get(name, f"${name}$")


def _ordered_behavioral_params(behavioral_params: dict[str, list[tuple[str, float]]]) -> list[tuple[str, float, str]]:
    exploration_dict = dict(behavioral_params["exploration"])
    choice_dict = dict(behavioral_params["choice"])
    ordered_names = [
        "beta_u",
        "beta_choice_u",
        "beta_v",
        "beta_choice_v",
        "beta_class1",
        "beta_class2",
        "beta_class3",
        "beta_side",
        "beta_d",
    ]
    ordered: list[tuple[str, float, str]] = []
    for name in ordered_names:
        if name in exploration_dict:
            ordered.append((name, float(exploration_dict[name]), "exploration"))
        elif name in choice_dict:
            ordered.append((name, float(choice_dict[name]), "choice"))
    return ordered


def plot_model_summary(
    exploration_metrics: dict,
    choice_metrics: dict,
    behavioral_params: dict[str, list[tuple[str, float]]],
    output_path: str | Path,
    title: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    ordered_params = _ordered_behavioral_params(behavioral_params)
    param_names = [_format_param_label(name) for name, _, _ in ordered_params]
    param_values = np.array([value for _, value, _ in ordered_params], dtype=np.float64)
    param_stage = [stage for _, _, stage in ordered_params]
    param_colors = [EXPLORE_COLOR if stage == "exploration" else CHOICE_COLOR for stage in param_stage]

    step_index = np.asarray(exploration_metrics["step_index"], dtype=np.int64)
    step_accuracy = np.asarray(exploration_metrics["accuracy"], dtype=np.float64)
    random_explore = float(exploration_metrics["random_accuracy"])
    overall_explore = float(exploration_metrics["overall_accuracy"])

    choice_accuracy = float(choice_metrics["overall_accuracy"])
    random_choice = float(choice_metrics["random_accuracy"])

    fig = plt.figure(figsize=(13.0, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.15, 1.35],
        height_ratios=[1.0, 1.0],
        wspace=0.3,
        hspace=0.28,
    )
    ax_explore = fig.add_subplot(gs[0, 0])
    ax_choice = fig.add_subplot(gs[1, 0])
    ax_params = fig.add_subplot(gs[:, 1])

    ax_explore.plot(
        step_index,
        step_accuracy,
        color=EXPLORE_COLOR,
        marker="o",
        linewidth=2.0,
        label="Model",
    )
    ax_explore.axhline(
        random_explore,
        color=BASELINE_COLOR,
        linestyle="--",
        linewidth=1.4,
        label="Random (1/14)",
    )
    ax_explore.set_title("Exploration Accuracy")
    ax_explore.set_xlabel("Fixation step")
    ax_explore.set_ylabel("Accuracy")
    ax_explore.spines["top"].set_visible(False)
    ax_explore.spines["right"].set_visible(False)
    ax_explore.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_explore.set_axisbelow(True)
    ax_explore.legend(frameon=False, loc="upper right")
    ax_explore.text(
        0.02,
        0.96,
        f"Overall = {overall_explore * 100:.2f}%",
        transform=ax_explore.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    bars = ax_choice.bar(
        ["Random", "Model"],
        [random_choice, choice_accuracy],
        color=[BASELINE_COLOR, CHOICE_COLOR],
        width=0.6,
    )
    ax_choice.set_title("Choice Accuracy")
    ax_choice.set_ylabel("Accuracy")
    ax_choice.set_ylim(0.0, max(0.2, choice_accuracy * 1.25))
    ax_choice.spines["top"].set_visible(False)
    ax_choice.spines["right"].set_visible(False)
    ax_choice.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_choice.set_axisbelow(True)
    for bar, value in zip(bars, [random_choice, choice_accuracy], strict=True):
        ax_choice.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{value * 100:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    y_pos = np.arange(len(param_names))
    ax_params.axvline(0.0, color=BASELINE_COLOR, linestyle="--", linewidth=1.2)
    for y_value, x_value, color in zip(y_pos, param_values, param_colors, strict=True):
        ax_params.hlines(y_value, 0.0, x_value, color=color, linewidth=2.2)
        ax_params.scatter(x_value, y_value, color=color, s=55, zorder=3)
        offset = 0.06 if x_value >= 0.0 else -0.06
        ha = "left" if x_value >= 0.0 else "right"
        ax_params.text(
            x_value + offset,
            y_value,
            f"{x_value:.2f}",
            ha=ha,
            va="center",
            fontsize=9,
        )
    ax_params.set_yticks(y_pos, labels=param_names)
    ax_params.invert_yaxis()
    ax_params.set_title("Behavioral Policy Parameters")
    ax_params.set_xlabel("Parameter value")
    ax_params.spines["top"].set_visible(False)
    ax_params.spines["right"].set_visible(False)
    ax_params.grid(axis="x", linestyle="--", linewidth=0.8, alpha=0.3)
    ax_params.set_axisbelow(True)
    ax_params.scatter([], [], color=EXPLORE_COLOR, label="Exploration")
    ax_params.scatter([], [], color=CHOICE_COLOR, label="Choice")
    ax_params.legend(frameon=False, loc="lower right")

    fig.suptitle(title)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot exploration/choice accuracy and key behavioral parameters in one figure."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="explorationEyeTrackDemo_yy250402",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402 or eyeMovement_Xixi_5sessions",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_model_summary.png.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Model Summary",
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
    exploration_path = PARAM_SCRIPT.PLOT_RANDOM_SCRIPT._params_path_from_prefix(file_prefix)

    df = EXPLORE_SCRIPT.load_trial_dataframe(data_path)
    belief_payload = EXPLORE_SCRIPT.load_belief_payload(belief_path)
    exploration_metrics = EXPLORE_SCRIPT.compute_stepwise_top1_accuracy(belief_payload, df)

    choice_payload = CHOICE_SCRIPT.load_choice_payload(choice_path)
    choice_metrics = CHOICE_SCRIPT.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)

    exploration_params_payload = PARAM_SCRIPT._load_params_payload(exploration_path, "exploration")
    choice_params_payload = PARAM_SCRIPT._load_params_payload(choice_path, "choice")
    behavioral_params = PARAM_SCRIPT.extract_behavioral_params(
        exploration_params_payload,
        choice_params_payload,
    )

    output_path = (
        args.output_path
        if args.output_path is not None
        else FIGS_DIR / f"{file_prefix}_model_summary.png"
    )
    saved_path = plot_model_summary(
        exploration_metrics,
        choice_metrics,
        behavioral_params,
        output_path,
        args.title,
    )

    print(f"Data file: {data_path}")
    print(f"Belief file: {belief_path}")
    print(f"Exploration params file: {exploration_path}")
    print(f"Choice params file: {choice_path}")
    print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
