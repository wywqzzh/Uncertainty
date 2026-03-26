from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
_NODE_COUNT = 14


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = file_prefix
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    return normalized


def _data_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = PROJECT_ROOT / "data" / f"{normalized_prefix}_clean.joblib"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file for prefix {file_prefix!r}.")


def _belief_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    for prefix in (normalized_prefix, f"{normalized_prefix}_clean"):
        candidate = PROJECT_ROOT / "outputs" / "subject_fit" / f"{prefix}_exploration_belief.joblib"
        if candidate.exists():
            return candidate

    matches = sorted(
        (PROJECT_ROOT / "outputs").rglob(f"{normalized_prefix}*_exploration_belief.joblib"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find exploration belief file for prefix {file_prefix!r} under outputs/."
    )


def load_belief_payload(belief_path: str | Path) -> dict[str, Any]:
    path = Path(belief_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration belief file: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration belief file must contain a dict, got {type(payload).__name__}."
        )

    required_keys = {"belief_trajs", "trial_ids"}
    missing = required_keys.difference(payload.keys())
    if missing:
        raise ValueError(f"Exploration belief file is missing keys: {sorted(missing)}")
    return payload


def load_trial_dataframe(data_path: str | Path) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find clean dataset file: {path}")

    df = joblib.load(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Clean dataset file must contain a DataFrame, got {type(df).__name__}.")
    if "fixation_seq" not in df.columns:
        raise ValueError("Clean dataset DataFrame must contain 'fixation_seq'.")
    return df


def _filter_dataframe(df: pd.DataFrame, trial_filter: str) -> pd.DataFrame:
    if trial_filter == "all":
        filtered = df.copy()
    elif trial_filter == "correct_only":
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(
            f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}."
        )
    return filtered.reset_index(drop=True)


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        if df["trial_uid"].isna().any():
            raise ValueError("Column 'trial_uid' contains missing values.")
        if df["trial_uid"].duplicated().any():
            raise ValueError("Column 'trial_uid' must be unique.")
        return df.copy()

    df_with_uid = df.copy().reset_index(drop=True)
    df_with_uid.insert(0, "trial_uid", np.arange(1, len(df_with_uid) + 1, dtype=np.int64))
    return df_with_uid


def compute_stepwise_top1_accuracy(
    belief_payload: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, Any]:
    belief_trajs = belief_payload["belief_trajs"]
    trial_ids = belief_payload["trial_ids"]
    if len(belief_trajs) != len(trial_ids):
        raise ValueError("belief_trajs and trial_ids must have the same length.")
    metadata = belief_payload.get("metadata", {})
    trial_filter = str(metadata.get("trial_filter", "all"))
    trial_id_column = str(metadata.get("trial_id_column", ""))
    filtered_df = _filter_dataframe(_ensure_trial_uid_column(df), trial_filter)
    if len(filtered_df) != len(belief_trajs):
        raise ValueError(
            "Filtered clean dataset length does not match belief trajectory count: "
            f"{len(filtered_df)} vs {len(belief_trajs)}."
        )

    correct_counts: list[int] = []
    total_counts: list[int] = []

    if trial_id_column == "trial_uid":
        trial_lookup = filtered_df.set_index("trial_uid", drop=False)
        row_iter = []
        for trial_id in trial_ids:
            if int(trial_id) not in trial_lookup.index:
                raise KeyError(f"Trial uid {trial_id} was not found in the filtered clean dataset.")
            row_iter.append(trial_lookup.loc[int(trial_id)])
    else:
        row_iter = [row for row in filtered_df.itertuples(index=False)]

    for row, trial_id, belief_traj in zip(row_iter, trial_ids, belief_trajs, strict=True):
        fixation_seq = row["fixation_seq"] if isinstance(row, pd.Series) else row.fixation_seq
        fix_prob_seq = belief_traj["fix_prob_seq"]

        if len(fix_prob_seq) not in (max(0, len(fixation_seq) - 1), len(fixation_seq)):
            raise ValueError(
                f"Trial {trial_id} has inconsistent lengths: "
                f"len(fix_prob_seq)={len(fix_prob_seq)} vs len(fixation_seq)={len(fixation_seq)}."
            )

        if len(fix_prob_seq) == len(fixation_seq):
            true_next_fixations = fixation_seq
        else:
            true_next_fixations = fixation_seq[1:]

        for step_idx, (probs, true_next_node) in enumerate(
            zip(fix_prob_seq, true_next_fixations, strict=True)
        ):
            if step_idx >= len(total_counts):
                total_counts.append(0)
                correct_counts.append(0)

            probs_array = np.asarray(probs, dtype=np.float64)
            if probs_array.shape != (_NODE_COUNT,):
                raise ValueError(
                    f"Trial {trial_id} step {step_idx} probability shape must be (14,), "
                    f"got {probs_array.shape}."
                )

            predicted_node = int(np.argmax(probs_array)) + 1
            true_next_node = int(true_next_node)

            total_counts[step_idx] += 1
            if predicted_node == true_next_node:
                correct_counts[step_idx] += 1

    total_counts_array = np.asarray(total_counts, dtype=np.int64)
    correct_counts_array = np.asarray(correct_counts, dtype=np.int64)
    if total_counts_array.size == 0:
        raise ValueError("No exploration prediction steps were found in the belief payload.")

    accuracy = correct_counts_array / total_counts_array
    overall_correct = int(correct_counts_array.sum())
    overall_total = int(total_counts_array.sum())

    return {
        "step_index": np.arange(1, total_counts_array.size + 1, dtype=np.int64),
        "accuracy": accuracy,
        "correct_counts": correct_counts_array,
        "total_counts": total_counts_array,
        "overall_accuracy": float(overall_correct / overall_total),
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "random_accuracy": 1.0 / float(_NODE_COUNT),
    }


def plot_stepwise_accuracy(
    metrics: dict[str, Any],
    output_path: str | Path,
    title: str,
) -> Path:
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    step_index = np.asarray(metrics["step_index"], dtype=np.int64)
    accuracy = np.asarray(metrics["accuracy"], dtype=np.float64)
    total_counts = np.asarray(metrics["total_counts"], dtype=np.int64)
    random_accuracy = float(metrics["random_accuracy"])
    overall_accuracy = float(metrics["overall_accuracy"])

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(8.2, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [3.0, 1.3]},
    )

    ax_top.plot(
        step_index,
        accuracy,
        color="#1f77b4",
        marker="o",
        linewidth=2.0,
        label="Model top-1 accuracy",
    )
    ax_top.axhline(
        random_accuracy,
        color="#8a8f98",
        linestyle="--",
        linewidth=1.5,
        label="Random baseline (1/14)",
    )
    ax_top.set_ylabel("Top-1 accuracy")
    ax_top.set_title(title)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax_top.set_axisbelow(True)
    ax_top.legend(frameon=False, loc="upper right")
    ax_top.text(
        0.02,
        0.97,
        (
            f"Overall accuracy = {overall_accuracy * 100:.2f}%\n"
            f"Random = {random_accuracy * 100:.2f}%"
        ),
        transform=ax_top.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    ax_bottom.bar(step_index, total_counts, color="#b0b7c3", width=0.72)
    ax_bottom.set_xlabel("Exploration fixation step")
    ax_bottom.set_ylabel("Valid trials")
    ax_bottom.spines["top"].set_visible(False)
    ax_bottom.spines["right"].set_visible(False)
    ax_bottom.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.25)
    ax_bottom.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot stepwise exploration top-1 accuracy from saved belief trajectories."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="eyeMovement_Yaya_20sessions",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402.",
    )
    parser.add_argument(
        "--belief-path",
        type=Path,
        default=None,
        help="Optional direct path to *_exploration_belief.joblib.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional direct path to *_clean.joblib.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_exploration_accuracy.png.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Exploration Top-1 Accuracy by Fixation Step",
        help="Figure title.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    file_prefix = _normalize_pipeline_prefix(args.file_prefix)
    belief_path = args.belief_path or _belief_path_from_prefix(file_prefix)
    data_path = args.data_path or _data_path_from_prefix(file_prefix)
    output_path = (
        args.output_path
        if args.output_path is not None
        else FIGS_DIR / f"{file_prefix}_exploration_accuracy.png"
    )

    belief_payload = load_belief_payload(belief_path)
    df = load_trial_dataframe(data_path)
    metrics = compute_stepwise_top1_accuracy(belief_payload, df)
    saved_path = plot_stepwise_accuracy(metrics, output_path, args.title)

    print(f"Belief file: {belief_path}")
    print(f"Data file: {data_path}")
    print(f"Saved figure: {saved_path}")
    print(f"Overall top-1 accuracy: {metrics['overall_accuracy'] * 100:.2f}%")
    print(f"Random baseline accuracy: {metrics['random_accuracy'] * 100:.2f}%")
    print(f"Total prediction steps: {metrics['overall_total']}")


if __name__ == "__main__":
    main()
