from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGS_DIR = PROJECT_ROOT / "scripts" / "figs"
_PATH_COUNT = 8
_LEGAL_PATHS = (
    (1, 3, 7),
    (1, 3, 8),
    (1, 4, 9),
    (1, 4, 10),
    (2, 5, 11),
    (2, 5, 12),
    (2, 6, 13),
    (2, 6, 14),
)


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


def _choice_params_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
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


def _belief_path_from_prefix(file_prefix: str) -> Path:
    normalized_prefix = _normalize_pipeline_prefix(file_prefix)
    candidate = PROJECT_ROOT / "outputs" / "subject_fit" / f"{normalized_prefix}_exploration_belief.joblib"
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


def load_choice_payload(choice_path: str | Path) -> dict[str, Any]:
    path = Path(choice_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find choice result file: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(f"Choice result file must contain a dict, got {type(payload).__name__}.")
    required_keys = {"params", "metadata"}
    missing = required_keys.difference(payload.keys())
    if missing:
        raise ValueError(f"Choice result file is missing keys: {sorted(missing)}")
    return payload


def load_belief_payload(belief_path: str | Path) -> dict[str, Any]:
    path = Path(belief_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find exploration belief file: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Exploration belief file must contain a dict, got {type(payload).__name__}."
        )
    required_keys = {"final_beliefs", "trial_ids", "metadata"}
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
    if "chosen_path" not in df.columns:
        raise ValueError("Clean dataset DataFrame must contain 'chosen_path'.")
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


def _choice_prob(mu_path: np.ndarray, sigma_path: np.ndarray, beta_choice_v: float, beta_choice_u: float) -> np.ndarray:
    logits = beta_choice_v * np.asarray(mu_path, dtype=np.float64) + beta_choice_u * np.asarray(
        sigma_path,
        dtype=np.float64,
    )
    logits = logits - np.max(logits)
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits)


def compute_choice_accuracy_metrics(
    choice_payload: dict[str, Any],
    belief_payload: dict[str, Any],
    df: pd.DataFrame,
) -> dict[str, float]:
    final_beliefs = belief_payload["final_beliefs"]
    trial_ids = belief_payload["trial_ids"]
    if len(final_beliefs) != len(trial_ids):
        raise ValueError("final_beliefs and trial_ids must have the same length.")

    metadata = belief_payload.get("metadata", {})
    trial_filter = str(metadata.get("trial_filter", "all"))
    trial_id_column = str(metadata.get("trial_id_column", "trial_uid"))
    filtered_df = _filter_dataframe(_ensure_trial_uid_column(df), trial_filter)

    if len(filtered_df) != len(final_beliefs):
        raise ValueError(
            "Filtered clean dataset length does not match final belief count: "
            f"{len(filtered_df)} vs {len(final_beliefs)}."
        )

    params = choice_payload["params"]
    beta_choice_v = float(params["beta_choice_v"])
    beta_choice_u = float(params["beta_choice_u"])
    path_to_index = {path: idx for idx, path in enumerate(_LEGAL_PATHS)}

    if trial_id_column == "trial_uid":
        trial_lookup = filtered_df.set_index("trial_uid", drop=False)
        rows = []
        for trial_id in trial_ids:
            if int(trial_id) not in trial_lookup.index:
                raise KeyError(f"Trial uid {trial_id} was not found in the filtered clean dataset.")
            rows.append(trial_lookup.loc[int(trial_id)])
    else:
        rows = [row for row in filtered_df.itertuples(index=False)]

    correct = 0
    total = 0
    for row, final_belief in zip(rows, final_beliefs, strict=True):
        chosen_path = tuple(int(node) for node in (row["chosen_path"] if isinstance(row, pd.Series) else row.chosen_path))
        if chosen_path not in path_to_index:
            raise ValueError(f"chosen_path {chosen_path} is not a legal path.")
        chosen_idx = path_to_index[chosen_path]
        probs = _choice_prob(
            np.asarray(final_belief["mu_path"], dtype=np.float64),
            np.asarray(final_belief["sigma_path"], dtype=np.float64),
            beta_choice_v,
            beta_choice_u,
        )
        pred_idx = int(np.argmax(probs))
        total += 1
        if pred_idx == chosen_idx:
            correct += 1

    if total <= 0:
        raise ValueError("No trials were available for choice accuracy computation.")

    return {
        "overall_accuracy": float(correct / total),
        "overall_correct": float(correct),
        "overall_total": float(total),
        "random_accuracy": 1.0 / float(_PATH_COUNT),
    }


def plot_choice_accuracy(metrics: dict[str, float], output_path: str | Path, title: str) -> Path:
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    labels = ["Random baseline", "Current model"]
    accuracy = [metrics["random_accuracy"], metrics["overall_accuracy"]]
    colors = ["#b0b7c3", "#1f77b4"]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    bars = ax.bar(labels, accuracy, color=colors, width=0.58)

    ax.set_ylabel("Choice accuracy")
    ax.set_ylim(0.0, max(0.2, max(accuracy) * 1.25))
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.35)
    ax.set_axisbelow(True)

    for bar, acc_value in zip(bars, accuracy, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.01,
            f"{acc_value * 100:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    footer = (
        f"Correct = {int(metrics['overall_correct'])} / {int(metrics['overall_total'])}"
    )
    fig.text(0.5, 0.02, footer, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot choice-stage accuracy against a random baseline.")
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="explorationEyeTrackDemo_yy250402",
        help="Original file prefix, e.g. eyeMovement_Yaya_20sessions or explorationEyeTrackDemo_yy250402.",
    )
    parser.add_argument(
        "--choice-path",
        type=Path,
        default=None,
        help="Optional direct path to *_choice_params.joblib.",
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
        help="Where to save the PNG figure. Defaults to scripts/figs/<prefix>_choice_accuracy.png.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Choice Accuracy vs Random Baseline",
        help="Figure title.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    file_prefix = _normalize_pipeline_prefix(args.file_prefix)
    choice_path = args.choice_path or _choice_params_path_from_prefix(file_prefix)
    belief_path = args.belief_path or _belief_path_from_prefix(file_prefix)
    data_path = args.data_path or _data_path_from_prefix(file_prefix)
    output_path = (
        args.output_path
        if args.output_path is not None
        else FIGS_DIR / f"{file_prefix}_choice_accuracy.png"
    )

    choice_payload = load_choice_payload(choice_path)
    belief_payload = load_belief_payload(belief_path)
    df = load_trial_dataframe(data_path)
    metrics = compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    saved_path = plot_choice_accuracy(metrics, output_path, args.title)

    print(f"Choice file: {choice_path}")
    print(f"Belief file: {belief_path}")
    print(f"Data file: {data_path}")
    print(f"Saved figure: {saved_path}")
    print(f"Choice accuracy: {metrics['overall_accuracy'] * 100:.2f}%")
    print(f"Random baseline accuracy: {metrics['random_accuracy'] * 100:.2f}%")
    print(f"Correct trials: {int(metrics['overall_correct'])} / {int(metrics['overall_total'])}")


if __name__ == "__main__":
    main()
