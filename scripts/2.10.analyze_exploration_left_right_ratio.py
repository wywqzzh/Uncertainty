from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LEFT_NODES = frozenset((1, 3, 4, 7, 8, 9, 10))
RIGHT_NODES = frozenset((2, 5, 6, 11, 12, 13, 14))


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
    raise FileNotFoundError(f"Could not find clean data file: {candidate}")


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
        if "trial_error" not in df.columns:
            raise ValueError("trial_filter='correct_only' requires 'trial_error' column.")
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}.")

    return filtered.reset_index(drop=True)


def analyze_left_right_fixation_ratio(
    df: pd.DataFrame,
    trial_filter: str = "all",
) -> dict[str, Any]:
    filtered = _filter_dataframe(df, trial_filter)

    left_count = 0
    right_count = 0
    total_fixations = 0

    for fixation_seq in filtered["fixation_seq"]:
        if not isinstance(fixation_seq, (list, tuple)):
            raise TypeError(f"fixation_seq must be a list/tuple, got {type(fixation_seq).__name__}.")
        for node in fixation_seq:
            node_int = int(node)
            total_fixations += 1
            if node_int in LEFT_NODES:
                left_count += 1
            elif node_int in RIGHT_NODES:
                right_count += 1
            else:
                raise ValueError(f"Fixation node {node_int} is outside the expected node set 1..14.")

    if total_fixations <= 0:
        raise ValueError("No fixation data found after filtering.")

    return {
        "n_trials": int(len(filtered)),
        "n_fixations": int(total_fixations),
        "left_count": int(left_count),
        "right_count": int(right_count),
        "left_proportion": float(left_count / total_fixations),
        "right_proportion": float(right_count / total_fixations),
        "left_right_ratio": float(left_count / right_count) if right_count > 0 else float("inf"),
        "trial_filter": trial_filter,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze the proportion of left-side vs right-side exploration fixations."
    )
    parser.add_argument(
        "--file-prefix",
        type=str,
        default="Xixi",
        help="Original file prefix, e.g. eyeMovement_Xixi_5sessions.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to *_clean.joblib. If omitted, the script resolves it from --file-prefix.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Whether to analyze all trials or only correct trials.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    data_path = args.data_path if args.data_path is not None else _data_path_from_prefix(args.file_prefix)
    df = load_trial_dataframe(data_path)
    metrics = analyze_left_right_fixation_ratio(df, trial_filter=args.trial_filter)

    print(f"Data file: {Path(data_path).resolve()}")
    print(f"Trial filter: {metrics['trial_filter']}")
    print(f"Trials used: {metrics['n_trials']}")
    print(f"Fixations used: {metrics['n_fixations']}")
    print(f"Left count: {metrics['left_count']}")
    print(f"Right count: {metrics['right_count']}")
    print(f"Left proportion: {metrics['left_proportion']:.6f}")
    print(f"Right proportion: {metrics['right_proportion']:.6f}")
    print(f"Left/Right ratio: {metrics['left_right_ratio']:.6f}")


if __name__ == "__main__":
    main()
