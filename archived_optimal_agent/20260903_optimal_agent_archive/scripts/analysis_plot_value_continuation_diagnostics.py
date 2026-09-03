# -*- coding: utf-8 -*-
"""Plot value-conditioned next-layer transition diagnostics for real/fitted/optimal data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis.compare_fixation_transition_metrics import (  # noqa: E402
    DEFAULT_DATASETS,
    parse_datasets,
)
from uncertainty.analysis.value_continuation import (  # noqa: E402
    continuation_records_from_trials,
    summarize_value_continuation,
)
from uncertainty.data.trials import ensure_trial_uid_column, filter_dataframe  # noqa: E402
from uncertainty.task import NODE_COUNT  # noqa: E402
from uncertainty.model.primitives import as_float64_vector  # noqa: E402
from uncertainty.plotting.value_continuation import plot_dataset_value_continuation  # noqa: E402
from uncertainty.paths import (  # noqa: E402
    ANALYSIS_FIGURES_DIR,
    FITTED_AGENT_SIMULATION_OUTPUT_DIR,
    OPTIMAL_AGENT_OUTPUT_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
)


DEFAULT_DATA_DIR = PROCESSED_DATA_DIR
DEFAULT_FITTED_SIM_DIR = FITTED_AGENT_SIMULATION_OUTPUT_DIR
DEFAULT_OPTIMAL_SIM_DIR = OPTIMAL_AGENT_OUTPUT_DIR
DEFAULT_OPTIMAL_REPLAY_ROOT = OUTPUTS_DIR / "optimal_agent_value_continuation"
DEFAULT_OUTPUT_DIR = ANALYSIS_FIGURES_DIR / "value_continuation"

OPTIMAL_UTILITY_MODES = (
    "expected_value",
    "prob_best",
    "risk_adjusted",
    "soft_risk_adjusted",
)
OPTIMAL_VERSION_LABELS = {
    "oracle_r": "oracle",
    "sampled_mean_n50": "sampled_mean_n50",
}


def _load_dataframe(path: str | Path, *, required_columns: tuple[str, ...]) -> pd.DataFrame:
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Cannot find DataFrame joblib: {resolved}")
    df = joblib.load(resolved)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{resolved} must contain a pandas DataFrame, got {type(df).__name__}.")
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{resolved} is missing required columns: {missing}")
    return df


def _real_data_path(dataset: str, data_dir: str | Path) -> Path:
    return Path(data_dir) / f"{dataset}_clean.joblib"


def _fitted_data_path(dataset: str, fitted_sim_dir: str | Path) -> Path:
    return Path(fitted_sim_dir) / f"{dataset}_fitted_agent_sim.joblib"


def _optimal_data_path(dataset: str, optimal_sim_dir: str | Path) -> Path:
    return Path(optimal_sim_dir) / f"{dataset}_optimal_agent_results.joblib"


def _parse_csv_tokens(text: str) -> list[str]:
    values = [part.strip() for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("At least one value is required.")
    return values


def _optimal_source_name(utility_mode: str) -> str:
    return f"optimal_{utility_mode}"


def _find_optimal_replay_payload(
    dataset: str,
    *,
    optimal_replay_root: str | Path,
    version: str,
    utility_mode: str,
) -> Path:
    """Find one replay payload for dataset/version/utility.

    ``run_optimal_agent.py`` writes payloads below a config-suffix directory, so
    the diagnostic script searches recursively inside
    ``<root>/<version>/<utility_mode>/``.
    """
    search_root = Path(optimal_replay_root) / version / utility_mode
    if not search_root.exists():
        raise FileNotFoundError(f"Cannot find optimal replay directory: {search_root}")
    matches = sorted(search_root.rglob(f"{dataset}_optimal_agent_results.joblib"))
    if not matches:
        raise FileNotFoundError(
            f"Cannot find {dataset}_optimal_agent_results.joblib under {search_root}"
        )
    if len(matches) > 1:
        formatted = "\n".join(str(path) for path in matches[:10])
        raise ValueError(
            f"Found multiple optimal replay payloads under {search_root}; "
            f"keep one or pass a cleaner replay root. Matches:\n{formatted}"
        )
    return matches[0]


def load_real_trials(
    dataset: str,
    *,
    data_dir: str | Path,
    trial_filter: str,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Load filtered real trials and return trial_uids used for alignment."""
    df = _load_dataframe(
        _real_data_path(dataset, data_dir),
        required_columns=("node_rewards", "fixation_seq"),
    )
    filtered = filter_dataframe(ensure_trial_uid_column(df), trial_filter)
    trials: list[dict[str, Any]] = []
    trial_uids: set[int] = set()
    for row in filtered.itertuples(index=False):
        trial_uid = int(row.trial_uid)
        trial_uids.add(trial_uid)
        trials.append(
            {
                "trial_uid": trial_uid,
                "node_rewards": as_float64_vector(row.node_rewards, NODE_COUNT, "node_rewards"),
                "fixation_seq": [int(node) for node in row.fixation_seq],
            }
        )
    return trials, trial_uids


def load_fitted_trials(
    dataset: str,
    *,
    fitted_sim_dir: str | Path,
    allowed_trial_uids: set[int],
) -> list[dict[str, Any]]:
    """Load fitted-agent simulated trials and align to selected real trial_uids."""
    df = _load_dataframe(
        _fitted_data_path(dataset, fitted_sim_dir),
        required_columns=("trial_uid", "node_rewards", "fixation_seq"),
    )
    selected = df.loc[df["trial_uid"].astype(int).isin(allowed_trial_uids)].copy()
    trials: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        trials.append(
            {
                "trial_uid": int(row.trial_uid),
                "node_rewards": as_float64_vector(row.node_rewards, NODE_COUNT, "node_rewards"),
                "fixation_seq": [int(node) for node in row.fixation_seq],
            }
        )
    return trials


def load_optimal_trials(
    dataset: str,
    *,
    optimal_sim_dir: str | Path,
    allowed_trial_uids: set[int],
) -> list[dict[str, Any]]:
    """Load optimal-agent payload results and align to selected real trial_uids."""
    path = _optimal_data_path(dataset, optimal_sim_dir)
    return load_optimal_trials_from_payload(path, allowed_trial_uids=allowed_trial_uids)


def load_optimal_trials_from_payload(
    path: str | Path,
    *,
    allowed_trial_uids: set[int],
) -> list[dict[str, Any]]:
    """Load optimal-agent payload results from an explicit joblib path."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot find optimal-agent payload: {path}")
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(f"{path} must contain an optimal-agent payload with key 'results'.")
    results = payload["results"]
    if not isinstance(results, list):
        raise ValueError(f"{path}['results'] must be a list.")

    trials: list[dict[str, Any]] = []
    for result in results:
        trial_uid = int(result["trial_id"])
        if trial_uid not in allowed_trial_uids:
            continue
        trials.append(
            {
                "trial_uid": trial_uid,
                "node_rewards": as_float64_vector(result["node_rewards"], NODE_COUNT, "node_rewards"),
                "fixation_seq": [int(node) for node in result["fixation_seq"]],
            }
        )
    return trials


def compute_dataset_value_continuation_for_version(
    dataset: str,
    *,
    data_dir: str | Path,
    fitted_sim_dir: str | Path,
    optimal_replay_root: str | Path,
    optimal_version: str,
    optimal_utility_modes: tuple[str, ...],
    trial_filter: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute diagnostics for real/fitted plus several optimal utility modes."""
    real_trials, trial_uids = load_real_trials(dataset, data_dir=data_dir, trial_filter=trial_filter)
    fitted_trials = load_fitted_trials(
        dataset,
        fitted_sim_dir=fitted_sim_dir,
        allowed_trial_uids=trial_uids,
    )
    record_frames = [
        continuation_records_from_trials(real_trials, dataset=dataset, source="real"),
        continuation_records_from_trials(fitted_trials, dataset=dataset, source="fitted_agent"),
    ]
    for utility_mode in optimal_utility_modes:
        payload_path = _find_optimal_replay_payload(
            dataset,
            optimal_replay_root=optimal_replay_root,
            version=optimal_version,
            utility_mode=utility_mode,
        )
        optimal_trials = load_optimal_trials_from_payload(
            payload_path,
            allowed_trial_uids=trial_uids,
        )
        record_frames.append(
            continuation_records_from_trials(
                optimal_trials,
                dataset=dataset,
                source=_optimal_source_name(utility_mode),
            )
        )

    records = pd.concat(record_frames, ignore_index=True)
    value_levels = sorted(
        float(value)
        for value in np.unique(
            np.concatenate([np.asarray(trial["node_rewards"], dtype=np.float64) for trial in real_trials])
        )
    )
    summary = summarize_value_continuation(records, value_levels=value_levels)
    return records, summary


def compute_dataset_value_continuation(
    dataset: str,
    *,
    data_dir: str | Path,
    fitted_sim_dir: str | Path,
    optimal_sim_dir: str | Path,
    trial_filter: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute source records and summarized P(next layer) for one dataset."""
    real_trials, trial_uids = load_real_trials(dataset, data_dir=data_dir, trial_filter=trial_filter)
    fitted_trials = load_fitted_trials(
        dataset,
        fitted_sim_dir=fitted_sim_dir,
        allowed_trial_uids=trial_uids,
    )
    optimal_trials = load_optimal_trials(
        dataset,
        optimal_sim_dir=optimal_sim_dir,
        allowed_trial_uids=trial_uids,
    )
    records = pd.concat(
        [
            continuation_records_from_trials(real_trials, dataset=dataset, source="real"),
            continuation_records_from_trials(fitted_trials, dataset=dataset, source="fitted_agent"),
            continuation_records_from_trials(optimal_trials, dataset=dataset, source="optimal_agent"),
        ],
        ignore_index=True,
    )
    value_levels = sorted(
        float(value)
        for value in np.unique(
            np.concatenate(
                [np.asarray(trial["node_rewards"], dtype=np.float64) for trial in real_trials]
            )
        )
    )
    summary = summarize_value_continuation(records, value_levels=value_levels)
    return records, summary


def _format_console_table(summary: pd.DataFrame) -> str:
    compact = summary.loc[
        summary["n"] > 0,
        ["dataset", "source", "layer", "value", "p_continue", "n"],
    ].copy()
    compact = compact.sort_values(["dataset", "layer", "value", "source"])
    return compact.to_string(index=False, float_format=lambda value: f"{value:0.3f}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot P(next fixation enters the next tree layer) vs node value for "
            "real, fitted-agent, and optimal-agent fixations."
        )
    )
    parser.add_argument(
        "--datasets",
        default=DEFAULT_DATASETS,
        help=f"Comma-separated dataset names. Default: {DEFAULT_DATASETS}",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing <dataset>_clean.joblib real data files.",
    )
    parser.add_argument(
        "--fitted-sim-dir",
        type=Path,
        default=DEFAULT_FITTED_SIM_DIR,
        help="Directory containing <dataset>_fitted_agent_sim.joblib files.",
    )
    parser.add_argument(
        "--optimal-sim-dir",
        type=Path,
        default=DEFAULT_OPTIMAL_SIM_DIR,
        help=(
            "Backward-compatible single-optimal directory containing "
            "<dataset>_optimal_agent_results.joblib payloads."
        ),
    )
    parser.add_argument(
        "--optimal-replay-root",
        type=Path,
        default=DEFAULT_OPTIMAL_REPLAY_ROOT,
        help=(
            "Root containing <version>/<utility_mode>/**/<dataset>_optimal_agent_results.joblib "
            "payloads for multi-optimal plots."
        ),
    )
    parser.add_argument(
        "--optimal-versions",
        default="oracle_r,sampled_mean_n50",
        help="Comma-separated optimal replay versions to plot. Default: oracle_r,sampled_mean_n50.",
    )
    parser.add_argument(
        "--optimal-utility-modes",
        default=",".join(OPTIMAL_UTILITY_MODES),
        help=(
            "Comma-separated optimal utility modes to overlay. Default: "
            + ",".join(OPTIMAL_UTILITY_MODES)
        ),
    )
    parser.add_argument(
        "--single-optimal",
        action="store_true",
        help="Use the old single optimal-agent payload mode via --optimal-sim-dir.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Trial filter applied to real data; simulations are aligned by trial_uid.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated figures.",
    )
    parser.add_argument("--show", action="store_true", help="Display plots interactively.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = parse_datasets(args.datasets)
    optimal_versions = _parse_csv_tokens(args.optimal_versions)
    optimal_utility_modes = tuple(_parse_csv_tokens(args.optimal_utility_modes))
    output_dir = Path(args.output_dir)
    for dataset in datasets:
        if args.single_optimal:
            _records, summary = compute_dataset_value_continuation(
                dataset,
                data_dir=args.data_dir,
                fitted_sim_dir=args.fitted_sim_dir,
                optimal_sim_dir=args.optimal_sim_dir,
                trial_filter=args.trial_filter,
            )
            figure_path = output_dir / f"{dataset}_value_continuation.png"
            saved_path = plot_dataset_value_continuation(
                summary,
                dataset=dataset,
                output_path=figure_path,
                show=bool(args.show),
            )
            print(_format_console_table(summary))
            print(f"\nFigure: {saved_path}\n")
            continue

        for version in optimal_versions:
            _records, summary = compute_dataset_value_continuation_for_version(
                dataset,
                data_dir=args.data_dir,
                fitted_sim_dir=args.fitted_sim_dir,
                optimal_replay_root=args.optimal_replay_root,
                optimal_version=version,
                optimal_utility_modes=optimal_utility_modes,
                trial_filter=args.trial_filter,
            )
            version_label = OPTIMAL_VERSION_LABELS.get(version, version)
            figure_path = output_dir / f"{dataset}_value_continuation_{version_label}.png"
            saved_path = plot_dataset_value_continuation(
                summary,
                dataset=dataset,
                output_path=figure_path,
                show=bool(args.show),
            )
            print(_format_console_table(summary))
            print(f"\nFigure: {saved_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
