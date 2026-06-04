# -*- coding: utf-8 -*-
"""Plot trial-paired fixation sequence similarity to real monkey behavior."""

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

from scripts.analysis.compare_fixation_transition_metrics import DEFAULT_DATASETS, parse_datasets  # noqa: E402
from uncertainty.analysis.fixation_sequence_similarity import (  # noqa: E402
    as_node_sequence,
    compute_sequence_similarity_rows,
    summarize_sequence_similarity,
)
from uncertainty.data.trials import ensure_trial_uid_column, filter_dataframe  # noqa: E402
from uncertainty.plotting.fixation_sequence_similarity import plot_sequence_similarity_panel  # noqa: E402


DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_FITTED_SIM_DIR = PROJECT_ROOT / "outputs" / "fitted_agent_simulation"
DEFAULT_OPTIMAL_REPLAY_ROOT = (
    PROJECT_ROOT / "outputs" / "optimal_agent_replay_dataset_obs_sigma_prior5_fc1_sc0p1"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "fixation_strategy_diagnostics_dataset_obs_sigma_prior5_fc1_sc0p1"
)
DEFAULT_OPTIMAL_VERSION = "sampled_mean_n50"
DEFAULT_UTILITY_MODES = "expected_value,prob_best,risk_adjusted,soft_risk_adjusted"
SIMILARITY_METRICS = ("unique_jaccard", "multiset_overlap", "lcs_similarity")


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


def _parse_csv_tokens(text: str) -> tuple[str, ...]:
    values = tuple(token.strip() for token in str(text).split(",") if token.strip())
    if not values:
        raise ValueError("At least one value is required.")
    return values


def _real_data_path(dataset: str, data_dir: str | Path) -> Path:
    return Path(data_dir) / f"{dataset}_clean.joblib"


def _fitted_data_path(dataset: str, fitted_sim_dir: str | Path) -> Path:
    return Path(fitted_sim_dir) / f"{dataset}_fitted_agent_sim.joblib"


def _source_name(utility_mode: str) -> str:
    return f"optimal_{utility_mode}"


def _sequence_map_from_dataframe(
    df: pd.DataFrame,
    *,
    uid_column: str,
    sequence_column: str,
) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for row in df.itertuples(index=False):
        trial_uid = int(getattr(row, uid_column))
        mapping[trial_uid] = as_node_sequence(getattr(row, sequence_column))
    return mapping


def load_real_sequences(
    dataset: str,
    *,
    data_dir: str | Path,
    trial_filter: str,
) -> dict[int, list[int]]:
    df = _load_dataframe(_real_data_path(dataset, data_dir), required_columns=("fixation_seq",))
    filtered = filter_dataframe(ensure_trial_uid_column(df), trial_filter)
    return _sequence_map_from_dataframe(
        filtered,
        uid_column="trial_uid",
        sequence_column="fixation_seq",
    )


def load_fitted_sequences(dataset: str, *, fitted_sim_dir: str | Path) -> dict[int, list[int]]:
    df = _load_dataframe(
        _fitted_data_path(dataset, fitted_sim_dir),
        required_columns=("trial_uid", "fixation_seq"),
    )
    return _sequence_map_from_dataframe(
        df,
        uid_column="trial_uid",
        sequence_column="fixation_seq",
    )


def load_random_length_matched_sequences(
    real_sequences: dict[int, list[int]],
    *,
    seed: int,
    node_count: int = 14,
) -> dict[int, list[int]]:
    """Generate uniform random fixation sequences with each real trial's length."""
    if int(node_count) < 1:
        raise ValueError(f"node_count must be positive, got {node_count}.")
    mapping: dict[int, list[int]] = {}
    for trial_uid, real_sequence in real_sequences.items():
        trial_seed = np.random.SeedSequence([int(seed), int(trial_uid)])
        rng = np.random.default_rng(trial_seed)
        length = int(len(real_sequence))
        if length == 0:
            mapping[int(trial_uid)] = []
        else:
            mapping[int(trial_uid)] = [
                int(node) for node in rng.integers(1, int(node_count) + 1, size=length)
            ]
    return mapping


def _find_optimal_replay_payload(
    dataset: str,
    *,
    optimal_replay_root: str | Path,
    optimal_version: str,
    utility_mode: str,
) -> Path:
    search_root = Path(optimal_replay_root) / optimal_version / utility_mode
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
            f"Found multiple optimal replay payloads under {search_root}. "
            f"Matches:\n{formatted}"
        )
    return matches[0]


def load_optimal_sequences(
    dataset: str,
    *,
    optimal_replay_root: str | Path,
    optimal_version: str,
    utility_mode: str,
) -> dict[int, list[int]]:
    path = _find_optimal_replay_payload(
        dataset,
        optimal_replay_root=optimal_replay_root,
        optimal_version=optimal_version,
        utility_mode=utility_mode,
    )
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(f"{path} must contain an optimal-agent payload with key 'results'.")
    results = payload["results"]
    if not isinstance(results, list):
        raise ValueError(f"{path}['results'] must be a list.")
    mapping: dict[int, list[int]] = {}
    for result in results:
        mapping[int(result["trial_id"])] = as_node_sequence(result["fixation_seq"])
    return mapping


def compute_dataset_sequence_similarity(
    dataset: str,
    *,
    data_dir: str | Path,
    fitted_sim_dir: str | Path,
    optimal_replay_root: str | Path,
    optimal_version: str,
    utility_modes: tuple[str, ...],
    trial_filter: str,
    random_seed: int,
) -> pd.DataFrame:
    real_sequences = load_real_sequences(dataset, data_dir=data_dir, trial_filter=trial_filter)
    rows: list[dict[str, Any]] = []
    rows.extend(
        compute_sequence_similarity_rows(
            dataset=dataset,
            real_sequences=real_sequences,
            candidate_sequences=load_fitted_sequences(dataset, fitted_sim_dir=fitted_sim_dir),
            source="fitted_agent",
        )
    )
    rows.extend(
        compute_sequence_similarity_rows(
            dataset=dataset,
            real_sequences=real_sequences,
            candidate_sequences=load_random_length_matched_sequences(
                real_sequences,
                seed=int(random_seed),
            ),
            source="random_length_matched",
        )
    )
    for utility_mode in utility_modes:
        rows.extend(
            compute_sequence_similarity_rows(
                dataset=dataset,
                real_sequences=real_sequences,
                candidate_sequences=load_optimal_sequences(
                    dataset,
                    optimal_replay_root=optimal_replay_root,
                    optimal_version=optimal_version,
                    utility_mode=utility_mode,
                ),
                source=_source_name(utility_mode),
            )
        )
    records = pd.DataFrame(rows)
    if records.empty:
        raise ValueError(f"No paired sequence similarity rows for dataset {dataset!r}.")
    return records


def plot_all_sequence_similarity(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    datasets = parse_datasets(args.datasets)
    utility_modes = _parse_csv_tokens(args.optimal_utility_modes)
    output_dir = Path(args.output_dir)
    record_parts: list[pd.DataFrame] = []
    saved_paths: list[Path] = []
    for dataset in datasets:
        records = compute_dataset_sequence_similarity(
            dataset,
            data_dir=args.data_dir,
            fitted_sim_dir=args.fitted_sim_dir,
            optimal_replay_root=args.optimal_replay_root,
            optimal_version=args.optimal_version,
            utility_modes=utility_modes,
            trial_filter=args.trial_filter,
            random_seed=int(args.random_seed),
        )
        record_parts.append(records)
        output_path = output_dir / f"{dataset}_sequence_similarity_{args.optimal_version}.png"
        saved_paths.append(
            plot_sequence_similarity_panel(
                records,
                dataset=dataset,
                metrics=SIMILARITY_METRICS,
                output_path=output_path,
                title_suffix=args.optimal_version,
                show=bool(args.show),
            )
        )
    all_records = pd.concat(record_parts, ignore_index=True)
    summary = summarize_sequence_similarity(all_records)
    if args.summary_path is not None:
        summary_path = Path(args.summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False)
        print(f"wrote {summary_path}")
    return all_records, summary, saved_paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot trial-paired fixation sequence similarity diagnostics."
    )
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--fitted-sim-dir", type=Path, default=DEFAULT_FITTED_SIM_DIR)
    parser.add_argument("--optimal-replay-root", type=Path, default=DEFAULT_OPTIMAL_REPLAY_ROOT)
    parser.add_argument("--optimal-version", default=DEFAULT_OPTIMAL_VERSION)
    parser.add_argument("--optimal-utility-modes", default=DEFAULT_UTILITY_MODES)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="Seed for the length-matched uniform random fixation baseline.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _, summary, saved_paths = plot_all_sequence_similarity(args)
    columns = [
        "dataset",
        "source",
        "n_trials",
        "mean_unique_jaccard",
        "mean_multiset_overlap",
        "mean_lcs_similarity",
        "mean_real_len",
        "mean_candidate_len",
    ]
    print(summary.loc[:, columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    for path in saved_paths:
        print(f"Figure: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
