# -*- coding: utf-8 -*-
"""Compare fixation transition metrics between real and fitted-agent data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.analysis.fixation_transitions import (  # noqa: E402
    TRANSITION_TYPE_ORDER,
    compare_transition_type_summaries,
    summarize_transition_types,
)
from uncertainty.data.trials import ensure_trial_uid_column, filter_dataframe  # noqa: E402
from uncertainty.plotting.fixation_transitions import plot_transition_type_comparison  # noqa: E402
from uncertainty.paths import (  # noqa: E402
    ANALYSIS_FIGURES_DIR,
    FITTED_AGENT_SIMULATION_OUTPUT_DIR,
    PROCESSED_DATA_DIR,
)


DEFAULT_DATASETS = "Yaya_mask,eyeMovement_Yaya_20sessions,Xixi"
DEFAULT_DATA_DIR = PROCESSED_DATA_DIR
DEFAULT_SIM_DIR = FITTED_AGENT_SIMULATION_OUTPUT_DIR
DEFAULT_OUTPUT_DIR = ANALYSIS_FIGURES_DIR / "transition_metrics"
VALID_SIM_SOURCES = ("fitted_agent", "optimal_agent")


def parse_datasets(text: str) -> list[str]:
    """Parse comma-separated dataset names."""
    datasets = [token.strip() for token in str(text).split(",") if token.strip()]
    if not datasets:
        raise ValueError("At least one dataset must be provided.")
    return [name[: -len("_clean")] if name.endswith("_clean") else name for name in datasets]


def _load_dataframe(path: str | Path, *, required_columns: tuple[str, ...]) -> pd.DataFrame:
    """Load a joblib DataFrame and validate required columns."""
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


def real_data_path(dataset: str, data_dir: str | Path) -> Path:
    return Path(data_dir) / f"{dataset}_clean.joblib"


def simulated_data_path(dataset: str, sim_dir: str | Path, sim_source: str) -> Path:
    if sim_source == "fitted_agent":
        return Path(sim_dir) / f"{dataset}_fitted_agent_sim.joblib"
    if sim_source == "optimal_agent":
        return Path(sim_dir) / f"{dataset}_optimal_agent_results.joblib"
    raise ValueError(f"sim_source must be one of {VALID_SIM_SOURCES}, got {sim_source!r}.")


def load_real_sequences(
    dataset: str,
    data_dir: str | Path,
    trial_filter: str,
) -> tuple[list[list[int]], int]:
    """Load real fixation sequences after applying the requested trial filter."""
    df = _load_dataframe(real_data_path(dataset, data_dir), required_columns=("fixation_seq",))
    filtered = filter_dataframe(ensure_trial_uid_column(df), trial_filter)
    sequences = [[int(node) for node in seq] for seq in filtered["fixation_seq"]]
    return sequences, int(len(filtered))


def load_simulated_sequences(
    dataset: str,
    sim_dir: str | Path,
    sim_source: str,
) -> tuple[list[list[int]], int]:
    """Load simulated fixation sequences from fitted-agent or optimal-agent output."""
    path = simulated_data_path(dataset, sim_dir, sim_source)
    if sim_source == "fitted_agent":
        df = _load_dataframe(path, required_columns=("fixation_seq",))
        sequences = [[int(node) for node in seq] for seq in df["fixation_seq"]]
        return sequences, int(len(df))

    payload = joblib.load(path)
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(f"{path} must contain an optimal-agent payload with key 'results'.")
    results = payload["results"]
    if not isinstance(results, list):
        raise ValueError(f"{path}['results'] must be a list.")
    sequences = [[int(node) for node in result["fixation_seq"]] for result in results]
    return sequences, int(len(results))


def compute_dataset_metrics(
    dataset: str,
    *,
    data_dir: str | Path,
    sim_dir: str | Path,
    sim_source: str,
    trial_filter: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute real and simulated transition summaries for one dataset."""
    real_sequences, real_n_trials = load_real_sequences(dataset, data_dir, trial_filter)
    simulated_sequences, simulated_n_trials = load_simulated_sequences(dataset, sim_dir, sim_source)

    long_summary = pd.concat(
        [
            summarize_transition_types(
                real_sequences,
                dataset=dataset,
                source="real",
                n_trials=real_n_trials,
            ),
            summarize_transition_types(
                simulated_sequences,
                dataset=dataset,
                source="simulated",
                n_trials=simulated_n_trials,
            ),
        ],
        ignore_index=True,
    )
    info = {
        "dataset": dataset,
        "sim_source": sim_source,
        "real_n_trials": real_n_trials,
        "simulated_n_trials": simulated_n_trials,
        "trial_count_matches": real_n_trials == simulated_n_trials,
    }
    return long_summary, info


def compute_all_metrics(
    datasets: list[str],
    *,
    data_dir: str | Path,
    sim_dir: str | Path,
    sim_source: str = "fitted_agent",
    trial_filter: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute long, wide comparison, and dataset-level metadata tables."""
    long_parts: list[pd.DataFrame] = []
    infos: list[dict[str, Any]] = []
    for dataset in datasets:
        long_summary, info = compute_dataset_metrics(
            dataset,
            data_dir=data_dir,
            sim_dir=sim_dir,
            sim_source=sim_source,
            trial_filter=trial_filter,
        )
        long_parts.append(long_summary)
        infos.append(info)

    long_summary = pd.concat(long_parts, ignore_index=True)
    comparison = compare_transition_type_summaries(long_summary)
    dataset_info = pd.DataFrame(infos)
    return long_summary, comparison, dataset_info


def _format_console_table(comparison: pd.DataFrame) -> str:
    """Return a compact real-vs-simulated percentage table for stdout."""
    columns = [
        "dataset",
        "transition_type",
        "percentage_real",
        "percentage_simulated",
        "percentage_delta_sim_minus_real",
    ]
    compact = comparison.loc[:, columns].copy()
    compact["transition_type"] = pd.Categorical(
        compact["transition_type"],
        categories=TRANSITION_TYPE_ORDER,
        ordered=True,
    )
    compact = compact.sort_values(["dataset", "transition_type"])
    return compact.to_string(index=False, float_format=lambda value: f"{value:0.3f}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare real and simulated fixation transition-type metrics."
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
        "--sim-dir",
        type=Path,
        default=DEFAULT_SIM_DIR,
        help="Directory containing simulated output files.",
    )
    parser.add_argument(
        "--sim-source",
        choices=VALID_SIM_SOURCES,
        default="fitted_agent",
        help=(
            "Which simulated output format to read: fitted_agent uses "
            "<dataset>_fitted_agent_sim.joblib; optimal_agent uses "
            "<dataset>_optimal_agent_results.joblib."
        ),
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Trial filter applied to real data. Simulated data should be generated with the same filter.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the generated figure.",
    )
    parser.add_argument(
        "--output-prefix",
        default="fixation_transition_metrics",
        help="Prefix for the generated figure.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively in addition to saving it.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = parse_datasets(args.datasets)
    _, comparison, dataset_info = compute_all_metrics(
        datasets,
        data_dir=args.data_dir,
        sim_dir=args.sim_dir,
        sim_source=args.sim_source,
        trial_filter=args.trial_filter,
    )
    figure_path = Path(args.output_dir) / f"{args.output_prefix}.png"
    saved_path = plot_transition_type_comparison(
        comparison=comparison,
        output_path=figure_path,
        show=bool(args.show),
    )

    print(_format_console_table(comparison))
    print(f"\nFigure: {saved_path}")
    mismatches = dataset_info.loc[~dataset_info["trial_count_matches"]]
    if not mismatches.empty:
        print("\nWarning: real and simulated trial counts differ for:")
        for row in mismatches.itertuples(index=False):
            print(
                f"  {row.dataset}: real={row.real_n_trials}, "
                f"simulated={row.simulated_n_trials}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
