# -*- coding: utf-8 -*-
"""Plot transition metrics for real/fitted and multiple optimal-agent replays."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analysis.compare_fixation_transition_metrics import (  # noqa: E402
    DEFAULT_DATASETS,
    load_real_sequences,
    load_simulated_sequences,
    parse_datasets,
)
from uncertainty.analysis.fixation_transitions import (  # noqa: E402
    TRANSITION_TYPE_ORDER,
    summarize_transition_types,
)
from uncertainty.plotting.fixation_transitions import plot_transition_type_source_comparison  # noqa: E402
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
DEFAULT_OUTPUT_DIR = ANALYSIS_FIGURES_DIR / "transition_metrics"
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
    """Find one optimal-agent replay payload for dataset/version/utility."""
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


def load_optimal_sequences_from_payload(path: str | Path) -> tuple[list[list[int]], int]:
    """Load fixation sequences from one optimal-agent replay payload."""
    payload_path = Path(path)
    payload = joblib.load(payload_path)
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(f"{payload_path} must contain an optimal-agent payload with key 'results'.")
    results = payload["results"]
    if not isinstance(results, list):
        raise ValueError(f"{payload_path}['results'] must be a list.")
    sequences = [[int(node) for node in result["fixation_seq"]] for result in results]
    return sequences, int(len(results))


def compute_three_source_transition_summary(
    datasets: list[str],
    *,
    data_dir: str | Path,
    fitted_sim_dir: str | Path,
    optimal_sim_dir: str | Path,
    trial_filter: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute transition summaries for real, fitted-agent, and optimal-agent data."""
    parts: list[pd.DataFrame] = []
    info_rows: list[dict[str, object]] = []
    for dataset in datasets:
        real_sequences, real_n_trials = load_real_sequences(dataset, data_dir, trial_filter)
        fitted_sequences, fitted_n_trials = load_simulated_sequences(
            dataset,
            fitted_sim_dir,
            sim_source="fitted_agent",
        )
        optimal_sequences, optimal_n_trials = load_simulated_sequences(
            dataset,
            optimal_sim_dir,
            sim_source="optimal_agent",
        )
        parts.extend(
            [
                summarize_transition_types(
                    real_sequences,
                    dataset=dataset,
                    source="real",
                    n_trials=real_n_trials,
                ),
                summarize_transition_types(
                    fitted_sequences,
                    dataset=dataset,
                    source="fitted_agent",
                    n_trials=fitted_n_trials,
                ),
                summarize_transition_types(
                    optimal_sequences,
                    dataset=dataset,
                    source="optimal_agent",
                    n_trials=optimal_n_trials,
                ),
            ]
        )
        info_rows.append(
            {
                "dataset": dataset,
                "real_n_trials": real_n_trials,
                "fitted_n_trials": fitted_n_trials,
                "optimal_n_trials": optimal_n_trials,
                "trial_count_matches": (
                    real_n_trials == fitted_n_trials == optimal_n_trials
                ),
            }
        )
    return pd.concat(parts, ignore_index=True), pd.DataFrame(info_rows)


def compute_replay_version_transition_summary(
    datasets: list[str],
    *,
    data_dir: str | Path,
    fitted_sim_dir: str | Path,
    optimal_replay_root: str | Path,
    optimal_version: str,
    optimal_utility_modes: tuple[str, ...],
    trial_filter: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute transition summaries for real/fitted plus several optimal replays."""
    parts: list[pd.DataFrame] = []
    info_rows: list[dict[str, object]] = []
    for dataset in datasets:
        real_sequences, real_n_trials = load_real_sequences(dataset, data_dir, trial_filter)
        fitted_sequences, fitted_n_trials = load_simulated_sequences(
            dataset,
            fitted_sim_dir,
            sim_source="fitted_agent",
        )
        parts.extend(
            [
                summarize_transition_types(
                    real_sequences,
                    dataset=dataset,
                    source="real",
                    n_trials=real_n_trials,
                ),
                summarize_transition_types(
                    fitted_sequences,
                    dataset=dataset,
                    source="fitted_agent",
                    n_trials=fitted_n_trials,
                ),
            ]
        )
        info_row: dict[str, object] = {
            "dataset": dataset,
            "real_n_trials": real_n_trials,
            "fitted_n_trials": fitted_n_trials,
        }
        trial_counts = [real_n_trials, fitted_n_trials]
        for utility_mode in optimal_utility_modes:
            payload_path = _find_optimal_replay_payload(
                dataset,
                optimal_replay_root=optimal_replay_root,
                version=optimal_version,
                utility_mode=utility_mode,
            )
            optimal_sequences, optimal_n_trials = load_optimal_sequences_from_payload(payload_path)
            source = _optimal_source_name(utility_mode)
            parts.append(
                summarize_transition_types(
                    optimal_sequences,
                    dataset=dataset,
                    source=source,
                    n_trials=optimal_n_trials,
                )
            )
            info_row[f"{source}_n_trials"] = optimal_n_trials
            trial_counts.append(optimal_n_trials)
        info_row["trial_count_matches"] = len(set(trial_counts)) == 1
        info_rows.append(info_row)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(info_rows)


def _format_console_table(summary: pd.DataFrame) -> str:
    compact = summary.loc[
        :,
        ["dataset", "source", "transition_type", "percentage"],
    ].copy()
    compact["transition_type"] = pd.Categorical(
        compact["transition_type"],
        categories=TRANSITION_TYPE_ORDER,
        ordered=True,
    )
    source_order = {
        "real": 0,
        "fitted_agent": 1,
        "optimal_agent": 2,
        "optimal_expected_value": 3,
        "optimal_prob_best": 4,
        "optimal_risk_adjusted": 5,
        "optimal_soft_risk_adjusted": 6,
    }
    compact["_source_order"] = compact["source"].map(source_order)
    compact = compact.sort_values(["dataset", "transition_type", "_source_order"])
    compact = compact.drop(columns=["_source_order"])
    return compact.to_string(index=False, float_format=lambda value: f"{value:0.3f}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot transition metrics for real, fitted-agent, and optimal-agent data."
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
        help="Directory containing <dataset>_optimal_agent_results.joblib files.",
    )
    parser.add_argument(
        "--optimal-replay-root",
        type=Path,
        default=DEFAULT_OPTIMAL_REPLAY_ROOT,
        help=(
            "Root containing optimal replay payloads organized as "
            "<root>/<version>/<utility_mode>/**/<dataset>_optimal_agent_results.joblib."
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
            "Comma-separated optimal utility modes to include. "
            f"Default: {','.join(OPTIMAL_UTILITY_MODES)}."
        ),
    )
    parser.add_argument(
        "--single-optimal",
        action="store_true",
        help=(
            "Use the legacy single optimal payload in --optimal-sim-dir instead of "
            "versioned replay payloads."
        ),
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Trial filter applied to real data. Simulations should use the same trial set.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the generated figure.",
    )
    parser.add_argument(
        "--output-prefix",
        default="transition_metrics_real_fitted_optimal",
        help="Output figure filename prefix.",
    )
    parser.add_argument("--show", action="store_true", help="Display the plot interactively.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = parse_datasets(args.datasets)
    if args.single_optimal:
        summary, info = compute_three_source_transition_summary(
            datasets,
            data_dir=args.data_dir,
            fitted_sim_dir=args.fitted_sim_dir,
            optimal_sim_dir=args.optimal_sim_dir,
            trial_filter=args.trial_filter,
        )
        figure_path = Path(args.output_dir) / f"{args.output_prefix}.png"
        saved_path = plot_transition_type_source_comparison(
            summary,
            source_order=("real", "fitted_agent", "optimal_agent"),
            output_path=figure_path,
            show=bool(args.show),
            title="Fixation Transition Types: Real vs Fitted vs Optimal",
        )
        print(_format_console_table(summary))
        print(f"\nFigure: {saved_path}")
        infos = [info]
    else:
        versions = _parse_csv_tokens(args.optimal_versions)
        utility_modes = tuple(_parse_csv_tokens(args.optimal_utility_modes))
        source_order = ("real", "fitted_agent", *(_optimal_source_name(mode) for mode in utility_modes))
        infos = []
        for version in versions:
            summary, info = compute_replay_version_transition_summary(
                datasets,
                data_dir=args.data_dir,
                fitted_sim_dir=args.fitted_sim_dir,
                optimal_replay_root=args.optimal_replay_root,
                optimal_version=version,
                optimal_utility_modes=utility_modes,
                trial_filter=args.trial_filter,
            )
            version_label = OPTIMAL_VERSION_LABELS.get(version, version)
            figure_path = Path(args.output_dir) / f"{args.output_prefix}_{version_label}.png"
            saved_path = plot_transition_type_source_comparison(
                summary,
                source_order=source_order,
                output_path=figure_path,
                show=bool(args.show),
                title=f"Fixation Transition Types: {version_label}",
            )
            print(_format_console_table(summary))
            print(f"\nFigure: {saved_path}\n")
            infos.append(info)
    mismatches = pd.concat(infos, ignore_index=True).loc[lambda df: ~df["trial_count_matches"]]
    if not mismatches.empty:
        print("\nWarning: trial counts differ:")
        for row in mismatches.itertuples(index=False):
            print(f"  {row.dataset}: {row._asdict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
