# -*- coding: utf-8 -*-
"""Plot fixation-strategy diagnostics for real, fitted, and optimal agents."""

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
from scripts.simulation.simulate_fitted_agent import _load_fitted_payloads, _observation_for_update  # noqa: E402
from uncertainty.analysis.fixation_strategy import (  # noqa: E402
    strategy_records_from_trials,
    summarize_disambiguation_by_gap,
    summarize_metric_by_step,
)
from uncertainty.data.trials import ensure_trial_uid_column, filter_dataframe  # noqa: E402
from uncertainty.model.primitives import bayesian_update, compute_path_stats  # noqa: E402
from uncertainty.model.descriptive.params import get_update_params  # noqa: E402
from uncertainty.task import NODE_COUNT, as_fixation_list, build_geometry  # noqa: E402
from uncertainty.model.primitives import as_float64_vector  # noqa: E402
from uncertainty.model.descriptive.params import normalize_model_spec  # noqa: E402
from uncertainty.plotting.fixation_strategy import plot_fixation_strategy_diagnostics  # noqa: E402
from uncertainty.paths import (  # noqa: E402
    ANALYSIS_FIGURES_DIR,
    DESCRIPTIVE_OUTPUT_DIR,
    FITTED_AGENT_SIMULATION_OUTPUT_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
)


DEFAULT_DATA_DIR = PROCESSED_DATA_DIR
DEFAULT_FITTED_SIM_DIR = FITTED_AGENT_SIMULATION_OUTPUT_DIR
DEFAULT_FIT_DIR = DESCRIPTIVE_OUTPUT_DIR
DEFAULT_OPTIMAL_REPLAY_ROOT = OUTPUTS_DIR / "optimal_agent_value_continuation_fc1_sc0p1"
DEFAULT_OUTPUT_DIR = ANALYSIS_FIGURES_DIR / "fixation_strategy_diagnostics_fc1_sc0p1"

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


def _parse_csv_tokens(text: str) -> tuple[str, ...]:
    values = tuple(part.strip() for part in str(text).split(",") if part.strip())
    if not values:
        raise ValueError("At least one value is required.")
    return values


def _real_data_path(dataset: str, data_dir: str | Path) -> Path:
    return Path(data_dir) / f"{dataset}_clean.joblib"


def _fitted_data_path(dataset: str, fitted_sim_dir: str | Path) -> Path:
    return Path(fitted_sim_dir) / f"{dataset}_fitted_agent_sim.joblib"


def _optimal_source_name(utility_mode: str) -> str:
    return f"optimal_{utility_mode}"


def _trial_rng(seed: int, trial_uid: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(trial_uid)]))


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


def _find_optimal_replay_payload(
    dataset: str,
    *,
    optimal_replay_root: str | Path,
    version: str,
    utility_mode: str,
) -> Path:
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


def _load_optimal_trials(
    dataset: str,
    *,
    optimal_replay_root: str | Path,
    version: str,
    utility_mode: str,
) -> list[dict[str, Any]]:
    payload_path = _find_optimal_replay_payload(
        dataset,
        optimal_replay_root=optimal_replay_root,
        version=version,
        utility_mode=utility_mode,
    )
    payload = joblib.load(payload_path)
    if not isinstance(payload, dict) or "results" not in payload:
        raise ValueError(f"{payload_path} must contain an optimal-agent payload with key 'results'.")
    results = payload["results"]
    if not isinstance(results, list):
        raise ValueError(f"{payload_path}['results'] must be a list.")
    return [dict(result) for result in results]


def _load_fitted_trials(dataset: str, fitted_sim_dir: str | Path) -> list[dict[str, Any]]:
    df = _load_dataframe(
        _fitted_data_path(dataset, fitted_sim_dir),
        required_columns=("node_rewards", "fixation_seq", "mu_traj", "sigma_traj", "mu_path_traj"),
    )
    return [dict(row._asdict()) for row in df.itertuples(index=False)]


def _initial_belief(
    node_rewards: np.ndarray,
    *,
    dist_matrix: np.ndarray,
    path_indices: np.ndarray,
    explore_params: dict[str, float],
    model_spec: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rewards = as_float64_vector(node_rewards, NODE_COUNT, "node_rewards")
    mu = np.full(NODE_COUNT, float(explore_params["mu_prior"]), dtype=np.float64)
    sigma = np.full(NODE_COUNT, float(explore_params["sigma_prior"]), dtype=np.float64)
    eta_obs, lambda_frac_obs = get_update_params(explore_params, "init", model_spec)
    observation = _observation_for_update(
        rewards,
        fixation_node=0,
        dist_matrix=dist_matrix,
        eta_obs=eta_obs,
        lambda_frac_obs=lambda_frac_obs,
        model_spec=model_spec,
        rng=rng,
    )
    mu, sigma = bayesian_update(
        mu,
        sigma,
        fixation_node=0,
        node_rewards=observation,
        dist_matrix=dist_matrix,
        eta_obs=eta_obs,
        lambda_frac_obs=lambda_frac_obs,
    )
    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    return mu, sigma, mu_path, sigma_path


def _replay_real_trial_belief(
    row: pd.Series,
    *,
    explore_params: dict[str, float],
    model_spec: dict[str, Any],
    geom: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    trial_uid = int(row.get("trial_uid", row.name + 1))
    rewards = as_float64_vector(row["node_rewards"], NODE_COUNT, "node_rewards")
    fixation_seq = as_fixation_list(row["fixation_seq"])
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    rng = _trial_rng(seed, trial_uid)
    spec = normalize_model_spec(model_spec)

    mu, sigma, mu_path, sigma_path = _initial_belief(
        rewards,
        dist_matrix=dist_matrix,
        path_indices=path_indices,
        explore_params=explore_params,
        model_spec=spec,
        rng=rng,
    )
    mu_traj = [mu.copy()]
    sigma_traj = [sigma.copy()]
    mu_path_traj = [mu_path.copy()]
    sigma_path_traj = [sigma_path.copy()]

    eta_obs, lambda_frac_obs = get_update_params(explore_params, "explore", spec)
    for fixation_node in fixation_seq:
        observation = _observation_for_update(
            rewards,
            fixation_node=int(fixation_node),
            dist_matrix=dist_matrix,
            eta_obs=eta_obs,
            lambda_frac_obs=lambda_frac_obs,
            model_spec=spec,
            rng=rng,
        )
        mu, sigma = bayesian_update(
            mu,
            sigma,
            fixation_node=int(fixation_node),
            node_rewards=observation,
            dist_matrix=dist_matrix,
            eta_obs=eta_obs,
            lambda_frac_obs=lambda_frac_obs,
        )
        mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
        mu_traj.append(mu.copy())
        sigma_traj.append(sigma.copy())
        mu_path_traj.append(mu_path.copy())
        sigma_path_traj.append(sigma_path.copy())

    return {
        "trial_uid": trial_uid,
        "node_rewards": rewards,
        "fixation_seq": fixation_seq,
        "mu_traj": np.asarray(mu_traj, dtype=np.float64),
        "sigma_traj": np.asarray(sigma_traj, dtype=np.float64),
        "mu_path_traj": np.asarray(mu_path_traj, dtype=np.float64),
        "sigma_path_traj": np.asarray(sigma_path_traj, dtype=np.float64),
    }


def load_real_trials_with_replayed_belief(
    dataset: str,
    *,
    data_dir: str | Path,
    fit_dir: str | Path,
    optimizer: str,
    model_spec_suffix: str | None,
    trial_filter: str,
    seed: int,
    l: float,
) -> list[dict[str, Any]]:
    df = _load_dataframe(
        _real_data_path(dataset, data_dir),
        required_columns=("node_rewards", "fixation_seq"),
    )
    filtered = filter_dataframe(ensure_trial_uid_column(df), trial_filter)
    fitted = _load_fitted_payloads(fit_dir, dataset, optimizer, model_spec_suffix)
    geom = build_geometry(l=float(l))
    return [
        _replay_real_trial_belief(
            row,
            explore_params=fitted["explore_params"],
            model_spec=fitted["model_spec"],
            geom=geom,
            seed=seed,
        )
        for _, row in filtered.iterrows()
    ]


def compute_dataset_strategy_records(
    dataset: str,
    *,
    data_dir: str | Path,
    fitted_sim_dir: str | Path,
    fit_dir: str | Path,
    optimizer: str,
    model_spec_suffix: str | None,
    optimal_replay_root: str | Path,
    optimal_version: str,
    optimal_utility_modes: tuple[str, ...],
    trial_filter: str,
    seed: int,
    l: float,
) -> pd.DataFrame:
    real_trials = load_real_trials_with_replayed_belief(
        dataset,
        data_dir=data_dir,
        fit_dir=fit_dir,
        optimizer=optimizer,
        model_spec_suffix=model_spec_suffix,
        trial_filter=trial_filter,
        seed=seed,
        l=l,
    )
    fitted_trials = _load_fitted_trials(dataset, fitted_sim_dir)
    frames = [
        strategy_records_from_trials(real_trials, dataset=dataset, source="real"),
        strategy_records_from_trials(fitted_trials, dataset=dataset, source="fitted_agent"),
    ]
    for utility_mode in optimal_utility_modes:
        optimal_trials = _load_optimal_trials(
            dataset,
            optimal_replay_root=optimal_replay_root,
            version=optimal_version,
            utility_mode=utility_mode,
        )
        frames.append(
            strategy_records_from_trials(
                optimal_trials,
                dataset=dataset,
                source=_optimal_source_name(utility_mode),
            )
        )
    return pd.concat(frames, ignore_index=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot fixation strategy diagnostics: chosen node value, "
            "chosen node uncertainty, and top-2 path fixation by gap."
        )
    )
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--fitted-sim-dir", type=Path, default=DEFAULT_FITTED_SIM_DIR)
    parser.add_argument("--fit-dir", type=Path, default=DEFAULT_FIT_DIR)
    parser.add_argument("--optimizer", default="de_lbfgsb")
    parser.add_argument("--model-spec-suffix", default=None)
    parser.add_argument("--optimal-replay-root", type=Path, default=DEFAULT_OPTIMAL_REPLAY_ROOT)
    parser.add_argument("--optimal-versions", default="oracle_r,sampled_mean_n50")
    parser.add_argument("--optimal-utility-modes", default=",".join(OPTIMAL_UTILITY_MODES))
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--show", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    datasets = parse_datasets(args.datasets)
    versions = _parse_csv_tokens(args.optimal_versions)
    utility_modes = _parse_csv_tokens(args.optimal_utility_modes)
    for dataset in datasets:
        for version in versions:
            records = compute_dataset_strategy_records(
                dataset,
                data_dir=args.data_dir,
                fitted_sim_dir=args.fitted_sim_dir,
                fit_dir=args.fit_dir,
                optimizer=args.optimizer,
                model_spec_suffix=args.model_spec_suffix,
                optimal_replay_root=args.optimal_replay_root,
                optimal_version=version,
                optimal_utility_modes=utility_modes,
                trial_filter=args.trial_filter,
                seed=int(args.seed),
                l=float(args.l),
            )
            value_summary = summarize_metric_by_step(records, "value")
            uncertainty_summary = summarize_metric_by_step(records, "sigma_chosen")
            disambiguation_summary = summarize_disambiguation_by_gap(
                records,
                gap_column="path_gap",
                discriminative_column="top_two_path",
            )
            reward_disambiguation_summary = summarize_disambiguation_by_gap(
                records,
                gap_column="true_path_gap",
                discriminative_column="true_top_two_path",
            )
            version_label = OPTIMAL_VERSION_LABELS.get(version, version)
            output_path = (
                Path(args.output_dir)
                / f"{dataset}_fixation_strategy_{version_label}.png"
            )
            saved_path = plot_fixation_strategy_diagnostics(
                value_summary=value_summary,
                uncertainty_summary=uncertainty_summary,
                disambiguation_summary=disambiguation_summary,
                reward_disambiguation_summary=reward_disambiguation_summary,
                dataset=dataset,
                title_suffix=version_label,
                output_path=output_path,
                show=bool(args.show),
            )
            compact = records.groupby("source").agg(
                n_events=("step", "size"),
                mean_chosen_value=("value", "mean"),
                mean_chosen_sigma=("sigma_chosen", "mean"),
                p_top_two_path=("top_two_path", "mean"),
                p_true_top_two_path=("true_top_two_path", "mean"),
            )
            print(f"\n[{dataset} | {version_label}]")
            print(compact.to_string(float_format=lambda value: f"{value:0.3f}"))
            print(f"Figure: {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
