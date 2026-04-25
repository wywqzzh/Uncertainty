from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.core import (  # noqa: E402
    bayesian_update,
    build_choice_continuous_regressors,
    build_exploration_continuous_regressors,
    choice_prob,
    compute_path_stats,
    fixation_prob,
)
from model.fit import get_default_explore_params  # noqa: E402
from model.forward import _get_update_params, init_belief  # noqa: E402
from model.geometry import build_geometry  # noqa: E402
from model.utils import model_spec_suffix, normalize_model_spec, zscore_matrix_columns  # noqa: E402


DATA_DIR = PROJECT_ROOT / "data"
SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"
DEFAULT_CHOICE_PARAMS = {"beta_choice_v": 1.0, "beta_choice_u": -0.5}


def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    if name.endswith("_clean.joblib"):
        name = name[: -len("_clean.joblib")]
    elif name.endswith(".joblib"):
        name = name[: -len(".joblib")]
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    choices = parse_csv_values(value, label)
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return choices


def parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def parse_exploration_lengths(lengths: str, datasets: list[str]) -> dict[str, int]:
    raw_values = [int(item) for item in parse_csv_values(lengths, "exploration_length")]
    if any(value < 0 for value in raw_values):
        raise ValueError("exploration lengths must be non-negative.")
    if len(raw_values) == 1:
        return {dataset: int(raw_values[0]) for dataset in datasets}
    if len(raw_values) != len(datasets):
        raise ValueError(
            "--exploration-lengths must contain either one value or one value per dataset."
        )
    return {dataset: int(value) for dataset, value in zip(datasets, raw_values, strict=True)}


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def resolve_source_path(dataset: str, data_dir: str | Path) -> Path:
    path = Path(data_dir) / f"{_normalize_dataset_name(dataset)}_clean.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Could not find source clean joblib: {path}")
    return path


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        return df.copy()
    out = df.copy().reset_index(drop=True)
    out.insert(0, "trial_uid", np.arange(1, len(out) + 1, dtype=np.int64))
    return out


def get_simulation_params(dataset: str, model_spec: dict) -> tuple[dict[str, float], dict[str, float]]:
    """Edit this function to set simulation parameters for each dataset/model."""
    spec = normalize_model_spec(model_spec)
    explore_params = get_default_explore_params(spec)
    explore_params["mu_prior"] = 0.0

    # Manual tuning examples:
    # if dataset == "Yaya_mask" and spec["update_mode"] == "separate":
    #     explore_params["beta_u"] = 2.0
    #     explore_params["beta_v"] = 0.5
    choice_params = dict(DEFAULT_CHOICE_PARAMS)
    return explore_params, choice_params


def _choice_index_to_path(chosen_idx: int, legal_paths: Iterable[tuple[int, int, int]]) -> tuple[int, int, int]:
    return tuple(int(node) for node in list(legal_paths)[int(chosen_idx)])


def simulate_trial_fixed_length(
    node_rewards: np.ndarray,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    geom: dict,
    model_spec: dict,
    exploration_length: int,
    rng: np.random.Generator,
    normalization_stats: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    spec = normalize_model_spec(model_spec)
    if spec["normalization"] == "global_scaling" and normalization_stats is None:
        raise ValueError("global_scaling simulation requires normalization_stats.")
    if exploration_length < 0:
        raise ValueError("exploration_length must be non-negative.")

    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    side_left_mask = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class_index = np.asarray(geom["position_class_index"], dtype=np.int64)

    mu, sigma = init_belief(node_rewards, dist_matrix, explore_params, spec)
    sigma_min_explore, alpha_obs_explore = _get_update_params(explore_params, "explore", spec)
    current_fixation = 0
    fixation_seq: list[int] = []
    fix_prob_seq: list[np.ndarray] = []
    raw_exploration_features: list[np.ndarray] = []

    for _ in range(int(exploration_length)):
        raw_features = build_exploration_continuous_regressors(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
        )
        raw_exploration_features.append(raw_features)
        prob = fixation_prob(
            mu,
            sigma,
            current_fixation,
            dist_matrix,
            side_left_mask,
            position_class_index,
            float(explore_params["beta_v"]),
            float(explore_params["beta_u"]),
            float(explore_params["beta_d"]),
            float(explore_params.get("beta_side", 0.0)),
            float(explore_params.get("beta_switch", 0.0)),
            float(explore_params.get("beta_class1", 0.0)),
            float(explore_params.get("beta_class2", 0.0)),
            float(explore_params.get("beta_class3", 0.0)),
            model_spec=spec,
            global_mean=None if normalization_stats is None else normalization_stats.get("exploration_mean"),
            global_std=None if normalization_stats is None else normalization_stats.get("exploration_std"),
        )
        fixation_node = int(rng.choice(14, p=prob)) + 1
        fixation_seq.append(fixation_node)
        fix_prob_seq.append(prob)
        mu, sigma = bayesian_update(
            mu,
            sigma,
            fixation_node,
            node_rewards,
            dist_matrix,
            sigma_min_explore,
            alpha_obs_explore,
        )
        current_fixation = fixation_node

    mu_path, sigma_path = compute_path_stats(mu, sigma, path_indices)
    raw_choice_features = build_choice_continuous_regressors(mu_path, sigma_path)
    choice_probs = choice_prob(
        mu_path,
        sigma_path,
        float(choice_params["beta_choice_v"]),
        float(choice_params["beta_choice_u"]),
        model_spec=spec,
        global_mean=None if normalization_stats is None else normalization_stats.get("choice_mean"),
        global_std=None if normalization_stats is None else normalization_stats.get("choice_std"),
    )
    chosen_idx = int(rng.choice(8, p=choice_probs))
    return {
        "fixation_seq": fixation_seq,
        "chosen_path": _choice_index_to_path(chosen_idx, geom["legal_paths"]),
        "choice_index": chosen_idx,
        "fix_prob_seq": fix_prob_seq,
        "choice_probs": choice_probs,
        "raw_exploration_features": raw_exploration_features,
        "raw_choice_features": raw_choice_features,
        "final_mu_path": mu_path,
        "final_sigma_path": sigma_path,
    }


def _compute_normalization_stats(pilot_results: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    exploration_rows = [
        features.reshape(-1, 3)
        for result in pilot_results
        for features in result["raw_exploration_features"]
    ]
    if exploration_rows:
        _, exploration_mean, exploration_std = zscore_matrix_columns(np.vstack(exploration_rows))
    else:
        exploration_mean = np.zeros(3, dtype=np.float64)
        exploration_std = np.ones(3, dtype=np.float64)
    choice_rows = [np.asarray(result["raw_choice_features"], dtype=np.float64) for result in pilot_results]
    _, choice_mean, choice_std = zscore_matrix_columns(np.vstack(choice_rows))
    return {
        "exploration_mean": exploration_mean,
        "exploration_std": exploration_std,
        "choice_mean": choice_mean,
        "choice_std": choice_std,
    }


def simulate_dataframe(
    df: pd.DataFrame,
    dataset: str,
    explore_params: dict[str, float],
    choice_params: dict[str, float],
    model_spec: dict,
    exploration_length: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = _ensure_trial_uid_column(df)
    spec = normalize_model_spec(model_spec)
    geom = build_geometry(l=1.0)
    rng = np.random.default_rng(seed)

    normalization_stats = None
    if spec["normalization"] == "global_scaling":
        pilot_spec = dict(spec)
        pilot_spec["normalization"] = "raw"
        pilot_results = [
            simulate_trial_fixed_length(
                node_rewards=np.asarray(row.node_rewards, dtype=np.float64),
                explore_params=explore_params,
                choice_params=choice_params,
                geom=geom,
                model_spec=pilot_spec,
                exploration_length=exploration_length,
                rng=rng,
            )
            for row in source.itertuples(index=False)
        ]
        normalization_stats = _compute_normalization_stats(pilot_results)

    rows = []
    results = []
    for row in source.itertuples(index=False):
        result = simulate_trial_fixed_length(
            node_rewards=np.asarray(row.node_rewards, dtype=np.float64),
            explore_params=explore_params,
            choice_params=choice_params,
            geom=geom,
            model_spec=spec,
            exploration_length=exploration_length,
            rng=rng,
            normalization_stats=normalization_stats,
        )
        out_row = row._asdict()
        out_row["source_dataset"] = dataset
        out_row["source_trial_uid"] = int(row.trial_uid)
        out_row["fixation_seq"] = list(result["fixation_seq"])
        out_row["chosen_path"] = tuple(result["chosen_path"])
        out_row["trial_error"] = 0
        out_row["simulation_update_mode"] = spec["update_mode"]
        out_row["simulation_normalization"] = spec["normalization"]
        out_row["simulation_biases"] = ",".join(spec["enabled_biases"]) if spec["enabled_biases"] else "none"
        out_row["exploration_length"] = int(exploration_length)
        out_row["sim_fix_prob_seq"] = result["fix_prob_seq"]
        out_row["sim_choice_probs"] = result["choice_probs"]
        rows.append(out_row)
        results.append(result)

    metadata = {
        "dataset": dataset,
        "n_trials": int(len(rows)),
        "seed": int(seed),
        "exploration_length": int(exploration_length),
        "model_spec": spec,
        "explore_params": dict(explore_params),
        "choice_params": dict(choice_params),
        "normalization_stats": normalization_stats,
    }
    return pd.DataFrame(rows), metadata


def output_paths(dataset: str, output_dir: str | Path, model_spec: dict) -> tuple[Path, Path]:
    result_dir = Path(output_dir) / model_spec_suffix(model_spec)
    return (
        result_dir / f"{_normalize_dataset_name(dataset)}_sim_clean.joblib",
        result_dir / f"{_normalize_dataset_name(dataset)}_sim_metadata.joblib",
    )


def run_simulation_grid(
    datasets: list[str],
    data_dir: str | Path,
    output_dir: str | Path,
    update_modes: list[str],
    normalizations: list[str],
    bias_specs: list[str],
    exploration_lengths: dict[str, int],
    seed: int,
) -> list[Path]:
    saved: list[Path] = []
    for dataset_idx, dataset in enumerate(datasets):
        source_path = resolve_source_path(dataset, data_dir)
        df = joblib.load(source_path)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Source joblib must contain a DataFrame, got {type(df).__name__}.")
        for update_mode in update_modes:
            for normalization in normalizations:
                for biases in bias_specs:
                    spec = normalize_model_spec(
                        {
                            "update_mode": update_mode,
                            "normalization": normalization,
                            "enabled_biases": parse_biases(biases),
                        }
                    )
                    explore_params, choice_params = get_simulation_params(dataset, spec)
                    sim_df, metadata = simulate_dataframe(
                        df=df,
                        dataset=dataset,
                        explore_params=explore_params,
                        choice_params=choice_params,
                        model_spec=spec,
                        exploration_length=exploration_lengths[dataset],
                        seed=int(seed) + dataset_idx,
                    )
                    data_path, metadata_path = output_paths(dataset, output_dir, spec)
                    data_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(sim_df, data_path, compress=3)
                    joblib.dump(metadata, metadata_path, compress=3)
                    saved.append(data_path)
                    print(f"Saved simulation data: {data_path}")
                    print(f"Saved simulation metadata: {metadata_path}")
    return saved


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate fixed-length simulated exploration/choice datasets.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument(
        "--update-mode",
        "--update-modes",
        dest="update_modes",
        type=str,
        default="init_sigma",
    )
    parser.add_argument(
        "--normalization",
        "--normalizations",
        dest="normalizations",
        type=str,
        default="global_scaling",
    )
    parser.add_argument("--biases", type=str, default="side,switch,class")
    parser.add_argument(
        "--exploration-lengths",
        type=str,
        default="20,5,5",
        help="One length for all datasets, or comma-separated lengths matching --datasets.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        update_modes = parse_choice_list(
            args.update_modes,
            ("single", "init_sigma", "separate"),
            "update_mode",
        )
        normalizations = parse_choice_list(
            args.normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "normalization",
        )
        bias_specs = parse_bias_specs(args.biases)
        exploration_lengths = parse_exploration_lengths(args.exploration_lengths, datasets)
    except ValueError as exc:
        parser.error(str(exc))

    run_simulation_grid(
        datasets=datasets,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        update_modes=update_modes,
        normalizations=normalizations,
        bias_specs=bias_specs,
        exploration_lengths=exploration_lengths,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
