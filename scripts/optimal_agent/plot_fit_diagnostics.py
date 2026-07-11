# ============================================================================
# plot_fit_diagnostics.py - Replay optimal fits and plot diagnostics
# ============================================================================

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.descriptive import plot_diagnostics as descriptive_plot  # noqa: E402
from uncertainty.data.trials import load_subject_trials  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402
from uncertainty.model.optimal_agent.fitting import (  # noqa: E402
    FIXED_PROB_BEST_TERMINAL_SCALE,
    prepare_optimal_fit_data,
    replay_optimal_fit_beliefs,
)
from uncertainty.plotting import belief_over_time as belief_script  # noqa: E402
from uncertainty.plotting import descriptive_summary as summary_script  # noqa: E402
from uncertainty.plotting import observation_noise as obs_sigma_script  # noqa: E402


DEFAULT_PAYLOAD_DIR = PROJECT_ROOT / "outputs" / "optimal_agent_fit"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures" / "optimal_agent"
DATASET_ORDER = ("Yaya_mask", "eyeMovement_Yaya_20sessions", "Xixi")
UTILITY_ORDER = ("expected_value", "risk_adjusted", "soft_risk_adjusted", "prob_best")

OPTIMAL_PARAM_LABELS = {
    "beta_u": r"$\lambda_{risk}$",
    "beta_choice_u": r"$\tau_{soft}$",
    "beta_v": r"$\beta_{action}$",
    "beta_choice_v": r"$b_{stop}$",
    "beta_class1": r"$c_{fix}$",
    "beta_class2": r"$c_{sacc}$",
    "beta_class3": r"$\sigma_{init}$",
    "beta_side": r"$\alpha_{init}$",
    "beta_switch": r"$\sigma_{explore}$",
    "beta_d": r"$\alpha_{explore}$",
}


def _patch_param_labels() -> None:
    """Make the reused descriptive parameter panel show optimal-fit labels."""

    def _format_optimal_param_label(name: str) -> str:
        return OPTIMAL_PARAM_LABELS.get(name, f"${name}$")

    summary_script._format_param_label = _format_optimal_param_label


def _float_or_nan(value: Any) -> float:
    text = str(value).strip()
    if text == "":
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _load_rows(summary_path: str | Path) -> list[dict[str, Any]]:
    path = Path(summary_path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find summary CSV: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            normalized = dict(row)
            for key in (
                "mu_prior",
                "sigma_prior",
                "observation_samples",
                "observation_seed",
                "planning_seed",
                "mc_samples",
                "pcs_samples",
                "prob_best_terminal_scale",
            ):
                normalized[key] = _float_or_nan(row.get(key, ""))
            rows.append(normalized)
    if not rows:
        raise ValueError(f"Summary CSV contains no fitted rows: {path}")
    return rows


def _row_from_payload_path(payload_path: Path, data_dir: Path, trial_filter: str) -> dict[str, Any]:
    stem = payload_path.stem
    for mode in UTILITY_ORDER:
        suffix = f"_{mode}_optimal_fit"
        if stem.endswith(suffix):
            dataset = stem[: -len(suffix)]
            return {
                "dataset": dataset,
                "utility_mode": mode,
                "payload_path": str(payload_path),
                "joblib_path": str(data_dir / f"{dataset}_clean.joblib"),
                "trial_filter": trial_filter,
            }
    raise ValueError(f"Cannot infer dataset/utility mode from payload filename: {payload_path}")


def _discover_rows(payload_dir: str | Path, data_dir: str | Path, trial_filter: str) -> list[dict[str, Any]]:
    root = Path(payload_dir)
    paths = sorted(root.glob("*_optimal_fit.joblib"))
    if not paths:
        raise FileNotFoundError(f"Could not find optimal-fit payloads under {root}")
    return [_row_from_payload_path(path, Path(data_dir), trial_filter) for path in paths]


def _row_sort_key(row: dict[str, Any]) -> tuple[int, int]:
    dataset = str(row["dataset"])
    mode = str(row["utility_mode"])
    dataset_rank = DATASET_ORDER.index(dataset) if dataset in DATASET_ORDER else 10_000
    mode_rank = UTILITY_ORDER.index(mode) if mode in UTILITY_ORDER else 10_000
    return dataset_rank, mode_rank


def _exploration_payload_from_result(result: dict[str, Any]) -> dict[str, Any]:
    fixed = result["fixed"]
    params = dict(result["params"])
    return {
        "params": {
            "mu_prior": float(fixed["mu_prior"]),
            "sigma_prior": float(fixed["sigma_prior"]),
            "eta_obs_init": float(params["eta_obs_init"]),
            "lambda_frac_obs_init": float(params["lambda_frac_obs_init"]),
            "eta_obs_explore": float(params["eta_obs_explore"]),
            "lambda_frac_obs_explore": float(params["lambda_frac_obs_explore"]),
            "lambda_obs_init": float(params["lambda_obs_init"]),
            "sigma0_obs_init": float(params["sigma0_obs_init"]),
            "sigma_max_obs_init": float(params["sigma_max_obs_init"]),
            "lambda_obs_explore": float(params["lambda_obs_explore"]),
            "sigma0_obs_explore": float(params["sigma0_obs_explore"]),
            "sigma_max_obs_explore": float(params["sigma_max_obs_explore"]),
        },
        "metadata": {
            "model_spec": {
                "update_mode": "separate",
                "normalization": "raw",
                "enabled_biases": (),
                "sigma_prior_mode": "fixed",
                "sigma_prior_value": float(fixed["sigma_prior"]),
            }
        },
    }


def _behavioral_params_from_result(result: dict[str, Any]) -> dict[str, list[tuple[str, float]]]:
    params = dict(result["params"])
    fixed = dict(result["fixed"])
    return {
        "exploration": [
            ("beta_u", float(params.get("risk_lambda", 0.0))),
            ("beta_v", float(params["action_beta"])),
            ("beta_class1", float(params["fixation_cost"])),
            ("beta_class2", float(params["saccade_cost"])),
            ("beta_class3", float(params["sigma0_obs_init"])),
            ("beta_side", float(params["sigma_max_obs_init"])),
            ("beta_switch", float(params["sigma0_obs_explore"])),
            ("beta_d", float(params["sigma_max_obs_explore"])),
        ],
        "choice": [
            ("beta_choice_v", float(params["stop_bias"])),
            ("beta_choice_u", float(params.get("soft_utility_tau", 0.0))),
        ],
    }


def _predict_final_path_index(
    final_belief: dict[str, Any],
    *,
    utility_mode: str,
    params: dict[str, float],
    path_indices: np.ndarray,
    pcs_eps: np.ndarray,
) -> int:
    mu_path = np.asarray(final_belief["mu_path"], dtype=np.float64)
    sigma_path = np.asarray(final_belief["sigma_path"], dtype=np.float64)
    if utility_mode == "expected_value":
        return int(np.argmax(mu_path))
    if utility_mode in {"risk_adjusted", "soft_risk_adjusted"}:
        risk_lambda = float(params.get("risk_lambda", 0.0))
        return int(np.argmax(mu_path - risk_lambda * sigma_path))
    if utility_mode == "prob_best":
        mu = np.asarray(final_belief["mu"], dtype=np.float64)
        sigma = np.asarray(final_belief["sigma"], dtype=np.float64)
        samples = mu[None, :] + np.asarray(pcs_eps, dtype=np.float64) * sigma[None, :]
        path_values = samples[:, path_indices].sum(axis=2)
        winners = np.argmax(path_values, axis=1)
        counts = np.bincount(winners, minlength=path_indices.shape[0])
        return int(np.argmax(counts))
    raise ValueError(f"Unknown utility_mode {utility_mode!r}.")


def _choice_metrics_for_optimal(
    belief_payload: dict[str, Any],
    df: Any,
    geom: dict[str, Any],
    prepared: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, float]:
    metadata = belief_payload.get("metadata", {})
    trial_filter = str(metadata.get("trial_filter", "all"))
    filtered_df = summary_script._filter_dataframe(summary_script._ensure_trial_uid_column(df), trial_filter)
    trial_lookup = filtered_df.set_index("trial_uid", drop=False)
    path_to_index = {
        tuple(int(node) for node in path): idx for idx, path in enumerate(geom["legal_paths"])
    }
    path_indices = np.asarray(geom["path_indices"], dtype=np.int64)
    lengths = np.asarray(prepared["lengths"], dtype=np.int64)
    pcs_eps = np.asarray(prepared["pcs_eps"], dtype=np.float64)
    correct = 0
    total = 0
    for trial_idx, (trial_id, final_belief) in enumerate(
        zip(belief_payload["trial_ids"], belief_payload["final_beliefs"], strict=True)
    ):
        row = trial_lookup.loc[int(trial_id)]
        chosen_path = tuple(int(node) for node in row["chosen_path"])
        chosen_idx = path_to_index[chosen_path]
        step_idx = min(int(lengths[trial_idx]), pcs_eps.shape[0] - 1)
        pred_idx = _predict_final_path_index(
            final_belief,
            utility_mode=str(result["utility_mode"]),
            params=result["params"],
            path_indices=path_indices,
            pcs_eps=pcs_eps[step_idx],
        )
        total += 1
        if pred_idx == chosen_idx:
            correct += 1
    return {
        "overall_accuracy": float(correct / max(total, 1)),
        "overall_correct": float(correct),
        "overall_total": float(total),
        "random_accuracy": 1.0 / float(len(geom["legal_paths"])),
    }


def _diagnostics_for_row(row: dict[str, Any], *, fixation_node: int, l: float) -> dict[str, Any]:
    result = joblib.load(row["payload_path"])
    joblib_path = Path(row["joblib_path"])
    trial_filter = str(row.get("trial_filter", "all"))
    trials, source_metadata = load_subject_trials(joblib_path, trial_filter=trial_filter)
    geom = build_geometry(float(l))
    fixed = result["fixed"]
    prepared = prepare_optimal_fit_data(
        trials,
        geom,
        utility_mode=str(result["utility_mode"]),
        mu_prior=float(fixed["mu_prior"]),
        sigma_prior=float(fixed["sigma_prior"]),
        observation_samples=int(fixed["observation_samples"]),
        observation_seed=int(fixed["observation_seed"]),
        planning_seed=int(fixed["planning_seed"]),
        mc_samples=int(fixed["mc_samples"]),
        pcs_samples=int(fixed["pcs_samples"]),
    )
    belief_payload = replay_optimal_fit_beliefs(result["params"], prepared)
    belief_payload["metadata"].update(
        {
            "source_path": str(joblib_path.resolve()),
            "trial_filter": trial_filter,
            "trial_id_column": source_metadata.get("trial_id_column", "trial_uid"),
        }
    )
    df = summary_script.load_trial_dataframe(joblib_path)
    exploration_payload = _exploration_payload_from_result(result)
    exploration_metrics = summary_script.compute_stepwise_top1_accuracy(belief_payload, df)
    choice_metrics = _choice_metrics_for_optimal(belief_payload, df, geom, prepared, result)
    belief_metrics = belief_script.compute_belief_over_time(
        belief_payload,
        params_payload=exploration_payload,
    )
    obs_profiles = [
        obs_sigma_script.compute_obs_sigma_profile(
            payload=exploration_payload,
            fixation_node=fixation_node,
            stage=stage,
            l=l,
        )
        for stage in ("init", "explore")
    ]
    return {
        "exploration_metrics": exploration_metrics,
        "choice_metrics": choice_metrics,
        "behavioral_params": _behavioral_params_from_result(result),
        "belief_metrics": belief_metrics,
        "obs_profiles": obs_profiles,
    }


def plot_all(
    *,
    summary_path: str | Path | None = None,
    payload_dir: str | Path = DEFAULT_PAYLOAD_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    trial_filter: str = "all",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    fixation_node: int = 3,
    l: float = 1.0,
    trim_largest: int = 9,
) -> list[Path]:
    _patch_param_labels()
    rows = (
        _load_rows(summary_path)
        if summary_path is not None
        else _discover_rows(payload_dir, data_dir, trial_filter)
    )
    rows = sorted(rows, key=_row_sort_key)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for row in rows:
        dataset = str(row["dataset"])
        mode = str(row["utility_mode"])
        diagnostics = _diagnostics_for_row(row, fixation_node=int(fixation_node), l=float(l))
        output_path = out_dir / f"{dataset}_{mode}_optimal_fit_combined_diagnostics.png"
        title = f"{dataset} | optimal-fit {mode} | replayed monkey observations"
        paths.append(
            descriptive_plot.plot_combined_diagnostics(
                diagnostics,
                output_path,
                title,
                trim_largest=int(trim_largest),
            )
        )
    return paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay fitted optimal-agent models on monkey observations and draw descriptive-style diagnostics."
    )
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--payload-dir", type=Path, default=DEFAULT_PAYLOAD_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fixation-node", type=int, default=3)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--trim-largest", type=int, default=9)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    paths = plot_all(
        summary_path=args.summary_path,
        payload_dir=args.payload_dir,
        data_dir=args.data_dir,
        trial_filter=args.trial_filter,
        output_dir=args.output_dir,
        fixation_node=args.fixation_node,
        l=args.l,
        trim_largest=args.trim_largest,
    )
    for path in paths:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
