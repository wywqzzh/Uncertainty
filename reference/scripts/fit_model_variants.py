from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.fit import (  # noqa: E402
    CHOICE_KEYS,
    STOP_KEYS,
    compute_belief_trajectories,
    fit_choice,
    fit_exploration,
    fit_stopping,
    get_default_explore_params,
    get_explore_keys,
)
from model.geometry import build_geometry  # noqa: E402
from model.utils import model_spec_suffix, normalize_model_spec  # noqa: E402

DEFAULT_STOP_PARAMS = {"theta_stop": 1.5, "beta_s": 3.0}
DEFAULT_CHOICE_PARAMS = {"beta_choice_v": 1.0, "beta_choice_u": -0.5}


def _default_parallel_jobs() -> int:
    cpu_total = os.cpu_count() or 1
    return 1 if cpu_total <= 1 else max(1, cpu_total - 1)


def _ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _derive_pipeline_prefix(path: str | Path) -> str:
    stem = Path(path).stem
    for suffix in ("_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _result_prefix(path: str | Path, optimizer: str, model_spec: dict) -> str:
    return f"{_derive_pipeline_prefix(path)}_{str(optimizer).lower()}_{model_spec_suffix(model_spec)}"


def _counts_to_dict(series: pd.Series) -> dict[int, int]:
    return {int(key): int(value) for key, value in series.value_counts().sort_index().items()}


def _filter_dataframe(df: pd.DataFrame, trial_filter: str) -> pd.DataFrame:
    if trial_filter == "all":
        filtered = df.copy()
    elif trial_filter == "correct_only":
        filtered = df.loc[df["trial_error"] == 0].copy()
    else:
        raise ValueError(f"trial_filter must be 'all' or 'correct_only', got {trial_filter!r}.")
    if filtered.empty:
        raise ValueError(f"trial_filter={trial_filter!r} produced an empty trial set.")
    return filtered.reset_index(drop=True)


def _ensure_trial_uid_column(df: pd.DataFrame) -> pd.DataFrame:
    if "trial_uid" in df.columns:
        return df.copy()
    df_with_uid = df.copy().reset_index(drop=True)
    df_with_uid.insert(0, "trial_uid", np.arange(1, len(df_with_uid) + 1, dtype=np.int64))
    return df_with_uid


def _build_metadata(df: pd.DataFrame, joblib_path: str | Path, trial_filter: str, seed: int, n_restarts: int, l: float, model_spec: dict, backend: str, n_jobs: int, optimizer: str) -> dict[str, Any]:
    return {
        "source_path": str(Path(joblib_path).resolve()),
        "n_trials": int(len(df)),
        "trial_filter": trial_filter,
        "seed": int(seed),
        "n_restarts": int(n_restarts),
        "l": float(l),
        "n_fixations": int(df["fixation_seq"].map(len).sum()),
        "trial_id_column": "trial_uid",
        "trial_error_counts": _counts_to_dict(df["trial_error"]),
        "condition_counts": _counts_to_dict(df["condition"]),
        "model_spec": model_spec,
        "backend": backend,
        "n_jobs": int(n_jobs),
        "optimizer": optimizer,
    }


def _extract_final_beliefs(trials: list[dict], belief_trajs: list[dict]) -> list[dict]:
    final_beliefs: list[dict] = []
    for trial, traj in zip(trials, belief_trajs, strict=True):
        final_beliefs.append(
            {
                "trial_id": int(trial["trial_id"]),
                "mu": np.asarray(traj["mu_traj"][-1], dtype=np.float64),
                "sigma": np.asarray(traj["sigma_traj"][-1], dtype=np.float64),
                "mu_path": np.asarray(traj["mu_path_traj"][-1], dtype=np.float64),
                "sigma_path": np.asarray(traj["sigma_path_traj"][-1], dtype=np.float64),
            }
        )
    return final_beliefs


def load_subject_trials(joblib_path: str | Path, trial_filter: str = "all") -> tuple[list[dict], pd.DataFrame]:
    path = Path(joblib_path)
    df = joblib.load(path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"joblib file must contain DataFrame, got {type(df).__name__}")
    df = _filter_dataframe(_ensure_trial_uid_column(df), trial_filter)
    trials: list[dict] = []
    for row in df.itertuples(index=False):
        trials.append({
            "trial_id": int(row.trial_uid),
            "node_rewards": np.asarray(row.node_rewards, dtype=np.float64),
            "fixation_seq": [int(node) for node in row.fixation_seq],
            "chosen_path": tuple(int(node) for node in row.chosen_path),
        })
    return trials, df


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit exploration/stopping/choice with configurable model family.")
    parser.add_argument("--data-path", type=Path, required=True, help="Path to *_clean.joblib dataset")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "subject_fit")
    parser.add_argument("--trial-filter", type=str, default="all", choices=["all", "correct_only"])
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument("--backend", type=str, default="numba", choices=["numpy", "numba"])
    parser.add_argument("--n-jobs", type=int, default=_default_parallel_jobs())
    parser.add_argument("--n-restarts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--update-mode", type=str, default="separate", choices=["single", "init_sigma", "separate"])
    parser.add_argument("--normalization", type=str, default="stepwise_zscore", choices=["raw", "global_scaling", "stepwise_zscore"])
    parser.add_argument("--biases", type=str, default="side,switch,class", help="Comma-separated subset of side,switch,class, or none")
    parser.add_argument("--skip-stopping", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    model_spec = normalize_model_spec({
        "update_mode": args.update_mode,
        "normalization": args.normalization,
        "enabled_biases": parse_biases(args.biases),
    })
    trials, df = load_subject_trials(args.data_path, args.trial_filter)
    geom = build_geometry(l=args.l)
    metadata = _build_metadata(df, args.data_path, args.trial_filter, args.seed, args.n_restarts, args.l, model_spec, args.backend, args.n_jobs, args.optimizer)

    init_explore_params = get_default_explore_params(model_spec)
    init_stop_params = dict(DEFAULT_STOP_PARAMS)
    init_choice_params = dict(DEFAULT_CHOICE_PARAMS)

    output_dir = _ensure_output_dir(args.output_dir)
    result_prefix = _result_prefix(args.data_path, args.optimizer, model_spec)

    start = time.perf_counter()
    explore_params, explore_ll = fit_exploration(
        trials=trials,
        geom=geom,
        init_explore_params=init_explore_params,
        model_spec=model_spec,
        n_restarts=args.n_restarts,
        seed=args.seed,
        verbose=args.verbose,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
    )
    belief_trajs, exploration_scaler = compute_belief_trajectories(explore_params, trials, geom, model_spec=model_spec)
    final_beliefs = _extract_final_beliefs(trials, belief_trajs)
    exploration_elapsed = float(time.perf_counter() - start)

    exploration_payload = {
        "stage": "exploration",
        "params": explore_params,
        "ll": float(explore_ll),
        "elapsed_seconds": exploration_elapsed,
        "metadata": metadata,
        "exploration_scaler": exploration_scaler,
    }
    belief_payload = {
        "belief_trajs": belief_trajs,
        "final_beliefs": final_beliefs,
        "trial_ids": [int(trial["trial_id"]) for trial in trials],
        "metadata": metadata,
        "exploration_scaler": exploration_scaler,
    }
    joblib.dump(exploration_payload, output_dir / f"{result_prefix}_exploration_params.joblib")
    joblib.dump(belief_payload, output_dir / f"{result_prefix}_exploration_belief.joblib")

    if not args.skip_stopping:
        stop_start = time.perf_counter()
        stop_params, stop_ll = fit_stopping(
            belief_trajs=belief_trajs,
            init_stop_params=init_stop_params,
            n_restarts=args.n_restarts,
            seed=args.seed,
            verbose=args.verbose,
            optimizer=args.optimizer,
            backend=args.backend,
            n_jobs=args.n_jobs,
        )
        stopping_payload = {
            "stage": "stopping",
            "params": stop_params,
            "ll": float(stop_ll),
            "elapsed_seconds": float(time.perf_counter() - stop_start),
            "metadata": metadata,
        }
        joblib.dump(stopping_payload, output_dir / f"{result_prefix}_stopping_params.joblib")

    choice_start = time.perf_counter()
    choice_params, choice_ll = fit_choice(
        trials=trials,
        belief_trajs=belief_trajs,
        geom=geom,
        init_choice_params=init_choice_params,
        model_spec=model_spec,
        n_restarts=args.n_restarts,
        seed=args.seed,
        verbose=args.verbose,
        optimizer=args.optimizer,
        backend=args.backend,
        n_jobs=args.n_jobs,
    )
    choice_payload = {
        "stage": "choice",
        "params": choice_params,
        "ll": float(choice_ll),
        "elapsed_seconds": float(time.perf_counter() - choice_start),
        "metadata": metadata,
    }
    joblib.dump(choice_payload, output_dir / f"{result_prefix}_choice_params.joblib")

    print(f"Saved exploration params: {output_dir / f'{result_prefix}_exploration_params.joblib'}")
    print(f"Saved exploration belief: {output_dir / f'{result_prefix}_exploration_belief.joblib'}")
    if not args.skip_stopping:
        print(f"Saved stopping params: {output_dir / f'{result_prefix}_stopping_params.joblib'}")
    print(f"Saved choice params: {output_dir / f'{result_prefix}_choice_params.joblib'}")


if __name__ == "__main__":
    main()
