# ============================================================================
# fit_optimal_agent.py - Fit optimal-agent policy parameters to monkey fixations
# ============================================================================

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Keep each joblib worker numerically single-threaded; parallelism happens across
# trial chunks in uncertainty.model.optimal_agent.fitting.
for _env_name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_name, "1")

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.data.trials import load_subject_trials  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402
from uncertainty.model.optimization import DEFAULT_PARALLEL_BACKEND, OPTIMIZER_CHOICES  # noqa: E402
from uncertainty.model.optimal_agent.fitting import (  # noqa: E402
    FIXED_PROB_BEST_TERMINAL_SCALE,
    OPTIMAL_FIT_BOUNDS,
    OPTIMAL_FIT_LOSS_MODES,
    UTILITY_MODE_CODES,
    fit_optimal_policy,
    optimal_fit_param_keys,
    save_optimal_fit_payload,
)


DEFAULT_UTILITY_MODES = (
    "expected_value",
    "prob_best",
    "risk_adjusted",
    "soft_risk_adjusted",
)
CSV_PARAM_COLUMNS = (
    "sigma_min_init",
    "alpha_obs_init",
    "sigma_min_explore",
    "alpha_obs_explore",
    "fixation_cost",
    "saccade_cost",
    "action_beta",
    "stop_bias",
    "risk_lambda",
    "soft_utility_tau",
    "prob_best_terminal_scale",
)
CSV_LOSS_COLUMNS = (
    "loss_mode",
    "fixation_loss_weight",
    "stop_loss_weight",
    "choice_loss_weight",
)


def _derive_pipeline_prefix(path: str | Path) -> str:
    stem = Path(path).stem
    for suffix in ("_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _parse_utility_modes(text: str) -> list[str]:
    modes = [item.strip() for item in str(text).split(",") if item.strip()]
    if not modes:
        raise ValueError("utility_modes must not be empty.")
    unknown = [mode for mode in modes if mode not in UTILITY_MODE_CODES]
    if unknown:
        raise ValueError(f"unknown utility mode(s): {unknown}; valid={tuple(UTILITY_MODE_CODES)}")
    return modes


def _format_value(value: Any) -> object:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.12g}"
    return value


def _result_to_row(result: dict[str, Any], payload_path: Path, elapsed_seconds: float) -> dict[str, object]:
    params = dict(result["params"])
    fixed = dict(result["fixed"])
    row: dict[str, object] = {
        "utility_mode": result["utility_mode"],
        "nll": float(result["nll"]),
        "mean_nll": float(result["mean_nll"]),
        "n_actions": int(result["n_actions"]),
        "n_trials": int(result["n_trials"]),
        "optimizer": result["optimizer"],
        "n_restarts": int(result["n_restarts"]),
        "seed": int(result["seed"]),
        "n_jobs": int(result["n_jobs"]),
        "elapsed_seconds": float(elapsed_seconds),
        "payload_path": str(payload_path),
    }
    for key in CSV_PARAM_COLUMNS:
        if key == "prob_best_terminal_scale":
            row[key] = fixed.get(key, FIXED_PROB_BEST_TERMINAL_SCALE)
        else:
            row[key] = params.get(key, "")
    for key in (
        "mu_prior",
        "sigma_prior",
        "observation_samples",
        "observation_seed",
        "planning_seed",
        "mc_samples",
        "pcs_samples",
        "planning_depth",
        "execution_observation_mode",
        *CSV_LOSS_COLUMNS,
    ):
        row[key] = fixed[key]
    return row


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "utility_mode",
        "nll",
        "mean_nll",
        "n_actions",
        "n_trials",
        "optimizer",
        "n_restarts",
        "seed",
        "n_jobs",
        "elapsed_seconds",
        *CSV_PARAM_COLUMNS,
        "mu_prior",
        "sigma_prior",
        "observation_samples",
        "observation_seed",
        "planning_seed",
        "mc_samples",
        "pcs_samples",
        "planning_depth",
        "execution_observation_mode",
        *CSV_LOSS_COLUMNS,
        "payload_path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format_value(row.get(key, "")) for key in fieldnames})


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def run_fit_optimal_agent(args: argparse.Namespace) -> dict[str, Path]:
    joblib_path = Path(args.joblib_path)
    trials, source_metadata = load_subject_trials(joblib_path, trial_filter=args.trial_filter)
    if args.trial_limit is not None:
        limit = int(args.trial_limit)
        if limit <= 0:
            raise ValueError("trial_limit must be positive when provided.")
        trials = trials[:limit]
        source_metadata = dict(source_metadata)
        source_metadata["trial_limit"] = limit
        source_metadata["n_trials_after_limit"] = int(len(trials))

    prefix = _derive_pipeline_prefix(joblib_path)
    output_dir = Path(args.output_dir) / prefix
    output_dir.mkdir(parents=True, exist_ok=True)
    utility_modes = _parse_utility_modes(args.utility_modes)
    geom = build_geometry(float(args.l))

    if args.dry_run:
        dry_payload = {
            "joblib_path": str(joblib_path),
            "output_dir": str(output_dir),
            "utility_modes": utility_modes,
            "n_trials": len(trials),
            "fit_param_keys": {mode: optimal_fit_param_keys(mode) for mode in utility_modes},
            "bounds": OPTIMAL_FIT_BOUNDS,
            "fixed_prob_best_terminal_scale": FIXED_PROB_BEST_TERMINAL_SCALE,
        }
        print(json.dumps(dry_payload, ensure_ascii=False, indent=2, sort_keys=True))
        return {"output_dir": output_dir}

    rows: list[dict[str, object]] = []
    payload_paths: list[Path] = []
    total_start = time.perf_counter()
    for mode_idx, mode in enumerate(utility_modes):
        mode_start = time.perf_counter()
        print(
            f"[optimal-fit] mode={mode} trials={len(trials)} "
            f"n_jobs={args.n_jobs if args.n_jobs is not None else 'auto'} "
            f"restart={args.n_restarts}"
        )
        result = fit_optimal_policy(
            trials,
            geom,
            utility_mode=mode,
            mu_prior=float(args.mu_prior),
            sigma_prior=float(args.sigma_prior),
            observation_samples=int(args.observation_samples),
            observation_seed=int(args.observation_seed),
            planning_seed=int(args.planning_seed) + mode_idx,
            mc_samples=int(args.mc_samples),
            pcs_samples=int(args.pcs_samples),
            optimizer=str(args.optimizer),
            n_restarts=int(args.n_restarts),
            seed=int(args.seed) + mode_idx,
            n_jobs=args.n_jobs,
            parallel_backend=str(args.parallel_backend),
            loss_mode=str(args.loss_mode),
            fixation_loss_weight=float(args.fixation_loss_weight),
            stop_loss_weight=float(args.stop_loss_weight),
            choice_loss_weight=float(args.choice_loss_weight),
            verbose=bool(args.verbose),
        )
        elapsed = float(time.perf_counter() - mode_start)
        payload_path = output_dir / f"{prefix}_{mode}_optimal_fit.joblib"
        save_optimal_fit_payload(result, payload_path)
        payload_paths.append(payload_path)
        rows.append(_result_to_row(result, payload_path, elapsed))
        print(f"[optimal-fit] mode={mode} nll={result['nll']:.6f} mean_nll={result['mean_nll']:.6f}")
        print(f"wrote {payload_path}")

    csv_path = output_dir / f"{prefix}_optimal_fit_summary.csv"
    metadata_path = output_dir / f"{prefix}_optimal_fit_metadata.joblib"
    metadata_json_path = output_dir / f"{prefix}_optimal_fit_metadata.json"
    _write_csv(rows, csv_path)
    metadata = {
        "source": source_metadata,
        "output_dir": str(output_dir),
        "utility_modes": utility_modes,
        "fixed_prob_best_terminal_scale": FIXED_PROB_BEST_TERMINAL_SCALE,
        "bounds": OPTIMAL_FIT_BOUNDS,
        "args": {
            "l": float(args.l),
            "mu_prior": float(args.mu_prior),
            "sigma_prior": float(args.sigma_prior),
            "observation_samples": int(args.observation_samples),
            "observation_seed": int(args.observation_seed),
            "planning_seed": int(args.planning_seed),
            "mc_samples": int(args.mc_samples),
            "pcs_samples": int(args.pcs_samples),
            "optimizer": str(args.optimizer),
            "n_restarts": int(args.n_restarts),
            "seed": int(args.seed),
            "n_jobs": args.n_jobs,
            "parallel_backend": str(args.parallel_backend),
            "trial_filter": str(args.trial_filter),
            "trial_limit": args.trial_limit,
            "loss_mode": str(args.loss_mode),
            "fixation_loss_weight": float(args.fixation_loss_weight),
            "stop_loss_weight": float(args.stop_loss_weight),
            "choice_loss_weight": float(args.choice_loss_weight),
        },
        "elapsed_seconds": float(time.perf_counter() - total_start),
        "summary_path": str(csv_path),
        "payload_paths": [str(path) for path in payload_paths],
        "command": list(sys.argv),
    }
    joblib.dump(metadata, metadata_path, compress=3)
    _write_json(metadata, metadata_json_path)
    print(f"wrote {csv_path}")
    print(f"wrote {metadata_path}")
    print(f"wrote {metadata_json_path}")
    return {
        "output_dir": output_dir,
        "summary_path": csv_path,
        "metadata_path": metadata_path,
        "metadata_json_path": metadata_json_path,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit optimal-agent policy parameters to monkey fixation sequences."
    )
    parser.add_argument(
        "--joblib-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "Yaya_mask_clean.joblib",
        help="Cleaned subject/joblib DataFrame path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "optimal_agent_fit",
        help="Output root. Results are written under <output-dir>/<dataset-prefix>/.",
    )
    parser.add_argument(
        "--utility-modes",
        default=",".join(DEFAULT_UTILITY_MODES),
        help="Comma-separated utility modes to fit.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Which trials to use.",
    )
    parser.add_argument("--trial-limit", type=int, default=None, help="Optional prefix trial limit for smoke tests.")
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--mu-prior", type=float, default=3.5)
    parser.add_argument("--sigma-prior", type=float, default=10.0)
    parser.add_argument("--observation-samples", type=int, default=50)
    parser.add_argument("--observation-seed", type=int, default=1234)
    parser.add_argument("--planning-seed", type=int, default=0)
    parser.add_argument("--mc-samples", type=int, default=16)
    parser.add_argument("--pcs-samples", type=int, default=256)
    parser.add_argument("--optimizer", choices=OPTIMIZER_CHOICES, default="lbfgsb")
    parser.add_argument("--n-restarts", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss-mode", choices=tuple(OPTIMAL_FIT_LOSS_MODES), default="action_nll")
    parser.add_argument("--fixation-loss-weight", type=float, default=1.0)
    parser.add_argument("--stop-loss-weight", type=float, default=1.0)
    parser.add_argument("--choice-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Trial-chunk parallel jobs. Default uses all detected CPU cores.",
    )
    parser.add_argument("--parallel-backend", default=DEFAULT_PARALLEL_BACKEND)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        run_fit_optimal_agent(args)
    except ValueError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
