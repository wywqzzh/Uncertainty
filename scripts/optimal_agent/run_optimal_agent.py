# ============================================================================
# run_optimal_agent.py — Run the optimal active-fixation POMDP agent
# ============================================================================

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

DEFAULT_AGENT_PARAMS = {
    "mu_prior": 3.5,
    "sigma_prior": 5.0,
    "sigma_min_init": 0.946,
    "alpha_obs_init": 4.899,
    "sigma_min_explore": 3.0,
    "alpha_obs_explore": 2.327,
}

DEFAULT_PLANNING_CONFIG = {
    "fixation_cost": 0.05,
    "saccade_cost": 0.0,
    "max_steps": 8,
    "planning_depth": 1,
    "mc_samples": 64,
    "expectation_mode": "mc",
    "execution_observation_mode": "sampled_mean",
    "execution_observation_samples": 1,
    "utility_mode": "expected_value",
    "beta_utility_v": 1.0,
    "beta_utility_u": 0.0,
    "soft_utility_tau": 1.0,
    "pcs_samples": 256,
    "prob_best_terminal_scale": 10.0,
}

from uncertainty.model.optimal_agent.generative import (  # noqa: E402
    normalize_agent_params,
    normalize_planning_config,
    planning_config_suffix,
    run_optimal_batch,
    run_optimal_trial,
)
from uncertainty.task import NODE_COUNT, build_geometry  # noqa: E402
from uncertainty.data.trials import load_subject_trials  # noqa: E402


def _derive_pipeline_prefix(path: str | Path) -> str:
    stem = Path(path).stem
    for suffix in ("_clean", "_merged"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _path_reward(node_rewards: np.ndarray, path: tuple[int, int, int]) -> float:
    rewards = np.asarray(node_rewards, dtype=np.float64)
    if rewards.shape != (NODE_COUNT,):
        raise ValueError(f"node_rewards must have shape ({NODE_COUNT},), got {rewards.shape}.")
    return float(sum(float(rewards[node - 1]) for node in path))


def _best_path_from_values(values: np.ndarray, legal_paths: list[tuple[int, int, int]]) -> tuple[int, tuple[int, int, int]]:
    idx = int(np.argmax(np.asarray(values, dtype=np.float64)))
    return idx, tuple(int(node) for node in legal_paths[idx])


def _oracle_path(node_rewards: np.ndarray, legal_paths: list[tuple[int, int, int]]) -> tuple[tuple[int, int, int], float]:
    path_values = np.array([_path_reward(node_rewards, path) for path in legal_paths], dtype=np.float64)
    _, path = _best_path_from_values(path_values, legal_paths)
    return path, _path_reward(node_rewards, path)


def _format_path(path: tuple[int, int, int]) -> str:
    return "-".join(str(int(node)) for node in path)


def build_config_from_args(args: argparse.Namespace) -> dict[str, object]:
    return normalize_planning_config(
        {
            "fixation_cost": args.fixation_cost,
            "saccade_cost": args.saccade_cost,
            "max_steps": args.max_steps,
            "planning_depth": args.planning_depth,
            "mc_samples": args.mc_samples,
            "expectation_mode": args.expectation_mode,
            "execution_observation_mode": args.execution_observation_mode,
            "execution_observation_samples": args.execution_observation_samples,
            "utility_mode": args.utility_mode,
            "beta_utility_v": args.beta_utility_v,
            "beta_utility_u": args.beta_utility_u,
            "soft_utility_tau": args.soft_utility_tau,
            "pcs_samples": args.pcs_samples,
            "prob_best_terminal_scale": args.prob_best_terminal_scale,
            "allow_revisit": args.allow_revisit,
        }
    )


def build_agent_params_from_args(args: argparse.Namespace) -> dict[str, float]:
    return normalize_agent_params(
        {
            "mu_prior": args.mu_prior,
            "sigma_prior": args.sigma_prior,
            "sigma_min_init": args.sigma_min_init,
            "alpha_obs_init": args.alpha_obs_init,
            "sigma_min_explore": args.sigma_min_explore,
            "alpha_obs_explore": args.alpha_obs_explore,
        }
    )


def _build_summary_rows(results: list[dict[str, Any]], geom: dict) -> list[dict[str, object]]:
    legal_paths = [tuple(int(node) for node in path) for path in geom["legal_paths"]]
    rows: list[dict[str, object]] = []
    for result in results:
        node_rewards = np.asarray(result["node_rewards"], dtype=np.float64)
        chosen_path = tuple(int(node) for node in result["chosen_path"])
        oracle_path, oracle_reward = _oracle_path(node_rewards, legal_paths)
        no_look_idx, no_look_path = _best_path_from_values(result["mu_path_traj"][0], legal_paths)
        del no_look_idx
        no_look_reward = _path_reward(node_rewards, no_look_path)
        rows.append(
            {
                "trial_id": int(result["trial_id"]),
                "repeat": int(result["repeat"]),
                "n_fixations": int(len(result["fixation_seq"])),
                "forced_stop": int(bool(result["forced_stop"])),
                "chosen_path": _format_path(chosen_path),
                "reward": f"{float(result['reward']):.12g}",
                "utility": f"{float(result['utility']):.12g}",
                "oracle_path": _format_path(oracle_path),
                "oracle_reward": f"{oracle_reward:.12g}",
                "is_oracle": int(chosen_path == oracle_path),
                "no_look_path": _format_path(no_look_path),
                "no_look_reward": f"{no_look_reward:.12g}",
            }
        )
    return rows


def _write_summary(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "trial_id",
        "repeat",
        "n_fixations",
        "forced_stop",
        "chosen_path",
        "reward",
        "utility",
        "oracle_path",
        "oracle_reward",
        "is_oracle",
        "no_look_path",
        "no_look_reward",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _chunk_indexed_trials(
    trials: list[dict[str, Any]],
    n_chunks: int,
) -> list[list[tuple[int, dict[str, Any]]]]:
    """Split indexed trials into roughly balanced non-empty chunks."""
    chunks = [[] for _ in range(max(1, int(n_chunks)))]
    for trial_index, trial in enumerate(trials):
        chunks[trial_index % len(chunks)].append((trial_index, trial))
    return [chunk for chunk in chunks if chunk]


def _run_optimal_chunk(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Run one chunk of trials in a worker process.

    Parallel execution uses one deterministic RNG per ``(seed, repeat, trial_id)``,
    so results are reproducible and independent of worker scheduling order.
    """
    indexed_trials = payload["indexed_trials"]
    geom = payload["geom"]
    agent_params = payload["agent_params"]
    config = payload["config"]
    seed = int(payload["seed"])
    repeat = int(payload["repeat"])
    max_steps_mode = str(payload["max_steps_mode"])

    chunk_results: list[dict[str, Any]] = []
    for trial_index, trial in indexed_trials:
        trial_id = int(trial["trial_id"])
        step_limit = (
            len(trial.get("fixation_seq", ()))
            if max_steps_mode == "observed"
            else int(config["max_steps"])
        )
        rng = np.random.default_rng(np.random.SeedSequence([seed, repeat, trial_id]))
        result = run_optimal_trial(
            trial["node_rewards"],
            geom,
            agent_params,
            config,
            rng,
            max_steps=step_limit,
        )
        result["trial_id"] = trial_id
        result["trial_index"] = int(trial_index)
        result["repeat"] = repeat
        result["max_steps_used"] = int(step_limit)
        chunk_results.append(result)
    return chunk_results


def run_optimal_batch_parallel(
    trials: list[dict[str, Any]],
    geom: dict,
    agent_params: dict[str, float],
    config: dict[str, object],
    *,
    seed: int,
    n_repeats: int,
    max_steps_mode: str,
    max_workers: int,
) -> list[dict[str, Any]]:
    """Run optimal-agent trials in parallel over trial chunks."""
    workers = int(max_workers)
    if workers <= 1:
        return run_optimal_batch(
            trials,
            geom,
            agent_params,
            config,
            seed=int(seed),
            n_repeats=int(n_repeats),
            max_steps_mode=max_steps_mode,
        )
    repeats = int(n_repeats)
    if repeats < 0:
        raise ValueError(f"n_repeats must be non-negative, got {repeats}.")
    mode = str(max_steps_mode).lower()
    if mode not in {"fixed", "observed"}:
        raise ValueError("max_steps_mode must be 'fixed' or 'observed'.")

    chunks = _chunk_indexed_trials(trials, min(workers, max(1, len(trials))))
    tasks: list[dict[str, Any]] = []
    for repeat in range(repeats):
        for chunk in chunks:
            tasks.append(
                {
                    "indexed_trials": chunk,
                    "geom": geom,
                    "agent_params": agent_params,
                    "config": config,
                    "seed": int(seed),
                    "repeat": int(repeat),
                    "max_steps_mode": mode,
                }
            )

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_run_optimal_chunk, task) for task in tasks]
        for future in as_completed(futures):
            results.extend(future.result())

    results.sort(key=lambda result: (int(result["repeat"]), int(result["trial_index"])))
    return results


def run_optimal_agent(args: argparse.Namespace) -> dict[str, Path]:
    config = build_config_from_args(args)
    agent_params = build_agent_params_from_args(args)
    joblib_path = Path(args.joblib_path)
    trials, source_metadata = load_subject_trials(
        joblib_path,
        trial_filter=args.trial_filter,
    )
    geom = build_geometry(l=float(args.l))
    output_dir = Path(args.output_dir) / planning_config_suffix(config, agent_params)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = _derive_pipeline_prefix(joblib_path)
    summary_path = Path(args.summary_path) if args.summary_path is not None else output_dir / f"{prefix}_optimal_agent_summary.csv"
    payload_path = output_dir / f"{prefix}_optimal_agent_results.joblib"
    metadata_path = output_dir / f"{prefix}_optimal_agent_metadata.joblib"

    start = time.perf_counter()
    max_workers = int(getattr(args, "max_workers", 1))
    results = run_optimal_batch_parallel(
        trials,
        geom,
        agent_params,
        config,
        seed=int(args.seed),
        n_repeats=int(args.n_repeats),
        max_steps_mode=args.max_steps_mode,
        max_workers=max_workers,
    )
    elapsed = float(time.perf_counter() - start)
    rows = _build_summary_rows(results, geom)
    _write_summary(rows, summary_path)

    metadata = {
        "source": source_metadata,
        "agent_params": agent_params,
        "config": config,
        "model_spec": None,
        "seed": int(args.seed),
        "n_repeats": int(args.n_repeats),
        "max_workers": max_workers,
        "max_steps_mode": str(args.max_steps_mode),
        "l": float(args.l),
        "command": list(sys.argv),
        "elapsed_seconds": elapsed,
    }
    joblib.dump(
        {
            "metadata": metadata,
            "agent_params": agent_params,
            "config": config,
            "results": results,
            "summary_rows": rows,
        },
        payload_path,
        compress=3,
    )
    joblib.dump(metadata, metadata_path, compress=3)
    print(f"wrote {payload_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {metadata_path}")
    return {
        "payload_path": payload_path,
        "summary_path": summary_path,
        "metadata_path": metadata_path,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the optimal active-fixation POMDP agent.")
    parser.add_argument(
        "--joblib-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "Xixi_clean.joblib",
        help="Cleaned subject/joblib DataFrame path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "optimal_agent",
        help="Directory for optimal-agent outputs.",
    )
    parser.add_argument(
        "--trial-filter",
        choices=("all", "correct_only"),
        default="all",
        help="Which trials to run.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--l", type=float, default=1.0)
    parser.add_argument("--mu-prior", type=float, default=DEFAULT_AGENT_PARAMS["mu_prior"])
    parser.add_argument("--sigma-prior", type=float, default=DEFAULT_AGENT_PARAMS["sigma_prior"])
    parser.add_argument("--sigma-min-init", type=float, default=DEFAULT_AGENT_PARAMS["sigma_min_init"])
    parser.add_argument("--alpha-obs-init", type=float, default=DEFAULT_AGENT_PARAMS["alpha_obs_init"])
    parser.add_argument("--sigma-min-explore", type=float, default=DEFAULT_AGENT_PARAMS["sigma_min_explore"])
    parser.add_argument("--alpha-obs-explore", type=float, default=DEFAULT_AGENT_PARAMS["alpha_obs_explore"])
    parser.add_argument("--fixation-cost", type=float, default=DEFAULT_PLANNING_CONFIG["fixation_cost"])
    parser.add_argument("--saccade-cost", type=float, default=DEFAULT_PLANNING_CONFIG["saccade_cost"])
    parser.add_argument("--max-steps", type=int, default=DEFAULT_PLANNING_CONFIG["max_steps"])
    parser.add_argument("--max-steps-mode", choices=("fixed", "observed"), default="fixed")
    parser.add_argument("--planning-depth", type=int, default=DEFAULT_PLANNING_CONFIG["planning_depth"])
    parser.add_argument("--mc-samples", type=int, default=DEFAULT_PLANNING_CONFIG["mc_samples"])
    parser.add_argument("--n-repeats", type=int, default=1)
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of worker processes for trial-level parallel execution. Default keeps the original sequential path.",
    )
    parser.add_argument("--expectation-mode", choices=("mc", "mean"), default=DEFAULT_PLANNING_CONFIG["expectation_mode"])
    parser.add_argument(
        "--execution-observation-mode",
        choices=("sampled_mean", "oracle"),
        default=DEFAULT_PLANNING_CONFIG["execution_observation_mode"],
        help="sampled_mean: average M noisy observations before update (default; M=1 equals old noisy); oracle: execute with true reward.",
    )
    parser.add_argument(
        "--execution-observation-samples",
        type=int,
        default=DEFAULT_PLANNING_CONFIG["execution_observation_samples"],
        help="Number of noisy observations averaged per fixation when execution-observation-mode=sampled_mean.",
    )
    parser.add_argument(
        "--utility-mode",
        choices=("expected_value", "prob_best", "risk_adjusted", "soft_risk_adjusted"),
        default=DEFAULT_PLANNING_CONFIG["utility_mode"],
        help="Terminal utility function used for planning and final path selection.",
    )
    parser.add_argument(
        "--beta-utility-v",
        type=float,
        default=DEFAULT_PLANNING_CONFIG["beta_utility_v"],
        help="Value weight for risk_adjusted/soft_risk_adjusted utility.",
    )
    parser.add_argument(
        "--beta-utility-u",
        type=float,
        default=DEFAULT_PLANNING_CONFIG["beta_utility_u"],
        help="Uncertainty penalty for risk_adjusted/soft_risk_adjusted utility (positive = risk averse).",
    )
    parser.add_argument(
        "--soft-utility-tau",
        type=float,
        default=DEFAULT_PLANNING_CONFIG["soft_utility_tau"],
        help="Temperature for soft_risk_adjusted terminal utility.",
    )
    parser.add_argument(
        "--pcs-samples",
        type=int,
        default=DEFAULT_PLANNING_CONFIG["pcs_samples"],
        help="Number of MC samples for prob_best PCS estimation.",
    )
    parser.add_argument(
        "--prob-best-terminal-scale",
        type=float,
        default=DEFAULT_PLANNING_CONFIG["prob_best_terminal_scale"],
        help="Multiplier applied to prob_best terminal utility.",
    )
    parser.add_argument("--allow-revisit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--summary-path", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        config = build_config_from_args(args)
        agent_params = build_agent_params_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print({"agent_params": agent_params, "config": config})
        return 0
    run_optimal_agent(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
