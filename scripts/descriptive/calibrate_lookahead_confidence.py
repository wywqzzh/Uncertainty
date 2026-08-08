#!/usr/bin/env python
"""Calibrate numerical accuracy and runtime of path-confidence Lookahead Q."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from uncertainty.model.descriptive.generative import (  # noqa: E402
    focal_lookahead_confidence_q_values,
)
from uncertainty.model.descriptive.params import normalize_model_spec  # noqa: E402
from uncertainty.task import build_geometry  # noqa: E402


DEFAULT_SEEDS = (20260719, 20260720, 20260721)


@dataclass(frozen=True)
class BeliefState:
    mu: np.ndarray
    sigma: np.ndarray


def parse_ints(value: str, name: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in str(value).split(",") if part.strip())
    if not values or any(item < 1 for item in values):
        raise ValueError(f"{name} must contain positive integers.")
    return values


def representative_belief_states(
    result: dict,
    count: int,
) -> tuple[BeliefState, ...]:
    trajectories = result["exploration"]["belief"]["belief_trajs"]
    states = [
        BeliefState(
            np.asarray(mu, dtype=np.float64),
            np.asarray(sigma, dtype=np.float64),
        )
        for trajectory in trajectories
        for mu, sigma in zip(
            trajectory["mu_traj"], trajectory["sigma_traj"], strict=True
        )
    ]
    if not states:
        raise ValueError("The fit result contains no belief states.")
    if count < 1:
        raise ValueError("state count must be >= 1.")
    indices = np.linspace(0, len(states) - 1, min(count, len(states)), dtype=np.int64)
    return tuple(states[int(index)] for index in indices)


def confidence_spec(
    base_spec: dict,
    samples: int,
    seed: int,
    quadrature_order: int,
) -> dict:
    return normalize_model_spec(
        {
            **base_spec,
            "exploration_policy": "lookahead_focal",
            "lookahead_objective": "path_confidence",
            "lookahead_confidence_samples": int(samples),
            "lookahead_confidence_seed": int(seed),
            "lookahead_quadrature_order": int(quadrature_order),
        }
    )


def evaluate_q(
    states: tuple[BeliefState, ...],
    geom: dict,
    params: dict,
    spec: dict,
) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    values = np.vstack(
        [
            focal_lookahead_confidence_q_values(
                state.mu,
                state.sigma,
                geom,
                params,
                spec,
            )
            for state in states
        ]
    )
    elapsed = time.perf_counter() - started
    return values, elapsed / len(states)


def median_rank_correlation(candidate: np.ndarray, reference: np.ndarray) -> float:
    correlations = []
    for candidate_row, reference_row in zip(candidate, reference, strict=True):
        correlation = float(spearmanr(candidate_row, reference_row).statistic)
        correlations.append(correlation if np.isfinite(correlation) else 1.0)
    return float(np.median(correlations))


def summarize_candidate(candidate: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    rank_correlation = median_rank_correlation(candidate, reference)
    top_agreement = float(np.mean(np.argmax(candidate, axis=1) == np.argmax(reference, axis=1)))
    mean_absolute_error = float(np.mean(np.abs(candidate - reference)))
    return rank_correlation, top_agreement, mean_absolute_error


def cross_seed_top_agreement(values: tuple[np.ndarray, ...]) -> float:
    top_actions = np.stack([np.argmax(item, axis=1) for item in values], axis=1)
    return float(np.mean(np.all(top_actions == top_actions[:, :1], axis=1)))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-path", type=Path, required=True)
    parser.add_argument("--states", type=int, default=24)
    parser.add_argument("--samples", default="64,128,256,512")
    parser.add_argument("--quadrature-orders", default="5,7")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--reference-samples", type=int, default=4096)
    parser.add_argument("--reference-quadrature-order", type=int, default=11)
    parser.add_argument("--reference-seed", type=int, default=20260719)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    samples = parse_ints(args.samples, "samples")
    quadrature_orders = parse_ints(args.quadrature_orders, "quadrature orders")
    seeds = parse_ints(args.seeds, "seeds")
    result = joblib.load(args.result_path)
    params = dict(result["exploration"]["params"])
    base_spec = dict(result["run"]["model_spec"])
    states = representative_belief_states(result, args.states)
    geom = build_geometry(float(result["run"].get("l", 1.0)))

    reference_spec = confidence_spec(
        base_spec,
        args.reference_samples,
        args.reference_seed,
        args.reference_quadrature_order,
    )
    reference, reference_seconds = evaluate_q(
        states, geom, params, reference_spec
    )
    print(
        f"Reference K={args.reference_samples} GH={args.reference_quadrature_order} "
        f"seed={args.reference_seed}: {reference_seconds:.6f} s/state",
        flush=True,
    )
    print(
        "K  GH  median_spearman  top_agreement  mean_abs_error  "
        "cross_seed_top  seconds_per_state",
        flush=True,
    )
    for sample_count in samples:
        for quadrature_order in quadrature_orders:
            seed_values: list[np.ndarray] = []
            metrics: list[tuple[float, float, float]] = []
            timings: list[float] = []
            for seed in seeds:
                spec = confidence_spec(
                    base_spec, sample_count, seed, quadrature_order
                )
                values, seconds = evaluate_q(states, geom, params, spec)
                seed_values.append(values)
                metrics.append(summarize_candidate(values, reference))
                timings.append(seconds)
            metric_array = np.asarray(metrics, dtype=np.float64)
            print(
                f"{sample_count:<3d} {quadrature_order:<3d} "
                f"{np.median(metric_array[:, 0]):>15.6f} "
                f"{np.mean(metric_array[:, 1]):>14.6f} "
                f"{np.mean(metric_array[:, 2]):>14.6f} "
                f"{cross_seed_top_agreement(tuple(seed_values)):>14.6f} "
                f"{np.mean(timings):>17.6f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
