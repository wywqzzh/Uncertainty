#!/usr/bin/env python
"""Validate path-confidence lookahead through softmax probabilities and NLL."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from uncertainty.model.descriptive.fitting import (  # noqa: E402
    _path_confidence_advantages_numpy,
)
from uncertainty.model.descriptive.generative import (  # noqa: E402
    _observation_noise_sq,
    build_exploration_bias_vector,
    center_choice_feature,
    focal_confidence_integration_rule,
    softmax,
)
from uncertainty.model.descriptive.params import (  # noqa: E402
    DESCRIPTIVE_SIGMA_MAX_CAP,
    get_update_params,
    normalize_model_spec,
)
from uncertainty.paths import EXPLORATION_DIR, processed_data_path  # noqa: E402
from uncertainty.task import NODE_COUNT, build_geometry  # noqa: E402


DEFAULT_DATASETS = (
    "Yaya_mask",
    "eyeMovement_Yaya_20sessions",
    "Xixi",
    "Xixi_new",
)
DEFAULT_GROUPS = ("lookahead", "lookahead_forget")
DEFAULT_VARIANTS = ("no_side", "no_switch", "no_side_switch")
DEFAULT_SEEDS = (20260719, 20260720, 20260721)


@dataclass(frozen=True)
class DecisionState:
    mu: np.ndarray
    sigma: np.ndarray
    current_fixation: int
    target_index: int


@dataclass(frozen=True)
class Cell:
    group: str
    variant: str
    dataset: str
    result_path: Path
    n_predictions: int

    @property
    def label(self) -> str:
        return f"{self.group}/{self.variant}/{self.dataset}"


@dataclass(frozen=True)
class CellMetrics:
    label: str
    sample_count: int
    quadrature_order: int
    seed: int
    n_states: int
    n_predictions: int
    mean_delta_nll: float
    estimated_total_delta_nll: float
    mean_abs_target_logprob_delta: float
    mean_probability_l1: float
    p95_probability_l1: float
    probability_top_agreement: float
    advantage_top_agreement: float
    seconds_per_state: float


def parse_csv(value: str) -> tuple[str, ...]:
    items = tuple(part.strip() for part in str(value).split(",") if part.strip())
    if not items:
        raise ValueError("Expected at least one comma-separated item.")
    return items


def parse_ints(value: str, name: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in str(value).split(",") if part.strip())
    if not values or any(item < 1 for item in values):
        raise ValueError(f"{name} must contain positive integers.")
    return values


def confidence_spec(base_spec: dict, samples: int, seed: int, gh_order: int) -> dict:
    return normalize_model_spec(
        {
            **base_spec,
            "exploration_policy": "lookahead_focal",
            "lookahead_objective": "path_confidence",
            "lookahead_confidence_samples": int(samples),
            "lookahead_confidence_seed": int(seed),
            "lookahead_quadrature_order": int(gh_order),
        }
    )


def result_files_for_cell(group: str, variant: str, dataset: str) -> list[Path]:
    directory = (
        EXPLORATION_DIR
        / "02_predict_single"
        / str(group)
        / "data"
        / str(variant)
        / str(dataset)
    )
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing result directory: {directory}")
    paths = sorted(directory.glob("*.joblib"))
    if not paths:
        raise FileNotFoundError(f"No joblib results found in {directory}")
    return paths


def representative_result_cell(
    group: str,
    variant: str,
    dataset: str,
    *,
    selection: str,
    rank_limit: int,
) -> Cell:
    paths = result_files_for_cell(group, variant, dataset)
    mode = str(selection).strip().lower()
    if mode == "first":
        path = paths[0]
        result = joblib.load(path)
        n_predictions = int(result["dataset"]["n_exploration_predictions"])
    elif mode == "best":
        selected_paths = paths[: max(1, int(rank_limit))]
        scores = [
            analysis.load_fit_rank((dataset, path))
            for path in selected_paths
        ]
        best = analysis.select_top_scores(scores, 1)[0]
        path = Path(best.path)
        if best.n_predictions is None:
            result = joblib.load(path)
            n_predictions = int(result["dataset"]["n_exploration_predictions"])
        else:
            n_predictions = int(best.n_predictions)
    else:
        raise ValueError("selection must be 'first' or 'best'.")
    return Cell(
        group=str(group),
        variant=str(variant),
        dataset=str(dataset),
        result_path=Path(path),
        n_predictions=n_predictions,
    )


def trial_fixations_by_id(dataset: str) -> dict[int, list[int]]:
    df = joblib.load(processed_data_path(dataset))
    if "trial_uid" not in df.columns or "fixation_seq" not in df.columns:
        raise ValueError(f"{dataset} must contain trial_uid and fixation_seq columns.")
    return {
        int(row.trial_uid): [int(node) for node in row.fixation_seq]
        for row in df.itertuples(index=False)
    }


def collect_decision_states(
    result: dict,
    dataset: str,
    count: int,
) -> tuple[DecisionState, ...]:
    if int(count) < 1:
        raise ValueError("count must be positive.")
    spec = normalize_model_spec(result["run"].get("model_spec"))
    prediction_start = 1 if spec["first_fixation_mode"] == "condition" else 0
    fixations_by_id = trial_fixations_by_id(dataset)
    states: list[DecisionState] = []
    for trajectory in result["exploration"]["belief"]["belief_trajs"]:
        trial_id = int(trajectory["trial_id"])
        fixation_seq = fixations_by_id[trial_id]
        mu_traj = np.asarray(trajectory["mu_traj"], dtype=np.float64)
        sigma_traj = np.asarray(trajectory["sigma_traj"], dtype=np.float64)
        fix_prob_seq = trajectory["fix_prob_seq"]
        expected_len = max(len(fixation_seq) - prediction_start, 0)
        if len(fix_prob_seq) != expected_len:
            raise ValueError(
                f"Prediction alignment mismatch for trial {trial_id}: "
                f"{len(fix_prob_seq)} vs {expected_len}."
            )
        for pred_idx in range(expected_len):
            step_idx = prediction_start + pred_idx
            current = 0 if step_idx == 0 else int(fixation_seq[step_idx - 1])
            target = int(fixation_seq[step_idx]) - 1
            states.append(
                DecisionState(
                    mu=np.asarray(mu_traj[step_idx], dtype=np.float64).copy(),
                    sigma=np.asarray(sigma_traj[step_idx], dtype=np.float64).copy(),
                    current_fixation=current,
                    target_index=target,
                )
            )
    if not states:
        raise ValueError(f"No prediction states found for {dataset}.")
    indices = np.linspace(0, len(states) - 1, min(int(count), len(states)), dtype=np.int64)
    return tuple(states[int(index)] for index in indices)


def noise_sq_explore(params: dict, spec: dict, geom: dict) -> np.ndarray:
    update_params = get_update_params(params, "explore", spec)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    output = np.empty((NODE_COUNT + 1, NODE_COUNT), dtype=np.float64)
    output[0] = np.nan
    for fixation_node in range(1, NODE_COUNT + 1):
        output[fixation_node] = _observation_noise_sq(
            fixation_node,
            dist_matrix,
            update_params,
            float(spec.get("sigma_max_cap", DESCRIPTIVE_SIGMA_MAX_CAP)),
        )
    return output


def state_arrays(states: tuple[DecisionState, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = np.vstack([state.mu for state in states]).astype(np.float64)
    sigma = np.vstack([state.sigma for state in states]).astype(np.float64)
    current = np.asarray([state.current_fixation for state in states], dtype=np.int64)
    targets = np.asarray([state.target_index for state in states], dtype=np.int64)
    return mu, sigma, current, targets


def evaluate_advantages(
    states: tuple[DecisionState, ...],
    params: dict,
    spec: dict,
    geom: dict,
    samples: int,
    seed: int,
    gh_order: int,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    eval_spec = confidence_spec(spec, samples, seed, gh_order)
    standard_normal, gh_nodes, gh_weights = focal_confidence_integration_rule(
        int(samples), int(seed), int(gh_order)
    )
    mu, sigma, _, _ = state_arrays(states)
    noise_sq = noise_sq_explore(params, eval_spec, geom)
    advantages = np.empty((len(states), NODE_COUNT), dtype=np.float64)
    started = time.perf_counter()
    chunk_size = max(1, int(batch_size))
    for start in range(0, len(states), chunk_size):
        end = min(start + chunk_size, len(states))
        advantages[start:end] = _path_confidence_advantages_numpy(
            mu[start:end],
            sigma[start:end],
            noise_sq,
            np.asarray(geom["path_indices"], dtype=np.int64),
            float(params["sigma_prior"]),
            float(params.get("retention", 1.0)),
            bool(eval_spec.get("forgetting", False)),
            0,  # expected observation mode
            int(eval_spec.get("observation_samples", 1)),
            standard_normal,
            gh_nodes,
            gh_weights,
        )
    elapsed = time.perf_counter() - started
    return advantages, elapsed / float(len(states))


def probabilities_from_advantages(
    advantages: np.ndarray,
    states: tuple[DecisionState, ...],
    params: dict,
    spec: dict,
    geom: dict,
) -> np.ndarray:
    _, _, current_fixations, _ = state_arrays(states)
    dist_matrix = np.asarray(geom["dist_matrix"], dtype=np.float64)
    side_left = np.asarray(geom["side_left_mask"], dtype=np.float64)
    position_class = np.asarray(geom["position_class_index"], dtype=np.int64)
    signed_tree = np.asarray(geom["signed_tree_distance"], dtype=np.float64)
    probabilities = np.empty_like(advantages)
    for row, current in enumerate(current_fixations):
        distances = np.asarray(dist_matrix[int(current), 1:15], dtype=np.float64)
        distances = center_choice_feature(distances) if spec.get("use_distance", True) else np.zeros(NODE_COUNT)
        bias = build_exploration_bias_vector(
            int(current),
            side_left,
            position_class,
            float(params.get("beta_side", 0.0)),
            float(params.get("beta_switch", 0.0)),
            float(params.get("beta_class1", 0.0)),
            float(params.get("beta_class2", 0.0)),
            float(params.get("beta_class3", 0.0)),
            spec,
            beta_tree=float(params.get("beta_tree", 0.0)),
            signed_tree_distance=signed_tree,
        )
        logits = (
            float(params["beta_q"]) * advantages[row]
            - float(params.get("beta_d", 0.0)) * distances
            + bias
        )
        probabilities[row] = softmax(logits)
    return probabilities


def nll_from_probabilities(probabilities: np.ndarray, targets: np.ndarray) -> float:
    target_prob = probabilities[np.arange(probabilities.shape[0]), targets]
    return float(-np.sum(np.log(np.clip(target_prob, 1e-300, 1.0))))


def evaluate_cell_candidate(
    cell: Cell,
    states: tuple[DecisionState, ...],
    result: dict,
    geom: dict,
    reference_advantages: np.ndarray,
    reference_probabilities: np.ndarray,
    reference_nll: float,
    sample_count: int,
    quadrature_order: int,
    seed: int,
    batch_size: int,
) -> CellMetrics:
    params = dict(result["exploration"]["params"])
    spec = normalize_model_spec(result["run"].get("model_spec"))
    candidate_advantages, seconds_per_state = evaluate_advantages(
        states,
        params,
        spec,
        geom,
        sample_count,
        seed,
        quadrature_order,
        batch_size,
    )
    candidate_probabilities = probabilities_from_advantages(
        candidate_advantages, states, params, spec, geom
    )
    _, _, _, targets = state_arrays(states)
    candidate_nll = nll_from_probabilities(candidate_probabilities, targets)
    target_ref = reference_probabilities[np.arange(len(states)), targets]
    target_candidate = candidate_probabilities[np.arange(len(states)), targets]
    probability_l1 = np.sum(
        np.abs(candidate_probabilities - reference_probabilities),
        axis=1,
    )
    mean_delta = (candidate_nll - reference_nll) / float(len(states))
    return CellMetrics(
        label=cell.label,
        sample_count=int(sample_count),
        quadrature_order=int(quadrature_order),
        seed=int(seed),
        n_states=len(states),
        n_predictions=cell.n_predictions,
        mean_delta_nll=float(mean_delta),
        estimated_total_delta_nll=float(mean_delta * cell.n_predictions),
        mean_abs_target_logprob_delta=float(
            np.mean(
                np.abs(
                    np.log(np.clip(target_candidate, 1e-300, 1.0))
                    - np.log(np.clip(target_ref, 1e-300, 1.0))
                )
            )
        ),
        mean_probability_l1=float(np.mean(probability_l1)),
        p95_probability_l1=float(np.percentile(probability_l1, 95.0)),
        probability_top_agreement=float(
            np.mean(
                np.argmax(candidate_probabilities, axis=1)
                == np.argmax(reference_probabilities, axis=1)
            )
        ),
        advantage_top_agreement=float(
            np.mean(
                np.argmax(candidate_advantages, axis=1)
                == np.argmax(reference_advantages, axis=1)
            )
        ),
        seconds_per_state=float(seconds_per_state),
    )


def format_metrics_table(metrics: list[CellMetrics]) -> str:
    lines = [
        "K GH seed group/variant/dataset n_state dNLL_per_pred est_dNLL_total "
        "abs_target_logp prob_L1 prob_L1_p95 prob_top adv_top sec_state"
    ]
    for item in metrics:
        lines.append(
            f"{item.sample_count:<5d} {item.quadrature_order:<2d} {item.seed:<10d} "
            f"{item.label:<54s} {item.n_states:<7d} "
            f"{item.mean_delta_nll: .6g} {item.estimated_total_delta_nll: .6g} "
            f"{item.mean_abs_target_logprob_delta: .6g} "
            f"{item.mean_probability_l1: .6g} {item.p95_probability_l1: .6g} "
            f"{item.probability_top_agreement: .4f} "
            f"{item.advantage_top_agreement: .4f} "
            f"{item.seconds_per_state: .4f}"
        )
    return "\n".join(lines)


def format_summary_table(metrics: list[CellMetrics]) -> str:
    grouped: dict[tuple[int, int], list[CellMetrics]] = {}
    for item in metrics:
        grouped.setdefault((item.sample_count, item.quadrature_order), []).append(item)
    lines = [
        "K GH n_eval median_abs_est_dNLL p90_abs_est_dNLL "
        "median_prob_L1 p90_prob_L1 median_prob_top median_adv_top sec_state_mean"
    ]
    for (sample_count, gh_order), items in sorted(grouped.items()):
        abs_est = np.asarray(
            [abs(item.estimated_total_delta_nll) for item in items], dtype=np.float64
        )
        prob_l1 = np.asarray([item.mean_probability_l1 for item in items], dtype=np.float64)
        prob_top = np.asarray([item.probability_top_agreement for item in items], dtype=np.float64)
        adv_top = np.asarray([item.advantage_top_agreement for item in items], dtype=np.float64)
        seconds = np.asarray([item.seconds_per_state for item in items], dtype=np.float64)
        lines.append(
            f"{sample_count:<5d} {gh_order:<2d} {len(items):<6d} "
            f"{np.median(abs_est): .6g} {np.percentile(abs_est, 90.0): .6g} "
            f"{np.median(prob_l1): .6g} {np.percentile(prob_l1, 90.0): .6g} "
            f"{np.median(prob_top): .4f} {np.median(adv_top): .4f} "
            f"{np.mean(seconds): .4f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--groups", default=",".join(DEFAULT_GROUPS))
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    parser.add_argument("--states-per-cell", type=int, default=12)
    parser.add_argument("--samples", default="512,1024,2048")
    parser.add_argument("--quadrature-orders", default="7,9")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--reference-samples", type=int, default=4096)
    parser.add_argument("--reference-quadrature-order", type=int, default=11)
    parser.add_argument("--reference-seed", type=int, default=20260719)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--result-selection",
        choices=("first", "best"),
        default="first",
        help="Use the first existing result per cell, or rank joblibs and use the best.",
    )
    parser.add_argument(
        "--rank-limit",
        type=int,
        default=20,
        help="Maximum number of joblibs loaded per cell when --result-selection=best.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=EXPLORATION_DIR
        / "02_predict_single"
        / "figs"
        / "lookahead_confidence_downstream_validation.txt",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = parse_csv(args.datasets)
    groups = parse_csv(args.groups)
    variants = parse_csv(args.variants)
    samples = parse_ints(args.samples, "samples")
    quadrature_orders = parse_ints(args.quadrature_orders, "quadrature_orders")
    seeds = parse_ints(args.seeds, "seeds")
    geom = build_geometry(1.0)
    cells = [
        representative_result_cell(
            group,
            variant,
            dataset,
            selection=args.result_selection,
            rank_limit=args.rank_limit,
        )
        for group in groups
        for variant in variants
        for dataset in datasets
    ]
    all_metrics: list[CellMetrics] = []
    report_lines = [
        "Path-confidence lookahead downstream validation",
        f"cells={len(cells)} states_per_cell={args.states_per_cell}",
        (
            f"reference K={args.reference_samples} "
            f"GH={args.reference_quadrature_order} seed={args.reference_seed}"
        ),
        "",
    ]
    for cell in cells:
        print(f"[validate] {cell.label}", flush=True)
        result = joblib.load(cell.result_path)
        params = dict(result["exploration"]["params"])
        spec = normalize_model_spec(result["run"].get("model_spec"))
        states = collect_decision_states(result, cell.dataset, args.states_per_cell)
        reference_advantages, reference_seconds = evaluate_advantages(
            states,
            params,
            spec,
            geom,
            int(args.reference_samples),
            int(args.reference_seed),
            int(args.reference_quadrature_order),
            int(args.batch_size),
        )
        reference_probabilities = probabilities_from_advantages(
            reference_advantages, states, params, spec, geom
        )
        _, _, _, targets = state_arrays(states)
        reference_nll = nll_from_probabilities(reference_probabilities, targets)
        report_lines.append(
            f"reference {cell.label}: n_states={len(states)} "
            f"n_predictions={cell.n_predictions} sec/state={reference_seconds:.4f} "
            f"path={cell.result_path}"
        )
        for sample_count in samples:
            for gh_order in quadrature_orders:
                for seed in seeds:
                    all_metrics.append(
                        evaluate_cell_candidate(
                            cell,
                            states,
                            result,
                            geom,
                            reference_advantages,
                            reference_probabilities,
                            reference_nll,
                            sample_count,
                            gh_order,
                            seed,
                            int(args.batch_size),
                        )
                    )
    report_lines.extend(
        [
            "",
            "Summary by numerical setting",
            format_summary_table(all_metrics),
            "",
            "Cell-level metrics",
            format_metrics_table(all_metrics),
            "",
        ]
    )
    text = "\n".join(report_lines)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved report: {args.output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
