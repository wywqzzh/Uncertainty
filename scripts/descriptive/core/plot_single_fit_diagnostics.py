# -*- coding: utf-8 -*-
"""Plot combined diagnostics for the fixed descriptive exploration flow."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (SRC_ROOT, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from uncertainty.model.descriptive.params import normalize_model_spec
from uncertainty.outputs import (
    exploration_belief_payload,
    exploration_params_payload,
    fit_result_path,
    fit_result_stem,
    load_fit_result,
    stage_params_payload,
)
from uncertainty.paths import DESCRIPTIVE_FIGURES_DIR, DESCRIPTIVE_OUTPUT_DIR, processed_data_path
from uncertainty.plotting import belief_over_time as belief_script
from uncertainty.plotting import descriptive_summary as summary_script
from uncertainty.plotting import observation_noise as obs_sigma_script
from uncertainty.plotting.panels import (
    plot_choice_accuracy_panel,
    plot_fixation_accuracy_panel,
    plot_parameter_panel,
)


FIGS_DIR = DESCRIPTIVE_FIGURES_DIR
SUBJECT_FIT_DIR = DESCRIPTIVE_OUTPUT_DIR


@dataclass(frozen=True)
class CombinedTask:
    file_prefix: str
    optimizer: str
    output_dir: Path
    biases: str
    forgetting: bool
    fixed_beta_u: float | None
    fixed_gamma_obs: float | None
    sigma_max_cap: float | None
    bound_preset: str | None
    exploration_policy: str
    lookahead_objective: str
    fit_seed: int
    fixation_node: int
    title: str
    trim_largest: int
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    file_prefix: str
    biases: str
    exploration_policy: str
    lookahead_objective: str
    fit_seed: int
    output_path: Path
    elapsed_seconds: float
    status: str


def _normalize_pipeline_prefix(file_prefix: str) -> str:
    normalized = str(file_prefix).strip()
    for suffix in ("_clean", "_merged"):
        if normalized.endswith(suffix):
            normalized = normalized[: -len(suffix)]
    if not normalized:
        raise ValueError("file_prefix must not be empty.")
    return normalized


def _parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def _parse_biases_text(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def _parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def _model_spec(
    biases: str,
    *,
    forgetting: bool = False,
    fixed_beta_u: float | None = None,
    fixed_gamma_obs: float | None = None,
    sigma_max_cap: float | None = None,
    exploration_policy: str = "direct",
    lookahead_objective: str = "sigma_confidence",
) -> dict:
    spec: dict[str, object] = {
        "enabled_biases": _parse_biases_text(biases),
        "forgetting": bool(forgetting),
        "exploration_policy": str(exploration_policy),
    }
    if fixed_beta_u is not None:
        spec["fixed_beta_u"] = float(fixed_beta_u)
    if fixed_gamma_obs is not None:
        spec["fixed_gamma_obs"] = float(fixed_gamma_obs)
    if sigma_max_cap is not None:
        spec["sigma_max_cap"] = float(sigma_max_cap)
    if str(exploration_policy) == "lookahead_focal":
        spec["lookahead_objective"] = str(lookahead_objective)
    return normalize_model_spec(spec)


def _data_path_from_prefix(file_prefix: str) -> Path:
    candidate = processed_data_path(_normalize_pipeline_prefix(file_prefix))
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find clean data file for prefix {file_prefix!r}: {candidate}")


def _result_path_from_prefix(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    model_spec: dict,
    fit_seed: int,
) -> Path:
    candidate = fit_result_path(output_dir, file_prefix, optimizer, model_spec, fit_seed)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not find descriptive fit result: {candidate}")


def load_combined_inputs(
    file_prefix: str,
    optimizer: str,
    output_dir: str | Path,
    model_spec: dict,
    fixation_node: int = 3,
    fit_seed: int = 0,
) -> dict[str, Any]:
    data_path = _data_path_from_prefix(file_prefix)
    result_path = _result_path_from_prefix(file_prefix, optimizer, output_dir, model_spec, fit_seed)

    df = summary_script.load_trial_dataframe(data_path)
    fit_result = load_fit_result(result_path)
    belief_payload = exploration_belief_payload(fit_result)
    exploration_payload = exploration_params_payload(fit_result)
    choice_payload = stage_params_payload(fit_result, "choice")

    exploration_metrics = summary_script.compute_stepwise_top1_accuracy(belief_payload, df)
    choice_metrics = summary_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    behavioral_params = summary_script.extract_behavioral_params(exploration_payload, choice_payload)
    belief_metrics = belief_script.compute_belief_over_time(
        belief_payload,
        params_payload=exploration_payload,
    )
    obs_profiles = [
        obs_sigma_script.compute_obs_sigma_profile(
            payload=exploration_payload,
            fixation_node=fixation_node,
            stage="explore",
            l=1.0,
        )
    ]

    return {
        "data_path": data_path,
        "result_path": result_path,
        "exploration_metrics": exploration_metrics,
        "choice_metrics": choice_metrics,
        "behavioral_params": behavioral_params,
        "belief_metrics": belief_metrics,
        "obs_profiles": obs_profiles,
    }


def _plot_belief_panels(fig: plt.Figure, spec, metrics: dict[str, Any]) -> None:
    subgrid = spec.subgridspec(2, 3, wspace=0.24, hspace=0.34)
    time_index = np.asarray(metrics["time_index"], dtype=np.int64)
    mean_mu_diff = np.asarray(metrics["mean_mu_diff"], dtype=np.float64)
    sem_mu_diff = np.asarray(metrics["sem_mu_diff"], dtype=np.float64)
    mean_sigma = np.asarray(metrics["mean_sigma"], dtype=np.float64)
    sem_sigma = np.asarray(metrics["sem_sigma"], dtype=np.float64)
    errorevery = max(1, int(np.ceil(len(time_index) / 10.0)))
    for col_idx, ((layer_name, node_ids), colors) in enumerate(
        zip(belief_script._LAYER_GROUPS, belief_script._LAYER_COLORS, strict=True)
    ):
        ax_mu = fig.add_subplot(subgrid[0, col_idx])
        belief_script._plot_layer_panel(
            ax_mu,
            time_index,
            mean_mu_diff,
            sem_mu_diff,
            node_ids,
            colors,
            ylabel=r"$\mu_t - \mu_{final}$",
            title=f"{layer_name}: value diff",
            errorevery=errorevery,
            show_xlabel=False,
        )
        ax_sigma = fig.add_subplot(subgrid[1, col_idx])
        belief_script._plot_layer_panel(
            ax_sigma,
            time_index,
            mean_sigma,
            sem_sigma,
            node_ids,
            colors,
            ylabel="Uncertainty (sigma)",
            title=f"{layer_name}: uncertainty",
            errorevery=errorevery,
            show_xlabel=True,
        )


def plot_combined_diagnostics(
    diagnostics: dict[str, Any],
    output_path: str | Path,
    title: str,
    trim_largest: int = 7,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(22.0, 19.0), constrained_layout=False)
    gs = fig.add_gridspec(
        4,
        6,
        height_ratios=[1.15, 1.05, 1.25, 1.25],
        hspace=0.55,
        wspace=0.55,
    )

    plot_fixation_accuracy_panel(fig.add_subplot(gs[0, 0:2]), diagnostics["exploration_metrics"])
    plot_choice_accuracy_panel(fig.add_subplot(gs[0, 2]), diagnostics["choice_metrics"])
    plot_parameter_panel(
        fig.add_subplot(gs[0, 3:6]),
        diagnostics["behavioral_params"],
        diagnostics.get("true_behavioral_params"),
    )

    ax_obs = fig.add_subplot(gs[1, :])
    obs_sigma_script._plot_obs_sigma_profile_on_axis(
        ax_obs,
        diagnostics["obs_profiles"][0],
        "Observation Sigma",
        trim_largest,
    )
    _plot_belief_panels(fig, gs[2:4, :], diagnostics["belief_metrics"])

    fig.suptitle(title, fontsize=16, y=0.985)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output


def _output_path_for_task(
    figs_dir: str | Path,
    file_prefix: str,
    optimizer: str,
    model_spec: dict,
    fit_seed: int,
) -> Path:
    stem = fit_result_stem(file_prefix, optimizer, model_spec, fit_seed)
    return Path(figs_dir) / f"{stem}_diagnostics.png"


def run_single_combined_task(task: CombinedTask, output_path: str | Path | None = None) -> Path:
    model_spec = _model_spec(
        task.biases,
        forgetting=task.forgetting,
        fixed_beta_u=task.fixed_beta_u,
        fixed_gamma_obs=task.fixed_gamma_obs,
        sigma_max_cap=task.sigma_max_cap,
        exploration_policy=task.exploration_policy,
        lookahead_objective=task.lookahead_objective,
    )
    diagnostics = load_combined_inputs(
        task.file_prefix,
        task.optimizer,
        task.output_dir,
        model_spec,
        fixation_node=task.fixation_node,
        fit_seed=task.fit_seed,
    )
    return plot_combined_diagnostics(
        diagnostics,
        task.output_path if output_path is None else output_path,
        task.title,
        trim_largest=task.trim_largest,
    )


def expand_tasks(
    file_prefixes: list[str],
    optimizer: str,
    output_dir: str | Path,
    bias_specs: list[str],
    fixation_node: int,
    title: str,
    trim_largest: int,
    *,
    forgetting: bool = False,
    fixed_beta_u: float | None = None,
    fixed_gamma_obs: float | None = None,
    sigma_max_cap: float | None = None,
    bound_preset: str | None = None,
    exploration_policy: str = "direct",
    lookahead_objective: str = "sigma_confidence",
    fit_seed: int = 0,
    figs_dir: str | Path = FIGS_DIR,
) -> list[CombinedTask]:
    tasks: list[CombinedTask] = []
    for file_prefix in file_prefixes:
        for biases in bias_specs:
            model_spec = _model_spec(
                biases,
                forgetting=forgetting,
                fixed_beta_u=fixed_beta_u,
                fixed_gamma_obs=fixed_gamma_obs,
                sigma_max_cap=sigma_max_cap,
                exploration_policy=exploration_policy,
                lookahead_objective=lookahead_objective,
            )
            tasks.append(
                CombinedTask(
                    file_prefix=file_prefix,
                    optimizer=optimizer,
                    output_dir=Path(output_dir),
                    biases=biases,
                    forgetting=bool(forgetting),
                    fixed_beta_u=fixed_beta_u,
                    fixed_gamma_obs=fixed_gamma_obs,
                    sigma_max_cap=sigma_max_cap,
                    bound_preset=bound_preset,
                    exploration_policy=exploration_policy,
                    lookahead_objective=lookahead_objective,
                    fit_seed=int(fit_seed),
                    fixation_node=int(fixation_node),
                    title=title,
                    trim_largest=int(trim_largest),
                    output_path=_output_path_for_task(
                        figs_dir,
                        file_prefix,
                        optimizer,
                        model_spec,
                        fit_seed,
                    ),
                )
            )
    return tasks


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def task_output_exists(task: CombinedTask) -> bool:
    return task.output_path.exists()


def run_task(task: CombinedTask) -> TaskResult:
    start = time.perf_counter()
    print(
        "[plot-combined] start "
        f"file_prefix={task.file_prefix} biases={task.biases} "
        f"policy={task.exploration_policy} q={task.lookahead_objective} "
        f"fit_seed={task.fit_seed} output={task.output_path}",
        flush=True,
    )
    run_single_combined_task(task)
    return TaskResult(
        file_prefix=task.file_prefix,
        biases=task.biases,
        exploration_policy=task.exploration_policy,
        lookahead_objective=task.lookahead_objective,
        fit_seed=task.fit_seed,
        output_path=task.output_path,
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok",
    )


def run_grid(
    tasks: list[CombinedTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
) -> int:
    runnable: list[CombinedTask] = []
    for task in tasks:
        if skip_existing and task_output_exists(task):
            print(f"[skipped] {task.output_path}")
        elif dry_run:
            print(task.output_path)
        else:
            runnable.append(task)
    if not runnable:
        return 0
    workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
    workers = max(1, min(workers, len(runnable)))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_task, task) for task in runnable]
        for future in as_completed(futures):
            future.result()
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot combined diagnostics for the fixed descriptive exploration model."
    )
    parser.add_argument(
        "--file-prefix",
        "--file-prefixes",
        dest="file_prefixes",
        type=str,
        default="eyeMovement_Yaya_20sessions,Xixi,Yaya_mask,Xixi_new",
        help="Comma-separated clean data prefixes.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Where to save the PNG figure. Only valid when exactly one plot is requested.",
    )
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument("--fit-seed", type=int, default=1234)
    parser.add_argument(
        "--fixation-node",
        type=int,
        default=3,
        help="Current fixation node for obs-sigma panels. Use 0 for O, or 1..14 for task nodes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SUBJECT_FIT_DIR,
        help="Directory that contains descriptive fit result joblib files.",
    )
    parser.add_argument(
        "--figs-dir",
        type=Path,
        default=FIGS_DIR,
        help="Directory for generated diagnostic figures.",
    )
    parser.add_argument(
        "--biases",
        type=str,
        default="distance,side,switch,class,tree",
        help="Bias spec. Use ';' to run multiple specs, e.g. 'distance,class,tree;none'.",
    )
    parser.add_argument(
        "--exploration-policy",
        choices=("direct", "lookahead_focal"),
        default="direct",
        help="Fixation policy used by exploration likelihood and replay.",
    )
    parser.add_argument(
        "--lookahead-objective",
        choices=("expected_reward", "sigma_confidence"),
        default="sigma_confidence",
        help="One-step lookahead target; only used when --exploration-policy=lookahead_focal.",
    )
    parser.add_argument(
        "--forgetting",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use fitted retention and forget unfixated beliefs after each real fixation.",
    )
    parser.add_argument("--fixed-beta-u", type=float, default=None)
    parser.add_argument("--fixed-gamma-obs", type=float, default=None)
    parser.add_argument("--sigma-max-cap", type=float, default=None)
    parser.add_argument("--bound-preset", type=str, default=None)
    parser.add_argument("--title", type=str, default="Combined Model Diagnostics")
    parser.add_argument("--trim-largest", type=int, default=7)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        file_prefixes = [
            _normalize_pipeline_prefix(item)
            for item in _parse_csv_values(args.file_prefixes, "file_prefix")
        ]
        bias_specs = _parse_bias_specs(args.biases)
    except ValueError as exc:
        parser.error(str(exc))

    n_tasks = len(file_prefixes) * len(bias_specs)
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")

    tasks = expand_tasks(
        file_prefixes=file_prefixes,
        optimizer=args.optimizer,
        output_dir=args.output_dir,
        bias_specs=bias_specs,
        fixation_node=args.fixation_node,
        title=args.title,
        trim_largest=args.trim_largest,
        forgetting=bool(args.forgetting),
        fixed_beta_u=args.fixed_beta_u,
        fixed_gamma_obs=args.fixed_gamma_obs,
        sigma_max_cap=args.sigma_max_cap,
        bound_preset=args.bound_preset,
        exploration_policy=args.exploration_policy,
        lookahead_objective=args.lookahead_objective,
        fit_seed=int(args.fit_seed),
        figs_dir=args.figs_dir,
    )

    if n_tasks == 1 and not args.dry_run:
        saved_path = run_single_combined_task(tasks[0], output_path=args.output_path)
        print(f"Saved figure: {saved_path}")
        return 0
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
    )


if __name__ == "__main__":
    raise SystemExit(main())
