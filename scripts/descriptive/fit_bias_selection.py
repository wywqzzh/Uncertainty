#!/usr/bin/env python
"""Fit the 32 centered-bias and distance structures in staged seed batches."""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import fit_exploration_multiseed as multiseed  # noqa: E402
from uncertainty.outputs import load_fit_result  # noqa: E402
from uncertainty.paths import EXPLORATION_DIR, PROCESSED_DATA_DIR, exploration_data_dir  # noqa: E402


BIAS_SELECTION_DIR = EXPLORATION_DIR / "01_predict_sep" / "bias_selection"
BIAS_SELECTION_DATA_DIR = BIAS_SELECTION_DIR / "data"
BASELINE_MODEL_ID = "s1-w1-c1-t0-d1"
STAGE_SEED_COUNTS = {"smoke": 1, "30": 30, "100": 100, "200": 200}


@dataclass(frozen=True)
class BiasStructure:
    side: bool
    switch: bool
    class_bias: bool
    tree: bool
    distance: bool

    @property
    def model_id(self) -> str:
        return (
            f"s{int(self.side)}-w{int(self.switch)}-c{int(self.class_bias)}-"
            f"t{int(self.tree)}-d{int(self.distance)}"
        )

    @property
    def enabled_biases(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, enabled in (
                ("side", self.side),
                ("switch", self.switch),
                ("class", self.class_bias),
                ("tree", self.tree),
            )
            if enabled
        )

    def model_spec(self) -> dict:
        return multiseed.experiment_model_spec(
            "separate",
            "center_observation",
            "predict",
            True,
            70.0,
            "direct",
            self.enabled_biases,
            self.distance,
        )


STRUCTURES = tuple(
    BiasStructure(*values)
    for values in itertools.product((False, True), repeat=5)
)
STRUCTURE_BY_ID = {structure.model_id: structure for structure in STRUCTURES}


@dataclass(frozen=True)
class StructureScore:
    model_id: str
    dataset: str
    best_nll: float
    parameter_count: int
    n_predictions: int
    n_informative_trials: int
    prediction_bic: float
    trial_bic: float


@dataclass(frozen=True)
class FitSummary:
    path: Path
    model_id: str
    dataset: str
    fit_seed: int
    nll: float
    parameter_keys: tuple[str, ...]
    n_predictions: int
    n_informative_trials: int
    params: dict[str, float]


def result_dir(structure: BiasStructure) -> Path:
    if structure.model_id == BASELINE_MODEL_ID:
        return exploration_data_dir("01_predict_sep", "forget")
    return BIAS_SELECTION_DATA_DIR / structure.model_id


def build_tasks(
    structures: tuple[BiasStructure, ...],
    datasets: tuple[str, ...],
    data_dir: str | Path,
    fit_seeds: tuple[int, ...],
) -> list[multiseed.FitTask]:
    tasks: list[multiseed.FitTask] = []
    for structure in structures:
        tasks.extend(
            multiseed.build_tasks(
                datasets,
                data_dir,
                result_dir(structure),
                fit_seeds,
                structure.model_spec(),
            )
        )
    paths = [task.result_path for task in tasks]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Bias-selection registry produced duplicate result paths.")
    return tasks


def _load_fit_summary(task: multiseed.FitTask) -> FitSummary:
    result = load_fit_result(task.result_path, require_complete=False)
    if (
        int(result["run"].get("seed", -1)) != task.fit_seed
        or multiseed.normalize_model_spec(result["run"].get("model_spec"))
        != task.model_spec
        or Path(result["dataset"].get("source_path", "")).resolve()
        != task.joblib_path.resolve()
    ):
        raise ValueError(f"Fit result does not match registered task: {task.result_path}")
    stage = result["exploration"]
    belief_trajs = stage["belief"]["belief_trajs"]
    n_predictions = result["dataset"].get("n_exploration_predictions")
    if n_predictions is None:
        n_predictions = sum(len(trajectory["fix_prob_seq"]) for trajectory in belief_trajs)
    return FitSummary(
        path=task.result_path,
        model_id=_task_model_id(task),
        dataset=task.dataset,
        fit_seed=task.fit_seed,
        nll=-float(stage["ll"]),
        parameter_keys=tuple(stage["optimizer_param_keys"]),
        n_predictions=int(n_predictions),
        n_informative_trials=sum(
            int(len(trajectory["fix_prob_seq"]) > 0) for trajectory in belief_trajs
        ),
        params={key: float(value) for key, value in stage["params"].items()},
    )


def load_fit_summaries(
    tasks: list[multiseed.FitTask],
    workers: int,
) -> list[FitSummary]:
    existing = [task for task in tasks if task.result_path.exists()]
    worker_count = min(int(workers), len(existing))
    if worker_count < 1:
        return []
    if worker_count == 1:
        return [_load_fit_summary(task) for task in existing]
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=get_context("spawn"),
    ) as executor:
        return list(executor.map(_load_fit_summary, existing, chunksize=1))


def _score_summaries(
    summaries: list[FitSummary],
) -> dict[tuple[str, str], StructureScore]:
    grouped: dict[tuple[str, str], list[FitSummary]] = {}
    for summary in summaries:
        grouped.setdefault((summary.dataset, summary.model_id), []).append(summary)

    scores: dict[tuple[str, str], StructureScore] = {}
    for (dataset, model_id), items in grouped.items():
        nll_values = [summary.nll for summary in items]
        if not nll_values or not np.all(np.isfinite(nll_values)):
            raise ValueError(f"Invalid NLL values for {model_id}/{dataset}.")
        parameter_keys = {summary.parameter_keys for summary in items}
        prediction_counts = {summary.n_predictions for summary in items}
        if len(parameter_keys) != 1 or len(prediction_counts) != 1:
            raise ValueError(f"Inconsistent results for {model_id}/{dataset}.")
        n_informative_trials = {summary.n_informative_trials for summary in items}
        if len(n_informative_trials) != 1:
            raise ValueError(f"Inconsistent informative-trial counts for {model_id}/{dataset}.")
        best_nll = float(np.min(nll_values))
        parameter_count = len(next(iter(parameter_keys)))
        n_predictions = next(iter(prediction_counts))
        n_trials = next(iter(n_informative_trials))
        scores[(model_id, dataset)] = StructureScore(
            model_id=model_id,
            dataset=dataset,
            best_nll=best_nll,
            parameter_count=parameter_count,
            n_predictions=n_predictions,
            n_informative_trials=n_trials,
            prediction_bic=float(2.0 * best_nll + parameter_count * np.log(n_predictions)),
            trial_bic=float(2.0 * best_nll + parameter_count * np.log(n_trials)),
        )
    return scores


def _task_model_id(task: multiseed.FitTask) -> str:
    baseline_dir = result_dir(STRUCTURE_BY_ID[BASELINE_MODEL_ID]).resolve()
    if task.result_path.resolve().is_relative_to(baseline_dir):
        return BASELINE_MODEL_ID
    model_id = task.result_path.parents[1].name
    if model_id not in STRUCTURE_BY_ID:
        raise ValueError(f"Could not resolve structure from result path: {task.result_path}")
    return model_id


def _complete_stage_summaries(
    summaries: list[FitSummary],
    datasets: tuple[str, ...],
    fit_seed_order: tuple[int, ...],
) -> list[FitSummary]:
    expected_seeds = set(fit_seed_order)
    grouped: dict[tuple[str, str], list[FitSummary]] = {}
    for summary in summaries:
        grouped.setdefault((summary.model_id, summary.dataset), []).append(summary)

    complete_ids: set[str] = set()
    for model_id in STRUCTURE_BY_ID:
        if all(
            {summary.fit_seed for summary in grouped.get((model_id, dataset), ())}
            == expected_seeds
            for dataset in datasets
        ):
            complete_ids.add(model_id)
    return [summary for summary in summaries if summary.model_id in complete_ids]


def _paired_model_ids(model_ids: set[str]) -> set[str]:
    paired = set(model_ids)
    for model_id in tuple(model_ids):
        structure = STRUCTURE_BY_ID[model_id]
        for tree, distance in itertools.product((False, True), repeat=2):
            paired.add(
                BiasStructure(
                    structure.side,
                    structure.switch,
                    structure.class_bias,
                    tree,
                    distance,
                ).model_id
            )
    return paired


def select_next_stage_models(
    completed_tasks: list[multiseed.FitTask],
    datasets: tuple[str, ...],
    fit_seed_order: tuple[int, ...],
    workers: int = 1,
) -> tuple[BiasStructure, ...]:
    summaries = load_fit_summaries(completed_tasks, workers)
    return select_next_stage_models_from_summaries(
        summaries,
        datasets,
        fit_seed_order,
    )


def select_next_stage_models_from_summaries(
    summaries: list[FitSummary],
    datasets: tuple[str, ...],
    fit_seed_order: tuple[int, ...],
) -> tuple[BiasStructure, ...]:
    current_seed_count = len(fit_seed_order)
    complete_summaries = _complete_stage_summaries(
        summaries,
        datasets,
        fit_seed_order,
    )
    scores = _score_summaries(complete_summaries)
    available_ids = {
        model_id
        for model_id, _ in scores
        if all((model_id, dataset) in scores for dataset in datasets)
    }
    if not available_ids:
        raise ValueError("No model has complete results for every requested dataset.")
    aggregate = {
        model_id: sum(scores[(model_id, dataset)].prediction_bic for dataset in datasets)
        for model_id in available_ids
    }
    aggregate_limit = 30.0 if current_seed_count == 30 else 20.0
    selected = {
        model_id
        for model_id, value in aggregate.items()
        if value - min(aggregate.values()) <= aggregate_limit
    }
    for dataset in datasets:
        dataset_values = {
            model_id: scores[(model_id, dataset)].prediction_bic
            for model_id in available_ids
        }
        best = min(dataset_values.values())
        if current_seed_count == 30:
            selected.update(
                model_id
                for model_id, value in dataset_values.items()
                if value - best <= 20.0
            )
        else:
            selected.update(
                model_id
                for model_id, value in dataset_values.items()
                if np.isclose(value, best, rtol=0.0, atol=1e-12)
            )

    first_seed_set = set(fit_seed_order[: current_seed_count // 2])
    by_model_dataset: dict[tuple[str, str], list[FitSummary]] = {}
    for summary in complete_summaries:
        by_model_dataset.setdefault((summary.model_id, summary.dataset), []).append(summary)
    for (model_id, _), items in by_model_dataset.items():
        first_nll = min(
            summary.nll
            for summary in items
            if summary.fit_seed in first_seed_set
        )
        all_nll = min(summary.nll for summary in items)
        if first_nll - all_nll > 2.0:
            selected.add(model_id)
    selected = _paired_model_ids(selected)
    return tuple(STRUCTURE_BY_ID[model_id] for model_id in sorted(selected))


def pending_result_tasks(
    tasks: list[multiseed.FitTask],
    *,
    skip_existing: bool,
    workers: int,
    prevalidated_paths: set[Path] | None = None,
) -> list[multiseed.FitTask]:
    """Return pending tasks without reloading results validated during stage selection."""
    if not skip_existing:
        return list(tasks)
    known_valid = {
        path.resolve() for path in (() if prevalidated_paths is None else prevalidated_paths)
    }
    existing_to_check = [
        task
        for task in tasks
        if task.result_path.exists() and task.result_path.resolve() not in known_valid
    ]
    invalid = (
        multiseed.invalid_result_tasks(existing_to_check, workers)
        if existing_to_check
        else []
    )
    invalid_paths = {task.result_path.resolve() for task in invalid}
    return [
        task
        for task in tasks
        if not task.result_path.exists() or task.result_path.resolve() in invalid_paths
    ]


def parse_models(value: str) -> tuple[BiasStructure, ...]:
    if str(value).strip().lower() == "all":
        return STRUCTURES
    model_ids = tuple(part.strip() for part in str(value).split(",") if part.strip())
    invalid = [model_id for model_id in model_ids if model_id not in STRUCTURE_BY_ID]
    if not model_ids or invalid or len(set(model_ids)) != len(model_ids):
        raise ValueError(f"Invalid or repeated bias-selection model IDs: {invalid}.")
    return tuple(STRUCTURE_BY_ID[model_id] for model_id in model_ids)


def mem_available_gib() -> float:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        raise RuntimeError("/proc/meminfo is required for the fit memory safety check.")
    for line in meminfo.read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            kib = float(line.split()[1])
            return kib / (1024.0**2)
    raise RuntimeError("Could not read MemAvailable from /proc/meminfo.")


def validate_memory_capacity(peak_rss_gib: float, max_workers: int) -> tuple[float, float]:
    peak = float(peak_rss_gib)
    workers = int(max_workers)
    if not np.isfinite(peak) or peak <= 0.0:
        raise ValueError(f"peak_rss_gib must be positive and finite, got {peak_rss_gib}.")
    available = mem_available_gib()
    required = 1.25 * peak * workers + 20.0
    if required >= available:
        raise RuntimeError(
            "Memory safety check failed: "
            f"required={required:.2f} GiB, MemAvailable={available:.2f} GiB "
            f"for peak_RSS={peak:.3f} GiB and workers={workers}."
        )
    return required, available


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(STAGE_SEED_COUNTS), default="smoke")
    parser.add_argument("--models", default="all")
    parser.add_argument("--datasets", default=",".join(multiseed.DEFAULT_DATASETS))
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--max-workers", type=int, default=150)
    parser.add_argument(
        "--peak-rss-gib",
        type=float,
        default=None,
        help="Measured maximum-model single-process peak RSS; required after smoke.",
    )
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1.")
    try:
        datasets = multiseed.parse_datasets(args.datasets)
        requested = parse_models(args.models)
        seed_count = STAGE_SEED_COUNTS[args.stage]
        fit_seeds = multiseed.generate_fit_seeds(args.seed_root, seed_count)
        prevalidated_paths: set[Path] = set()
        if args.stage == "smoke":
            datasets = ("Xixi_new",)
        elif args.stage in {"100", "200"} and args.models == "all":
            previous_count = 30 if args.stage == "100" else 100
            previous_seeds = multiseed.generate_fit_seeds(args.seed_root, previous_count)
            previous_tasks = build_tasks(STRUCTURES, datasets, args.data_dir, previous_seeds)
            previous_summaries = load_fit_summaries(previous_tasks, args.max_workers)
            requested = select_next_stage_models_from_summaries(
                previous_summaries,
                datasets,
                previous_seeds,
            )
            prevalidated_paths = {summary.path for summary in previous_summaries}
        tasks = build_tasks(requested, datasets, args.data_dir, fit_seeds)
        if args.stage != "smoke":
            if args.peak_rss_gib is None:
                raise ValueError("--peak-rss-gib is required for stage 30, 100, or 200.")
            required_gib, available_gib = validate_memory_capacity(
                args.peak_rss_gib,
                args.max_workers,
            )
            print(
                f"Memory check passed: required={required_gib:.2f} GiB "
                f"MemAvailable={available_gib:.2f} GiB",
                flush=True,
            )
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.validate_only:
        invalid = multiseed.invalid_result_tasks(tasks, args.max_workers)
        print(f"Validated {len(tasks) - len(invalid)}/{len(tasks)}; invalid={len(invalid)}")
        return 1 if invalid else 0
    pending = pending_result_tasks(
        tasks,
        skip_existing=bool(args.skip_existing),
        workers=args.max_workers,
        prevalidated_paths=prevalidated_paths,
    )
    print(
        f"stage={args.stage} models={len(requested)} datasets={len(datasets)} "
        f"configured={len(tasks)} pending={len(pending)} workers={args.max_workers}",
        flush=True,
    )
    if args.dry_run:
        for task in pending[:16]:
            print(task.result_path)
        if len(pending) > 16:
            print(f"... {len(pending) - 16} additional tasks")
        return 0
    if not pending:
        return 0

    script_path = Path(multiseed.__file__).resolve()
    failures: list[tuple[multiseed.FitTask, subprocess.CompletedProcess[str]]] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(args.max_workers, len(pending))) as executor:
        future_to_task = {
            executor.submit(
                multiseed.run_subprocess,
                multiseed.worker_command(script_path, task),
            ): task
            for task in pending
        }
        for completed, future in enumerate(as_completed(future_to_task), start=1):
            task = future_to_task[future]
            process = future.result()
            if process.returncode != 0:
                failures.append((task, process))
                print(
                    f"FAILED {task.dataset} seed={task.fit_seed} path={task.result_path}\n"
                    f"{process.stdout}\n{process.stderr}",
                    flush=True,
                )
            elif completed % 10 == 0 or completed == len(pending):
                print(
                    f"Completed {completed}/{len(pending)} elapsed="
                    f"{time.perf_counter() - started:.1f}s failures={len(failures)}",
                    flush=True,
                )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
