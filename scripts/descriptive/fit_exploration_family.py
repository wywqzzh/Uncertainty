#!/usr/bin/env python
"""Fit all registered exploration variants in one shared worker pool."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import fit_exploration_multiseed as multiseed  # noqa: E402
from uncertainty.paths import PROCESSED_DATA_DIR, exploration_data_dir  # noqa: E402


@dataclass(frozen=True)
class ExplorationExperiment:
    family: str
    variant: str
    update_mode: str
    initialization_mode: str
    first_fixation_mode: str
    forgetting: bool = False
    fixed_beta_u: float | None = None
    exploration_policy: str = "direct"

    @property
    def name(self) -> str:
        return f"{self.family}/{self.variant}"

    def model_spec(self) -> dict:
        return multiseed.experiment_model_spec(
            self.update_mode,
            self.initialization_mode,
            self.first_fixation_mode,
            self.forgetting,
            self.fixed_beta_u,
            self.exploration_policy,
        )


EXPERIMENTS = (
    ExplorationExperiment(
        "01_predict_sep", "free", "separate", "center_observation", "predict"
    ),
    ExplorationExperiment(
        "01_predict_sep",
        "fixed",
        "separate",
        "center_observation",
        "predict",
        fixed_beta_u=70.0,
    ),
    ExplorationExperiment(
        "01_predict_sep",
        "forget",
        "separate",
        "center_observation",
        "predict",
        forgetting=True,
        fixed_beta_u=70.0,
    ),
    ExplorationExperiment(
        "01_predict_sep",
        "lookahead",
        "separate",
        "center_observation",
        "predict",
        forgetting=True,
        exploration_policy="lookahead_focal",
    ),
    ExplorationExperiment(
        "02_predict_single", "free", "single", "center_observation", "predict"
    ),
    ExplorationExperiment(
        "03_skip_first_single",
        "free",
        "single",
        "center_observation",
        "condition",
    ),
    ExplorationExperiment(
        "04_skip_first_sep",
        "free",
        "separate",
        "center_observation",
        "condition",
    ),
    ExplorationExperiment(
        "04_skip_first_sep",
        "fixed",
        "separate",
        "center_observation",
        "condition",
        fixed_beta_u=70.0,
    ),
    ExplorationExperiment(
        "04_skip_first_sep",
        "forget",
        "separate",
        "center_observation",
        "condition",
        forgetting=True,
        fixed_beta_u=70.0,
    ),
    ExplorationExperiment(
        "05_skip_first_prior", "free", "single", "prior_only", "condition"
    ),
)
EXPERIMENT_BY_NAME = {experiment.name: experiment for experiment in EXPERIMENTS}


def parse_experiments(value: str) -> tuple[ExplorationExperiment, ...]:
    names = (
        tuple(EXPERIMENT_BY_NAME)
        if str(value).strip().lower() == "all"
        else tuple(part.strip() for part in str(value).split(",") if part.strip())
    )
    invalid = [name for name in names if name not in EXPERIMENT_BY_NAME]
    if not names or invalid:
        raise ValueError(
            f"Experiments must be selected from {tuple(EXPERIMENT_BY_NAME)}, "
            f"got invalid entries {invalid}."
        )
    if len(set(names)) != len(names):
        raise ValueError("Experiment names must not be repeated.")
    return tuple(EXPERIMENT_BY_NAME[name] for name in names)


def build_family_tasks(
    experiments: tuple[ExplorationExperiment, ...],
    datasets: tuple[str, ...],
    data_dir: str | Path,
    fit_seeds: tuple[int, ...],
) -> list[multiseed.FitTask]:
    tasks: list[multiseed.FitTask] = []
    for experiment in experiments:
        tasks.extend(
            multiseed.build_tasks(
                datasets,
                data_dir,
                exploration_data_dir(experiment.family, experiment.variant),
                fit_seeds,
                experiment.model_spec(),
            )
        )
    result_paths = [task.result_path for task in tasks]
    if len(set(result_paths)) != len(result_paths):
        raise RuntimeError("Experiment registry produced duplicate result paths.")
    return tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(multiseed.DEFAULT_DATASETS))
    parser.add_argument(
        "--experiments",
        default="all",
        help="Comma-separated family/variant names, or 'all'.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--max-workers", type=int, default=150)
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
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
        experiments = parse_experiments(args.experiments)
        fit_seeds = multiseed.generate_fit_seeds(args.seed_root, args.n_seeds)
        tasks = build_family_tasks(experiments, datasets, args.data_dir, fit_seeds)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    expected = len(experiments) * len(datasets) * len(fit_seeds)
    if len(tasks) != expected:
        raise RuntimeError(f"Expected {expected} fit tasks, built {len(tasks)}.")

    if args.validate_only:
        print(
            f"Validating {len(tasks)} family fit results with "
            f"{args.max_workers} workers...",
            flush=True,
        )
        invalid = multiseed.invalid_result_tasks(tasks, args.max_workers)
        print(
            f"Validated {len(tasks) - len(invalid)}/{len(tasks)} fit results; "
            f"invalid={len(invalid)}",
            flush=True,
        )
        for task in invalid[:12]:
            print(f"INVALID {task.result_path}")
        return 1 if invalid else 0

    pending = multiseed.pending_result_tasks(
        tasks,
        skip_existing=bool(args.skip_existing),
        workers=args.max_workers,
    )
    print(
        f"Configured {len(tasks)} fits across {len(experiments)} models and "
        f"{len(datasets)} datasets; pending={len(pending)} "
        f"workers={args.max_workers}",
        flush=True,
    )
    if args.dry_run:
        for task in pending[:12]:
            print(task.result_path)
        if len(pending) > 12:
            print(f"... {len(pending) - 12} additional tasks")
        return 0
    if not pending:
        return 0

    fit_script_path = Path(multiseed.__file__).resolve()
    failures: list[tuple[multiseed.FitTask, subprocess.CompletedProcess[str]]] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(args.max_workers, len(pending))) as executor:
        future_to_task = {
            executor.submit(
                multiseed.run_subprocess,
                multiseed.worker_command(fit_script_path, task),
            ): task
            for task in pending
        }
        for completed, future in enumerate(as_completed(future_to_task), start=1):
            task = future_to_task[future]
            process = future.result()
            if process.returncode != 0:
                failures.append((task, process))
                print(
                    f"FAILED path={task.result_path} seed={task.fit_seed} "
                    f"returncode={process.returncode}\n"
                    f"{process.stdout}\n{process.stderr}",
                    flush=True,
                )
            elif completed % 10 == 0 or completed == len(pending):
                elapsed = time.perf_counter() - started
                print(
                    f"Completed {completed}/{len(pending)} family fits "
                    f"elapsed={elapsed:.1f}s failures={len(failures)}",
                    flush=True,
                )

    if failures:
        print(f"Finished with {len(failures)} failed fits.", flush=True)
        return 1
    print(
        f"Finished {len(pending)} family fits in "
        f"{time.perf_counter() - started:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
