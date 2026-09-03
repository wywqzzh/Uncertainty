#!/usr/bin/env python
"""Fit the no-bias, all-bias, and leave-one-bias-out single models."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import fit_exploration_multiseed as multiseed  # noqa: E402
from uncertainty.paths import EXPLORATION_DIR, PROCESSED_DATA_DIR  # noqa: E402


EXPERIMENT_DIR = (
    EXPLORATION_DIR / "02_predict_single" / "bias_ablation_gamma1_wide_noise"
)
EXPERIMENT_DATA_DIR = EXPERIMENT_DIR / "data"
BOUND_PRESET = "wide_noise_single_bias4"


@dataclass(frozen=True)
class BiasAblationStructure:
    model_id: str
    side: bool
    switch: bool
    class_bias: bool
    tree: bool
    distance: bool

    @property
    def enabled_biases(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, enabled in (
                ("distance", self.distance),
                ("side", self.side),
                ("switch", self.switch),
                ("class", self.class_bias),
                ("tree", self.tree),
            )
            if enabled
        )

    def model_spec(self) -> dict:
        return multiseed.experiment_model_spec(
            forgetting=False,
            fixed_beta_u=None,
            exploration_policy="direct",
            enabled_biases=self.enabled_biases,
            fixed_gamma_obs=1.0,
            sigma_max_cap=200.0,
        )


STRUCTURES = (
    BiasAblationStructure("none", False, False, False, False, False),
    BiasAblationStructure("all5", True, True, True, True, True),
    BiasAblationStructure("no_side", False, True, True, True, True),
    BiasAblationStructure("no_switch", True, False, True, True, True),
    BiasAblationStructure("no_side_switch", False, False, True, True, True),
    BiasAblationStructure("no_class", True, True, False, True, True),
    BiasAblationStructure("no_tree", True, True, True, False, True),
    BiasAblationStructure("no_distance", True, True, True, True, False),
)
STRUCTURE_BY_ID = {structure.model_id: structure for structure in STRUCTURES}


def result_dir(structure: BiasAblationStructure) -> Path:
    return EXPERIMENT_DATA_DIR / structure.model_id


def parse_models(value: str) -> tuple[BiasAblationStructure, ...]:
    if str(value).strip().lower() == "all":
        return STRUCTURES
    model_ids = tuple(part.strip() for part in str(value).split(",") if part.strip())
    invalid = [model_id for model_id in model_ids if model_id not in STRUCTURE_BY_ID]
    if not model_ids or invalid or len(set(model_ids)) != len(model_ids):
        raise ValueError(f"Invalid or repeated bias-ablation model IDs: {invalid}.")
    return tuple(STRUCTURE_BY_ID[model_id] for model_id in model_ids)


def build_tasks(
    structures: tuple[BiasAblationStructure, ...],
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
                BOUND_PRESET,
            )
        )
    paths = [task.result_path.resolve() for task in tasks]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Bias-ablation registry produced duplicate result paths.")
    return tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="all")
    parser.add_argument("--datasets", default=",".join(multiseed.DEFAULT_DATASETS))
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--n-seeds", type=int, default=200)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--max-workers", type=int, default=150)
    parser.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1.")
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1.")
    try:
        structures = parse_models(args.models)
        datasets = multiseed.parse_datasets(args.datasets)
        fit_seeds = multiseed.generate_fit_seeds(args.seed_root, args.n_seeds)
        tasks = build_tasks(structures, datasets, args.data_dir, fit_seeds)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.validate_only:
        invalid = multiseed.invalid_result_tasks(tasks, args.max_workers)
        print(
            f"Validated {len(tasks) - len(invalid)}/{len(tasks)} results; "
            f"invalid={len(invalid)}",
            flush=True,
        )
        return 1 if invalid else 0

    pending = multiseed.pending_result_tasks(
        tasks,
        skip_existing=bool(args.skip_existing),
        workers=args.max_workers,
    )
    print(
        f"Configured models={len(structures)} datasets={len(datasets)} "
        f"results={len(tasks)} pending={len(pending)} workers={args.max_workers}",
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

    worker_script = Path(multiseed.__file__).resolve()
    failures: list[tuple[multiseed.FitTask, subprocess.CompletedProcess[str]]] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(args.max_workers, len(pending))) as executor:
        future_to_task = {
            executor.submit(
                multiseed.run_subprocess,
                multiseed.worker_command(worker_script, task),
            ): task
            for task in pending
        }
        for completed, future in enumerate(as_completed(future_to_task), start=1):
            task = future_to_task[future]
            process = future.result()
            if process.returncode != 0:
                failures.append((task, process))
                print(
                    f"FAILED model_path={task.result_path} seed={task.fit_seed}\n"
                    f"{process.stdout}\n{process.stderr}",
                    flush=True,
                )
            elif completed % 25 == 0 or completed == len(pending):
                print(
                    f"Completed {completed}/{len(pending)} elapsed="
                    f"{time.perf_counter() - started:.1f}s failures={len(failures)}",
                    flush=True,
                )
    if failures:
        print(f"Finished with {len(failures)} failed fits.", flush=True)
        return 1
    print(
        f"Finished {len(pending)} fits in {time.perf_counter() - started:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
