#!/usr/bin/env python
"""Fit registered predict-single exploration models with adaptive seed batches."""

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

from scripts.descriptive.core import fit_multiseed as multiseed  # noqa: E402
from scripts.descriptive.core import multiseed_analysis as analysis  # noqa: E402
from scripts.descriptive.predict_single import model_registry  # noqa: E402
from scripts.descriptive.predict_single import result_structure  # noqa: E402
from uncertainty.paths import PROCESSED_DATA_DIR  # noqa: E402


@dataclass(frozen=True)
class FitCell:
    model: model_registry.ModelConfig
    dataset: str

    @property
    def key(self) -> str:
        return f"{self.model.name}/{self.dataset}"


def parse_datasets(value: str) -> tuple[str, ...]:
    text = str(value).strip()
    if text.lower() == "all":
        return multiseed.DEFAULT_DATASETS
    return multiseed.parse_datasets(text)


def build_cells(
    models: tuple[model_registry.ModelConfig, ...],
    datasets: tuple[str, ...],
) -> tuple[FitCell, ...]:
    return tuple(FitCell(model, dataset) for model in models for dataset in datasets)


def build_tasks(
    cells: tuple[FitCell, ...],
    *,
    data_dir: str | Path,
    seed_root: int,
    seed_count: int,
    fixed_beta_u: float | None,
    fixed_gamma_obs: float | None,
    sigma_max_cap: float | None,
) -> list[multiseed.FitTask]:
    fit_seeds = multiseed.generate_fit_seeds(seed_root, seed_count)
    tasks: list[multiseed.FitTask] = []
    for cell in cells:
        spec = cell.model.model_spec(
            fixed_beta_u=fixed_beta_u,
            fixed_gamma_obs=fixed_gamma_obs,
            sigma_max_cap=sigma_max_cap,
        )
        tasks.extend(
            result_structure.build_short_tasks(
                datasets=(cell.dataset,),
                data_dir=data_dir,
                model_data_root=cell.model.data_dir,
                fit_seeds=fit_seeds,
                model_spec=spec,
                bound_preset=cell.model.bound_preset,
                optimizer=cell.model.optimizer,
            )
        )
    paths = [task.result_path.resolve() for task in tasks]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Predict-single fit registry produced duplicate result paths.")
    return tasks


def run_tasks(
    tasks: list[multiseed.FitTask],
    *,
    max_workers: int,
    skip_existing: bool,
    dry_run: bool,
) -> int:
    pending = multiseed.pending_result_tasks(
        tasks,
        skip_existing=skip_existing,
        workers=max_workers,
    )
    print(
        f"Configured={len(tasks)} pending={len(pending)} workers={max_workers}",
        flush=True,
    )
    if dry_run:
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
    with ThreadPoolExecutor(max_workers=min(max_workers, len(pending))) as executor:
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
                    f"FAILED {task.result_path}\n{process.stdout}\n{process.stderr}",
                    flush=True,
                )
            elif completed % 25 == 0 or completed == len(pending):
                print(
                    f"Completed {completed}/{len(pending)} elapsed="
                    f"{time.perf_counter() - started:.1f}s failures={len(failures)}",
                    flush=True,
                )
    return 1 if failures else 0


def selected_count_for_cell(cell: FitCell, workers: int) -> tuple[int, int]:
    paths = analysis.discover_result_paths(cell.model.data_dir, (cell.dataset,), None)
    scores = analysis.load_all_rank_scores(paths, workers)[cell.dataset]
    if not scores:
        return 0, 0
    count, _, _, _ = analysis.detect_high_quality_count(scores)
    return int(count), len(scores)


def cells_needing_more_seeds(
    cells: tuple[FitCell, ...],
    *,
    min_effective: int,
    workers: int,
) -> tuple[FitCell, ...]:
    pending: list[FitCell] = []
    for cell in cells:
        try:
            selected_count, total_count = selected_count_for_cell(cell, workers)
        except (FileNotFoundError, RuntimeError, TypeError, ValueError):
            selected_count, total_count = 0, 0
        enough = selected_count >= min_effective
        print(
            f"{cell.key}: selected={selected_count}/{total_count} "
            f"target={min_effective} enough={enough}",
            flush=True,
        )
        if not enough:
            pending.append(cell)
    return tuple(pending)


def run_adaptive_fit(args: argparse.Namespace) -> int:
    models = model_registry.model_configs(args.models)
    datasets = parse_datasets(args.datasets)
    cells = build_cells(models, datasets)
    if args.validate_only:
        tasks = build_tasks(
            cells,
            data_dir=args.data_dir,
            seed_root=args.seed_root,
            seed_count=args.max_seeds,
            fixed_beta_u=args.fixed_beta_u,
            fixed_gamma_obs=args.fixed_gamma_obs,
            sigma_max_cap=args.sigma_max_cap,
        )
        invalid = multiseed.invalid_result_tasks(tasks, args.analysis_workers)
        print(
            f"Validated {len(tasks) - len(invalid)}/{len(tasks)} results; "
            f"invalid={len(invalid)}",
            flush=True,
        )
        return 1 if invalid else 0

    active_cells = cells
    seed_count = 0
    while active_cells and seed_count < args.max_seeds:
        seed_count = min(seed_count + args.seed_batch_size, args.max_seeds)
        tasks = build_tasks(
            active_cells,
            data_dir=args.data_dir,
            seed_root=args.seed_root,
            seed_count=seed_count,
            fixed_beta_u=args.fixed_beta_u,
            fixed_gamma_obs=args.fixed_gamma_obs,
            sigma_max_cap=args.sigma_max_cap,
        )
        print(
            f"Seed batch target={seed_count} cells={len(active_cells)}",
            flush=True,
        )
        status = run_tasks(
            tasks,
            max_workers=args.max_workers,
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
        )
        if status or args.dry_run:
            return status
        active_cells = cells_needing_more_seeds(
            active_cells,
            min_effective=args.min_effective,
            workers=args.analysis_workers,
        )

    if active_cells:
        print(
            f"Reached max_seeds={args.max_seeds}; still insufficient cells="
            f"{len(active_cells)}",
            flush=True,
        )
        return 1
    print("All model-dataset cells reached the effective-seed target.", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="all")
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--seed-batch-size", type=int, default=100)
    parser.add_argument("--min-effective", type=int, default=20)
    parser.add_argument("--max-seeds", type=int, default=300)
    parser.add_argument("--fixed-beta-u", type=float, default=None)
    parser.add_argument("--fixed-gamma-obs", type=float, default=None)
    parser.add_argument("--sigma-max-cap", type=float, default=None)
    parser.add_argument("--max-workers", type=int, default=100)
    parser.add_argument("--analysis-workers", type=int, default=64)
    parser.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seed_batch_size < 1:
        parser.error("--seed-batch-size must be >= 1.")
    if args.min_effective < 1:
        parser.error("--min-effective must be >= 1.")
    if args.max_seeds < args.seed_batch_size:
        parser.error("--max-seeds must be >= --seed-batch-size.")
    if args.max_workers < 1 or args.analysis_workers < 1:
        parser.error("worker counts must be >= 1.")
    try:
        return run_adaptive_fit(args)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
