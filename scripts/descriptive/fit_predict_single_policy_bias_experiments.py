#!/usr/bin/env python
"""Fit adaptive predict-single policy and forgetting bias experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive import fit_exploration_multiseed as multiseed  # noqa: E402
from scripts.descriptive import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from uncertainty.paths import EXPLORATION_DIR, PROCESSED_DATA_DIR  # noqa: E402


EXPERIMENT_ROOT = EXPLORATION_DIR / "02_predict_single"
BOUND_PRESET = "wide_noise_single_bias4"
INITIAL_SEEDS = 100
EXPANDED_SEEDS = 200
MIN_EFFECTIVE_SEEDS = 20


@dataclass(frozen=True)
class PolicyGroup:
    group_id: str
    exploration_policy: str
    forgetting: bool
    lookahead_objective: str = "expected_reward"
    lookahead_confidence_method: str = "sobol"
    lookahead_confidence_samples: int = 64
    lookahead_confidence_seed: int = 20260719
    lookahead_quadrature_order: int = 5
    optimizer: str = "de_lbfgsb"


@dataclass(frozen=True)
class BiasVariant:
    model_id: str
    side: bool
    switch: bool

    @property
    def enabled_biases(self) -> tuple[str, ...]:
        biases: list[str] = []
        if self.side:
            biases.append("side")
        if self.switch:
            biases.append("switch")
        biases.extend(("class", "tree"))
        return tuple(biases)


@dataclass(frozen=True)
class ExperimentCell:
    group: PolicyGroup
    variant: BiasVariant
    dataset: str

    @property
    def key(self) -> str:
        return f"{self.group.group_id}/{self.variant.model_id}/{self.dataset}"


GROUPS = (
    PolicyGroup("direct_forget", "direct", True),
    PolicyGroup("lookahead", "lookahead_focal", False),
    PolicyGroup("lookahead_forget", "lookahead_focal", True),
    PolicyGroup(
        "lookahead_confidence",
        "lookahead_focal",
        False,
        "path_confidence",
        "pairwise_closed",
        64,
        20260719,
        9,
        optimizer="profile_de_lbfgsb",
    ),
    PolicyGroup(
        "lookahead_confidence_forget",
        "lookahead_focal",
        True,
        "path_confidence",
        "pairwise_closed",
        64,
        20260719,
        9,
        optimizer="profile_de_lbfgsb",
    ),
)
GROUP_BY_ID = {group.group_id: group for group in GROUPS}
VARIANTS = (
    BiasVariant("no_side", False, True),
    BiasVariant("no_switch", True, False),
    BiasVariant("no_side_switch", False, False),
)
VARIANT_BY_ID = {variant.model_id: variant for variant in VARIANTS}


def model_spec(group: PolicyGroup, variant: BiasVariant) -> dict:
    return multiseed.experiment_model_spec(
        update_mode="single",
        initialization_mode="center_observation",
        first_fixation_mode="predict",
        forgetting=group.forgetting,
        fixed_beta_u=None,
        exploration_policy=group.exploration_policy,
        enabled_biases=variant.enabled_biases,
        use_distance=True,
        fixed_gamma_obs=1.0,
        sigma_max_cap=200.0,
        lookahead_objective=group.lookahead_objective,
        lookahead_confidence_method=group.lookahead_confidence_method,
        lookahead_confidence_samples=group.lookahead_confidence_samples,
        lookahead_confidence_seed=group.lookahead_confidence_seed,
        lookahead_quadrature_order=group.lookahead_quadrature_order,
    )


def result_dir(group: PolicyGroup, variant: BiasVariant) -> Path:
    return EXPERIMENT_ROOT / group.group_id / "data" / variant.model_id


def parse_groups(value: str) -> tuple[PolicyGroup, ...]:
    if str(value).strip().lower() == "all":
        return GROUPS
    ids = tuple(part.strip() for part in str(value).split(",") if part.strip())
    invalid = [group_id for group_id in ids if group_id not in GROUP_BY_ID]
    if not ids or invalid or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid or repeated group IDs: {invalid}.")
    return tuple(GROUP_BY_ID[group_id] for group_id in ids)


def parse_variants(value: str) -> tuple[BiasVariant, ...]:
    if str(value).strip().lower() == "all":
        return VARIANTS
    ids = tuple(part.strip() for part in str(value).split(",") if part.strip())
    invalid = [model_id for model_id in ids if model_id not in VARIANT_BY_ID]
    if not ids or invalid or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid or repeated bias variant IDs: {invalid}.")
    return tuple(VARIANT_BY_ID[model_id] for model_id in ids)


def build_cells(
    groups: tuple[PolicyGroup, ...],
    variants: tuple[BiasVariant, ...],
    datasets: tuple[str, ...],
) -> tuple[ExperimentCell, ...]:
    return tuple(
        ExperimentCell(group, variant, dataset)
        for group in groups
        for variant in variants
        for dataset in datasets
    )


def build_tasks(
    cells: tuple[ExperimentCell, ...],
    data_dir: str | Path,
    seed_root: int,
    seed_count: int,
) -> list[multiseed.FitTask]:
    fit_seeds = multiseed.generate_fit_seeds(seed_root, seed_count)
    tasks: list[multiseed.FitTask] = []
    for cell in cells:
        tasks.extend(
            multiseed.build_tasks(
                (cell.dataset,),
                data_dir,
                result_dir(cell.group, cell.variant),
                fit_seeds,
                model_spec(cell.group, cell.variant),
                BOUND_PRESET,
                cell.group.optimizer,
            )
        )
    paths = [task.result_path.resolve() for task in tasks]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Experiment registry produced duplicate result paths.")
    return tasks


def _load_rank_item(item: tuple[str, Path]) -> tuple[str, analysis.FitScore]:
    key, path = item
    return key, analysis.load_fit_rank((key, path))


def load_initial_ranked_scores(
    cells: tuple[ExperimentCell, ...],
    data_dir: str | Path,
    seed_root: int,
    workers: int,
) -> dict[ExperimentCell, list[analysis.FitScore]]:
    initial_tasks = build_tasks(cells, data_dir, seed_root, INITIAL_SEEDS)
    tasks_by_path = {task.result_path.resolve(): task for task in initial_tasks}
    missing = [task.result_path for task in initial_tasks if not task.result_path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Initial 100-seed stage is incomplete; missing {len(missing)} results."
        )
    cell_by_key = {cell.key: cell for cell in cells}
    items: list[tuple[str, Path]] = []
    for cell in cells:
        cell_dir = result_dir(cell.group, cell.variant) / cell.dataset
        paths = sorted(cell_dir.glob("*.joblib"))
        initial_paths = [
            path
            for path in paths
            if path.resolve() in tasks_by_path
        ]
        if len(initial_paths) != INITIAL_SEEDS:
            raise ValueError(
                f"Expected {INITIAL_SEEDS} initial results for {cell.key}, "
                f"found {len(initial_paths)}."
            )
        items.extend((cell.key, path) for path in initial_paths)

    worker_count = min(int(workers), len(items))
    if worker_count < 1:
        raise ValueError("workers must be >= 1.")
    if worker_count == 1:
        loaded = [_load_rank_item(item) for item in items]
    else:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            mp_context=get_context("spawn"),
        ) as executor:
            loaded = list(executor.map(_load_rank_item, items, chunksize=1))

    grouped = {cell: [] for cell in cells}
    for key, score in loaded:
        grouped[cell_by_key[key]].append(score)
    return grouped


def expansion_cells_from_ranked(
    ranked_by_cell: dict[ExperimentCell, list[analysis.FitScore]],
    minimum_effective: int = MIN_EFFECTIVE_SEEDS,
) -> tuple[ExperimentCell, ...]:
    if int(minimum_effective) < 1:
        raise ValueError("minimum_effective must be >= 1.")
    expanded: list[ExperimentCell] = []
    for cell, scores in ranked_by_cell.items():
        count, gap, threshold, significant = analysis.detect_high_quality_count(scores)
        print(
            f"Basin {cell.key}: selected={count}/{len(scores)} "
            f"first_gap={gap:.9g} threshold={threshold:.9g} "
            f"significant={significant} expand={count < minimum_effective}",
            flush=True,
        )
        if count < minimum_effective:
            expanded.append(cell)
    return tuple(expanded)


def run_tasks(
    tasks: list[multiseed.FitTask],
    *,
    max_workers: int,
    skip_existing: bool,
    dry_run: bool,
    peak_rss_gib: float | None = None,
    require_memory_check: bool = True,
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

    profile_tasks = [
        task for task in pending if task.optimizer == "profile_de_lbfgsb"
    ]
    if profile_tasks and require_memory_check:
        if peak_rss_gib is None:
            raise ValueError(
                "--peak-rss-gib is required before launching formal "
                "profile_de_lbfgsb fits. Run --phase smoke first."
            )
        required_gib, available_gib = multiseed.validate_memory_capacity(
            peak_rss_gib,
            min(int(max_workers), len(pending)),
        )
        print(
            f"Memory safety check passed: required={required_gib:.2f} GiB "
            f"MemAvailable={available_gib:.2f} GiB",
            flush=True,
        )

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("smoke", "initial", "expand", "all", "validate"),
        default="all",
    )
    parser.add_argument("--groups", default="all")
    parser.add_argument("--variants", default="all")
    parser.add_argument("--datasets", default=",".join(multiseed.DEFAULT_DATASETS))
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--minimum-effective", type=int, default=MIN_EFFECTIVE_SEEDS)
    parser.add_argument("--max-workers", type=int, default=100)
    parser.add_argument("--analysis-workers", type=int, default=64)
    parser.add_argument(
        "--peak-rss-gib",
        type=float,
        default=None,
        help=(
            "Peak RSS measured from a confidence smoke fit; required for "
            "formal profile_de_lbfgsb phases."
        ),
    )
    parser.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_workers < 1 or args.analysis_workers < 1:
        parser.error("worker counts must be >= 1.")
    if args.minimum_effective < 1:
        parser.error("--minimum-effective must be >= 1.")
    try:
        groups = parse_groups(args.groups)
        variants = parse_variants(args.variants)
        datasets = multiseed.parse_datasets(args.datasets)
        cells = build_cells(groups, variants, datasets)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.phase == "smoke":
        smoke_cells = build_cells(groups, variants, ("Xixi_new",))
        tasks = build_tasks(smoke_cells, args.data_dir, args.seed_root, 1)
        return run_tasks(
            tasks,
            max_workers=args.max_workers,
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
            peak_rss_gib=args.peak_rss_gib,
            require_memory_check=False,
        )

    if args.phase in {"initial", "all"}:
        initial_tasks = build_tasks(cells, args.data_dir, args.seed_root, INITIAL_SEEDS)
        status = run_tasks(
            initial_tasks,
            max_workers=args.max_workers,
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
            peak_rss_gib=args.peak_rss_gib,
        )
        if status or args.dry_run or args.phase == "initial":
            return status

    try:
        ranked = load_initial_ranked_scores(
            cells,
            args.data_dir,
            args.seed_root,
            args.analysis_workers,
        )
        expanded_cells = expansion_cells_from_ranked(
            ranked,
            args.minimum_effective,
        )
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    final_cells = set(expanded_cells)
    final_tasks: list[multiseed.FitTask] = []
    for cell in cells:
        count = EXPANDED_SEEDS if cell in final_cells else INITIAL_SEEDS
        final_tasks.extend(build_tasks((cell,), args.data_dir, args.seed_root, count))

    if args.phase in {"expand", "all"}:
        status = run_tasks(
            final_tasks,
            max_workers=args.max_workers,
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
            peak_rss_gib=args.peak_rss_gib,
        )
        if status or args.dry_run:
            return status

    invalid = multiseed.invalid_result_tasks(final_tasks, args.analysis_workers)
    print(
        f"Validated {len(final_tasks) - len(invalid)}/{len(final_tasks)} final "
        f"results; invalid={len(invalid)} expanded_cells={len(expanded_cells)}",
        flush=True,
    )
    return 1 if invalid else 0


if __name__ == "__main__":
    raise SystemExit(main())
