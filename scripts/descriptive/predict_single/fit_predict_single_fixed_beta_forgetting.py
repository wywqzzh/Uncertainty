#!/usr/bin/env python
"""Fit predict-single forgetting models with catalog-derived fixed beta_u."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import fit_exploration_multiseed as multiseed  # noqa: E402
from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from uncertainty.model.descriptive.params import exploration_param_keys  # noqa: E402
from uncertainty.paths import EXPLORATION_DIR, PROCESSED_DATA_DIR  # noqa: E402


EXPERIMENT_ROOT = EXPLORATION_DIR / "02_predict_single"
SOURCE_DATA_ROOT = (
    EXPERIMENT_ROOT / "bias_ablation_gamma1_wide_noise" / "data"
)
OUTPUT_ROOT = EXPERIMENT_ROOT / "direct_forget_fixed_beta_u"
CATALOG_PATH = SOURCE_DATA_ROOT / "fit_catalog.joblib"
BOUND_PRESET = "wide_noise_single_bias4"
INITIAL_SEEDS = 100
EXPANDED_SEEDS = 200
MIN_EFFECTIVE_SEEDS = 20

EXPECTED_BETA_U = {
    ("all5", "Yaya_mask"): 1.3522118641,
    ("all5", "eyeMovement_Yaya_20sessions"): 1.20409031401,
    ("all5", "Xixi"): 1.1070815209,
    ("all5", "Xixi_new"): 0.997288989074,
    ("no_side", "Yaya_mask"): 1.25768812912,
    ("no_side", "eyeMovement_Yaya_20sessions"): 1.17307110789,
    ("no_side", "Xixi"): 1.09485861726,
    ("no_side", "Xixi_new"): 0.9891172088,
    ("no_switch", "Yaya_mask"): 1.30719379884,
    ("no_switch", "eyeMovement_Yaya_20sessions"): 1.20136959594,
    ("no_switch", "Xixi"): 1.12814962724,
    ("no_switch", "Xixi_new"): 1.11739242143,
    ("no_side_switch", "Yaya_mask"): 1.21629674813,
    ("no_side_switch", "eyeMovement_Yaya_20sessions"): 1.17975574601,
    ("no_side_switch", "Xixi"): 1.1148103463,
    ("no_side_switch", "Xixi_new"): 1.11009445599,
}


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
    variant: BiasVariant
    dataset: str
    fixed_beta_u: float

    @property
    def key(self) -> str:
        return f"{self.variant.model_id}/{self.dataset}"


VARIANTS = (
    BiasVariant("all5", True, True),
    BiasVariant("no_side", False, True),
    BiasVariant("no_switch", True, False),
    BiasVariant("no_side_switch", False, False),
)
VARIANT_BY_ID = {variant.model_id: variant for variant in VARIANTS}


def load_beta_u_anchors(
    catalog_path: str | Path = CATALOG_PATH,
) -> dict[tuple[str, str], float]:
    catalog = joblib.load(Path(catalog_path))
    if (
        not isinstance(catalog, dict)
        or int(catalog.get("schema_version", -1)) != 1
        or catalog.get("group_id") != "direct"
    ):
        raise ValueError(f"Invalid direct no-forgetting fit catalog: {catalog_path}")
    anchors: dict[tuple[str, str], float] = {}
    for variant in VARIANTS:
        model = catalog["models"].get(variant.model_id)
        if not isinstance(model, dict):
            raise ValueError(f"Catalog is missing model {variant.model_id}.")
        for dataset in multiseed.DEFAULT_DATASETS:
            dataset_catalog = model["datasets"].get(dataset)
            if not isinstance(dataset_catalog, dict):
                raise ValueError(
                    f"Catalog is missing {variant.model_id}/{dataset}."
                )
            values = np.asarray(
                [
                    float(record["params"]["beta_u"])
                    for record in dataset_catalog["records"]
                    if bool(record["selected"])
                ],
                dtype=np.float64,
            )
            if values.size == 0 or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"No finite selected beta_u values for "
                    f"{variant.model_id}/{dataset}."
                )
            anchor = float(np.median(values))
            expected = EXPECTED_BETA_U[(variant.model_id, dataset)]
            if not np.isclose(anchor, expected, rtol=0.0, atol=5e-11):
                raise RuntimeError(
                    f"beta_u anchor changed for {variant.model_id}/{dataset}: "
                    f"catalog={anchor:.12g}, expected={expected:.12g}."
                )
            anchors[(variant.model_id, dataset)] = anchor
    return anchors


def parse_variants(value: str) -> tuple[BiasVariant, ...]:
    if str(value).strip().lower() == "all":
        return VARIANTS
    ids = tuple(part.strip() for part in str(value).split(",") if part.strip())
    invalid = [model_id for model_id in ids if model_id not in VARIANT_BY_ID]
    if not ids or invalid or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid or repeated bias variant IDs: {invalid}.")
    return tuple(VARIANT_BY_ID[model_id] for model_id in ids)


def build_cells(
    variants: tuple[BiasVariant, ...],
    datasets: tuple[str, ...],
    anchors: dict[tuple[str, str], float],
) -> tuple[ExperimentCell, ...]:
    cells: list[ExperimentCell] = []
    for variant in variants:
        for dataset in datasets:
            key = (variant.model_id, dataset)
            if key not in anchors:
                raise ValueError(f"Missing beta_u anchor for {key}.")
            cells.append(ExperimentCell(variant, dataset, float(anchors[key])))
    return tuple(cells)


def model_spec(cell: ExperimentCell) -> dict:
    spec = multiseed.experiment_model_spec(
        forgetting=True,
        fixed_beta_u=cell.fixed_beta_u,
        exploration_policy="direct",
        enabled_biases=cell.variant.enabled_biases,
        use_distance=True,
        fixed_gamma_obs=1.0,
        sigma_max_cap=200.0,
    )
    keys = exploration_param_keys(spec)
    if "beta_u" in keys or "retention" not in keys:
        raise RuntimeError(
            f"Invalid fixed-beta_u optimizer keys for {cell.key}: {keys}"
        )
    return spec


def result_dir(variant: BiasVariant) -> Path:
    return OUTPUT_ROOT / "data" / variant.model_id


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
                result_dir(cell.variant),
                fit_seeds,
                model_spec(cell),
                BOUND_PRESET,
            )
        )
    paths = [task.result_path.resolve() for task in tasks]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Experiment registry produced duplicate result paths.")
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
    missing = [task.result_path for task in initial_tasks if not task.result_path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Initial 100-seed stage is incomplete; missing {len(missing)} results."
        )
    items = [
        (cell.key, task.result_path)
        for cell in cells
        for task in initial_tasks
        if (
            task.dataset == cell.dataset
            and task.result_path.parent.parent.resolve()
            == result_dir(cell.variant).resolve()
        )
    ]
    if len(items) != len(initial_tasks):
        raise RuntimeError("Could not align initial fit tasks with experiment cells.")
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

    cell_by_key = {cell.key: cell for cell in cells}
    grouped = {cell: [] for cell in cells}
    for key, score in loaded:
        grouped[cell_by_key[key]].append(score)
    return grouped


def expansion_cells_from_ranked(
    ranked_by_cell: dict[ExperimentCell, list[analysis.FitScore]],
    minimum_effective: int = MIN_EFFECTIVE_SEEDS,
) -> tuple[ExperimentCell, ...]:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("smoke", "initial", "expand", "all", "validate"),
        default="all",
    )
    parser.add_argument("--variants", default="all")
    parser.add_argument("--datasets", default=",".join(multiseed.DEFAULT_DATASETS))
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--minimum-effective", type=int, default=MIN_EFFECTIVE_SEEDS)
    parser.add_argument("--max-workers", type=int, default=100)
    parser.add_argument("--analysis-workers", type=int, default=64)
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
        variants = parse_variants(args.variants)
        datasets = multiseed.parse_datasets(args.datasets)
        anchors = load_beta_u_anchors()
        cells = build_cells(variants, datasets, anchors)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.phase == "smoke":
        tasks = build_tasks(cells, args.data_dir, args.seed_root, 1)
        return run_tasks(
            tasks,
            max_workers=args.max_workers,
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
        )

    if args.phase in {"initial", "all"}:
        tasks = build_tasks(cells, args.data_dir, args.seed_root, INITIAL_SEEDS)
        status = run_tasks(
            tasks,
            max_workers=args.max_workers,
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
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

    final_tasks: list[multiseed.FitTask] = []
    expanded_set = set(expanded_cells)
    for cell in cells:
        seed_count = EXPANDED_SEEDS if cell in expanded_set else INITIAL_SEEDS
        final_tasks.extend(
            build_tasks((cell,), args.data_dir, args.seed_root, seed_count)
        )

    if args.phase in {"expand", "all"}:
        status = run_tasks(
            final_tasks,
            max_workers=args.max_workers,
            skip_existing=bool(args.skip_existing),
            dry_run=bool(args.dry_run),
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
