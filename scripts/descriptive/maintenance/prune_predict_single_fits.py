#!/usr/bin/env python
"""Catalog and safely prune non-leading predict-single fit results."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uncertainty.outputs import load_fit_result  # noqa: E402
from uncertainty.paths import EXPLORATION_DIR  # noqa: E402


EXPERIMENT_ROOT = EXPLORATION_DIR / "02_predict_single"
DATASETS = (
    "Yaya_mask",
    "eyeMovement_Yaya_20sessions",
    "Xixi",
    "Xixi_new",
)
CATALOG_FILENAME = "fit_catalog.joblib"
CATALOG_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ModelEntry:
    group_id: str
    model_id: str
    data_root: Path
    total_counts: tuple[int, int, int, int]
    selected_counts: tuple[int, int, int, int]

    @property
    def key(self) -> str:
        return f"{self.group_id}:{self.model_id}"

    @property
    def model_dir(self) -> Path:
        return self.data_root / self.model_id


def model_entries() -> tuple[ModelEntry, ...]:
    direct_root = EXPERIMENT_ROOT / "bias_ablation_gamma1_wide_noise" / "data"
    direct_models = (
        ("none", (178, 187, 179, 189)),
        ("all5", (24, 31, 43, 99)),
        ("no_side", (22, 24, 50, 93)),
        ("no_switch", (30, 23, 99, 96)),
        ("no_side_switch", (27, 24, 107, 87)),
        ("no_class", (17, 144, 192, 12)),
        ("no_tree", (23, 20, 38, 96)),
        ("no_distance", (17, 16, 27, 19)),
    )
    entries = tuple(
        ModelEntry("direct", model_id, direct_root, (200, 200, 200, 200), counts)
        for model_id, counts in direct_models
    )

    policy_models = ("no_side", "no_switch", "no_side_switch")
    direct_forget_root = EXPERIMENT_ROOT / "direct_forget" / "data"
    direct_forget_counts = (
        (51, 36, 35, 59),
        (100, 24, 30, 52),
        (100, 22, 43, 48),
    )
    entries += tuple(
        ModelEntry(
            "direct_forget",
            model_id,
            direct_forget_root,
            (100, 100, 100, 100),
            selected,
        )
        for model_id, selected in zip(
            policy_models, direct_forget_counts, strict=True
        )
    )

    lookahead_root = EXPERIMENT_ROOT / "lookahead" / "data"
    lookahead_totals = (
        (200, 100, 100, 200),
        (200, 100, 100, 100),
        (200, 100, 100, 200),
    )
    lookahead_counts = (
        (16, 59, 22, 37),
        (16, 68, 36, 21),
        (19, 61, 26, 36),
    )
    entries += tuple(
        ModelEntry(
            "lookahead",
            model_id,
            lookahead_root,
            totals,
            selected,
        )
        for model_id, totals, selected in zip(
            policy_models, lookahead_totals, lookahead_counts, strict=True
        )
    )

    lookahead_forget_root = EXPERIMENT_ROOT / "lookahead_forget" / "data"
    lookahead_forget_counts = (
        (41, 94, 97, 47),
        (36, 99, 96, 41),
        (43, 93, 94, 41),
    )
    entries += tuple(
        ModelEntry(
            "lookahead_forget",
            model_id,
            lookahead_forget_root,
            (100, 100, 100, 100),
            selected,
        )
        for model_id, selected in zip(
            policy_models, lookahead_forget_counts, strict=True
        )
    )
    return entries


def fixed_beta_forgetting_entries() -> tuple[ModelEntry, ...]:
    data_root = EXPERIMENT_ROOT / "direct_forget_fixed_beta_u" / "data"
    specifications = (
        ("all5", (200, 100, 100, 100), (64, 86, 98, 100)),
        ("no_side", (200, 200, 100, 100), (3, 5, 93, 100)),
        ("no_switch", (200, 100, 100, 100), (1, 89, 91, 100)),
        ("no_side_switch", (200, 200, 100, 100), (2, 2, 92, 98)),
    )
    return tuple(
        ModelEntry(
            "direct_forget_fixed_beta_u",
            model_id,
            data_root,
            total_counts,
            selected_counts,
        )
        for model_id, total_counts, selected_counts in specifications
    )


def discover_paths(entries: tuple[ModelEntry, ...]) -> dict[tuple[str, str], list[Path]]:
    paths_by_cell: dict[tuple[str, str], list[Path]] = {}
    seen: set[Path] = set()
    for entry in entries:
        for index, dataset in enumerate(DATASETS):
            dataset_dir = entry.model_dir / dataset
            paths = sorted(dataset_dir.glob("*.joblib"))
            expected = int(entry.total_counts[index])
            if len(paths) != expected:
                raise ValueError(
                    f"Expected {expected} fit files for {entry.key}/{dataset}, "
                    f"found {len(paths)}."
                )
            for path in paths:
                resolved = path.resolve()
                if resolved in seen:
                    raise ValueError(f"Duplicate fit path: {resolved}")
                seen.add(resolved)
            paths_by_cell[(entry.key, dataset)] = paths
    return paths_by_cell


def load_rank_record(path_value: str) -> dict[str, object]:
    path = Path(path_value)
    result = load_fit_result(path, require_complete=False)
    if result["status"] != "exploration_complete":
        raise ValueError(f"Expected exploration_complete fit: {path}")
    exploration = result["exploration"]
    return {
        "path": str(path.resolve()),
        "file_size_bytes": int(path.stat().st_size),
        "fit_seed": int(result["run"]["seed"]),
        "log_likelihood": float(exploration["ll"]),
        "params": {
            str(key): float(value)
            for key, value in exploration["params"].items()
        },
        "optimizer_param_keys": tuple(exploration["optimizer_param_keys"]),
        "optimizer_bounds": {
            str(key): tuple(float(value) for value in bounds)
            for key, bounds in exploration["optimizer_bounds"].items()
        },
        "model_spec": dict(result["run"]["model_spec"]),
    }


def load_records(
    paths_by_cell: dict[tuple[str, str], list[Path]],
    workers: int,
) -> dict[tuple[str, str], list[dict[str, object]]]:
    path_items = [
        (cell, path)
        for cell, paths in paths_by_cell.items()
        for path in paths
    ]
    records_by_path: dict[Path, dict[str, object]] = {}
    path_values = [str(path.resolve()) for _, path in path_items]
    worker_count = min(int(workers), len(path_values))
    if worker_count < 1:
        raise ValueError("workers must be >= 1.")

    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=get_context("spawn"),
    ) as executor:
        for index, record in enumerate(
            executor.map(load_rank_record, path_values, chunksize=1),
            start=1,
        ):
            path = Path(str(record["path"]))
            records_by_path[path] = record
            if index % 250 == 0 or index == len(path_values):
                print(f"Loaded {index}/{len(path_values)} fit files.", flush=True)

    records_by_cell: dict[tuple[str, str], list[dict[str, object]]] = {}
    for cell, paths in paths_by_cell.items():
        records = [records_by_path[path.resolve()] for path in paths]
        seeds = [int(record["fit_seed"]) for record in records]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate fit seeds in {cell[0]}/{cell[1]}.")
        records_by_cell[cell] = records
    return records_by_cell


def select_records(
    entries: tuple[ModelEntry, ...],
    records_by_cell: dict[tuple[str, str], list[dict[str, object]]],
) -> tuple[
    dict[tuple[str, str], list[dict[str, object]]],
    dict[tuple[str, str], dict[str, float | int | bool]],
]:
    from scripts.descriptive.core import (  # Imported after worker processes start.
        plot_exploration_multiseed_analysis as analysis,
    )

    selected_by_cell: dict[tuple[str, str], list[dict[str, object]]] = {}
    selection_by_cell: dict[
        tuple[str, str], dict[str, float | int | bool]
    ] = {}
    for entry in entries:
        for index, dataset in enumerate(DATASETS):
            cell = (entry.key, dataset)
            records = records_by_cell[cell]
            scores = [
                analysis.FitScore(
                    dataset,
                    int(record["fit_seed"]),
                    float(record["log_likelihood"]),
                    Path(str(record["path"])),
                )
                for record in records
            ]
            count, gap, threshold, significant = analysis.detect_high_quality_count(
                scores
            )
            expected = int(entry.selected_counts[index])
            if count != expected:
                raise RuntimeError(
                    f"Safety check failed for {entry.key}/{dataset}: "
                    f"computed selected={count}, expected={expected}. "
                    "No files have been deleted."
                )
            selected_scores = analysis.select_top_scores(scores, count)
            selected_paths = {score.path.resolve() for score in selected_scores}
            selected = [
                record
                for record in records
                if Path(str(record["path"])).resolve() in selected_paths
            ]
            if len(selected) != expected:
                raise RuntimeError(f"Selected-path mismatch for {entry.key}/{dataset}.")
            selected_by_cell[cell] = selected
            selection_by_cell[cell] = {
                "total_count": len(records),
                "selected_count": count,
                "first_gap": float(gap),
                "threshold": float(threshold),
                "significant": bool(significant),
            }
            print(
                f"Selected {entry.key}/{dataset}: {count}/{len(records)}",
                flush=True,
            )
    return selected_by_cell, selection_by_cell


def build_catalogs(
    entries: tuple[ModelEntry, ...],
    records_by_cell: dict[tuple[str, str], list[dict[str, object]]],
    selected_by_cell: dict[tuple[str, str], list[dict[str, object]]],
    selection_by_cell: dict[
        tuple[str, str], dict[str, float | int | bool]
    ],
) -> dict[Path, dict[str, object]]:
    catalogs: dict[Path, dict[str, object]] = {}
    for data_root in sorted({entry.data_root for entry in entries}):
        group_entries = tuple(entry for entry in entries if entry.data_root == data_root)
        group_id = group_entries[0].group_id
        models: dict[str, object] = {}
        for entry in group_entries:
            datasets: dict[str, object] = {}
            for dataset in DATASETS:
                cell = (entry.key, dataset)
                selected_paths = {
                    Path(str(record["path"])).resolve()
                    for record in selected_by_cell[cell]
                }
                ranked = sorted(
                    records_by_cell[cell],
                    key=lambda record: (
                        -float(record["log_likelihood"]),
                        int(record["fit_seed"]),
                    ),
                )
                compact_records = []
                for record in ranked:
                    path = Path(str(record["path"])).resolve()
                    compact_records.append(
                        {
                            **{
                                key: value
                                for key, value in record.items()
                                if key != "path"
                            },
                            "relative_path": str(path.relative_to(EXPERIMENT_ROOT)),
                            "selected": path in selected_paths,
                        }
                    )
                datasets[dataset] = {
                    **selection_by_cell[cell],
                    "records": compact_records,
                }
            models[entry.model_id] = {"datasets": datasets}
        catalogs[data_root / CATALOG_FILENAME] = {
            "schema_version": CATALOG_SCHEMA_VERSION,
            "experiment": "02_predict_single",
            "group_id": group_id,
            "selection_rule": {
                "name": "first_significant_nll_gap",
                "minimum_gap": 2.0,
                "robust_threshold": "median(gap) + 10 * 1.4826 * MAD(gap)",
            },
            "models": models,
        }
    return catalogs


def atomic_dump_catalog(catalog: dict[str, object], path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        joblib.dump(catalog, temporary, compress=3)
        reloaded = joblib.load(temporary)
        if reloaded != catalog:
            raise RuntimeError(f"Catalog round-trip validation failed: {path}")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_cataloged_records(
    entries: tuple[ModelEntry, ...],
) -> tuple[
    dict[tuple[str, str], list[dict[str, object]]],
    dict[tuple[str, str], list[dict[str, object]]],
]:
    records_by_cell: dict[tuple[str, str], list[dict[str, object]]] = {}
    selected_by_cell: dict[tuple[str, str], list[dict[str, object]]] = {}
    catalogs = {
        data_root: joblib.load(data_root / CATALOG_FILENAME)
        for data_root in {entry.data_root for entry in entries}
    }
    for data_root, catalog in catalogs.items():
        if (
            not isinstance(catalog, dict)
            or int(catalog.get("schema_version", -1)) != CATALOG_SCHEMA_VERSION
        ):
            raise ValueError(f"Invalid fit catalog: {data_root / CATALOG_FILENAME}")

    seen: set[Path] = set()
    for entry in entries:
        catalog = catalogs[entry.data_root]
        if catalog.get("group_id") != entry.group_id:
            raise ValueError(f"Catalog group mismatch for {entry.key}.")
        model = catalog["models"].get(entry.model_id)
        if not isinstance(model, dict):
            raise ValueError(f"Catalog is missing model {entry.key}.")
        for index, dataset in enumerate(DATASETS):
            dataset_catalog = model["datasets"].get(dataset)
            if not isinstance(dataset_catalog, dict):
                raise ValueError(f"Catalog is missing {entry.key}/{dataset}.")
            compact_records = dataset_catalog.get("records")
            if not isinstance(compact_records, list):
                raise ValueError(f"Catalog records are invalid for {entry.key}/{dataset}.")
            records: list[dict[str, object]] = []
            for compact in compact_records:
                if not isinstance(compact, dict):
                    raise ValueError(f"Invalid catalog record for {entry.key}/{dataset}.")
                path = (EXPERIMENT_ROOT / str(compact["relative_path"])).resolve()
                if path in seen:
                    raise ValueError(f"Duplicate catalog path: {path}")
                seen.add(path)
                if not path.is_file():
                    raise FileNotFoundError(f"Cataloged fit file is missing: {path}")
                if path.stat().st_size != int(compact["file_size_bytes"]):
                    raise RuntimeError(f"Cataloged fit file size changed: {path}")
                records.append({**compact, "path": str(path)})

            expected_total = int(entry.total_counts[index])
            expected_selected = int(entry.selected_counts[index])
            selected = [record for record in records if bool(record["selected"])]
            if len(records) != expected_total or len(selected) != expected_selected:
                raise RuntimeError(
                    f"Catalog count mismatch for {entry.key}/{dataset}: "
                    f"total={len(records)}/{expected_total}, "
                    f"selected={len(selected)}/{expected_selected}."
                )
            actual_paths = {
                path.resolve()
                for path in (entry.model_dir / dataset).glob("*.joblib")
            }
            catalog_paths = {
                Path(str(record["path"])).resolve() for record in records
            }
            if actual_paths != catalog_paths:
                raise RuntimeError(
                    f"Directory contents changed after cataloging: "
                    f"{entry.key}/{dataset}."
                )
            records_by_cell[(entry.key, dataset)] = records
            selected_by_cell[(entry.key, dataset)] = selected
    return records_by_cell, selected_by_cell


def rejected_paths(
    records_by_cell: dict[tuple[str, str], list[dict[str, object]]],
    selected_by_cell: dict[tuple[str, str], list[dict[str, object]]],
) -> list[Path]:
    selected = {
        Path(str(record["path"])).resolve()
        for records in selected_by_cell.values()
        for record in records
    }
    all_paths = {
        Path(str(record["path"])).resolve()
        for records in records_by_cell.values()
        for record in records
    }
    return sorted(all_paths - selected)


def validate_remaining(
    entries: tuple[ModelEntry, ...],
    selected_by_cell: dict[tuple[str, str], list[dict[str, object]]],
) -> None:
    for entry in entries:
        for dataset in DATASETS:
            cell = (entry.key, dataset)
            expected_paths = {
                Path(str(record["path"])).resolve()
                for record in selected_by_cell[cell]
            }
            actual_paths = {
                path.resolve()
                for path in (entry.model_dir / dataset).glob("*.joblib")
            }
            if actual_paths != expected_paths:
                raise RuntimeError(
                    f"Remaining-file validation failed for {entry.key}/{dataset}."
                )


def delete_rejected_safely(
    rejected: list[Path],
    entries: tuple[ModelEntry, ...],
    selected_by_cell: dict[tuple[str, str], list[dict[str, object]]],
) -> None:
    quarantine = EXPERIMENT_ROOT / ".prune_quarantine"
    if quarantine.exists():
        raise FileExistsError(
            f"Refusing to prune while quarantine already exists: {quarantine}"
        )
    moved: list[tuple[Path, Path]] = []
    try:
        for index, source in enumerate(rejected, start=1):
            destination = quarantine / source.relative_to(EXPERIMENT_ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
            moved.append((source, destination))
            if index % 500 == 0 or index == len(rejected):
                print(f"Staged {index}/{len(rejected)} rejected files.", flush=True)
        validate_remaining(entries, selected_by_cell)
    except BaseException:
        for source, destination in reversed(moved):
            source.parent.mkdir(parents=True, exist_ok=True)
            destination.replace(source)
        if quarantine.exists():
            shutil.rmtree(quarantine)
        raise

    shutil.rmtree(quarantine)
    validate_remaining(entries, selected_by_cell)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        choices=("legacy", "direct_forget_fixed_beta_u"),
        default="legacy",
        help="Fit-result group to catalog and prune.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=64,
        help="Parallel readers used to build the fit catalogs.",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete rejected full results after catalog and safety validation.",
    )
    parser.add_argument(
        "--from-catalog",
        action="store_true",
        help="Use already verified catalogs instead of rereading full fit files.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    entries = (
        model_entries()
        if args.group == "legacy"
        else fixed_beta_forgetting_entries()
    )
    if args.from_catalog:
        records_by_cell, selected_by_cell = load_cataloged_records(entries)
        print("Verified all cataloged paths, sizes, and selected counts.", flush=True)
    else:
        paths_by_cell = discover_paths(entries)
        records_by_cell = load_records(paths_by_cell, args.workers)
        selected_by_cell, selection_by_cell = select_records(entries, records_by_cell)
        catalogs = build_catalogs(
            entries,
            records_by_cell,
            selected_by_cell,
            selection_by_cell,
        )
        for path, catalog in catalogs.items():
            atomic_dump_catalog(catalog, path)
            print(f"Wrote and verified catalog: {path}", flush=True)

    rejected = rejected_paths(records_by_cell, selected_by_cell)
    rejected_bytes = sum(path.stat().st_size for path in rejected)
    retained_count = sum(len(records) for records in selected_by_cell.values())
    print(
        f"Retain {retained_count} files; reject {len(rejected)} files "
        f"({rejected_bytes / (1024 ** 3):.2f} GiB).",
        flush=True,
    )
    if not args.delete:
        print("Dry run complete; no fit files were deleted.", flush=True)
        return 0

    delete_rejected_safely(rejected, entries, selected_by_cell)
    print("Rejected fit files deleted after retained-set validation.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
