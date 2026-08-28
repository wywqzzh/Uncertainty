#!/usr/bin/env python
"""Catalog and safely prune sigma-cap and signed-beta sensitivity fits."""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.predict_single import (  # noqa: E402
    fit_predict_single_fixed_beta_forgetting as fixed,
)
from scripts.descriptive.predict_single import (  # noqa: E402
    fit_predict_single_sigma_beta_sensitivity as fits,
)
from scripts.descriptive.core import plot_exploration_multiseed_analysis as analysis  # noqa: E402
from scripts.descriptive.maintenance import prune_predict_single_fits as prune  # noqa: E402


DATASET = fits.DATASET
EXPERIMENT_ROOT = fixed.EXPERIMENT_ROOT
CATALOG_FILENAME = "fit_catalog.joblib"


@dataclass(frozen=True)
class GroupSpec:
    group_id: str
    data_root: Path
    model_ids: tuple[str, ...]
    total_counts: tuple[int, ...]
    selected_counts: tuple[int, ...]


def group_specs() -> tuple[GroupSpec, ...]:
    model_ids = tuple(variant.model_id for variant in fixed.VARIANTS)
    return (
        GroupSpec(
            "sigma_cap_800",
            fits.SIGMA_OUTPUT_ROOT / "data" / "cap-800",
            model_ids,
            (30, 30, 30, 30),
            (30, 30, 30, 30),
        ),
        GroupSpec(
            "sigma_cap_1600",
            fits.SIGMA_OUTPUT_ROOT / "data" / "cap-1600",
            model_ids,
            (30, 30, 30, 30),
            (30, 30, 30, 30),
        ),
        GroupSpec(
            "sigma_cap_3200",
            fits.SIGMA_OUTPUT_ROOT / "data" / "cap-3200",
            model_ids,
            (100, 100, 100, 100),
            (100, 100, 100, 99),
        ),
        GroupSpec(
            "signed_beta_cap_3200_bounds_1",
            fits.SIGNED_OUTPUT_ROOT / "data" / "cap-3200" / "bounds-1",
            ("no_switch", "no_side_switch"),
            (30, 30),
            (30, 30),
        ),
    )


def _load_records(paths: list[Path], workers: int) -> list[dict[str, object]]:
    worker_count = min(int(workers), len(paths))
    if worker_count < 1:
        raise ValueError("workers must be >= 1.")
    values = [str(path.resolve()) for path in paths]
    if worker_count == 1:
        return [prune.load_rank_record(value) for value in values]
    with ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=get_context("spawn"),
    ) as executor:
        return list(executor.map(prune.load_rank_record, values, chunksize=1))


def catalog_group(
    group: GroupSpec,
    workers: int,
) -> tuple[dict[str, object], list[Path], dict[str, set[Path]]]:
    models: dict[str, object] = {}
    rejected: list[Path] = []
    selected_by_model: dict[str, set[Path]] = {}
    for index, model_id in enumerate(group.model_ids):
        dataset_dir = group.data_root / model_id / DATASET
        paths = sorted(dataset_dir.glob("*.joblib"))
        expected_total = int(group.total_counts[index])
        if len(paths) != expected_total:
            raise ValueError(
                f"Expected {expected_total} files for {group.group_id}/"
                f"{model_id}, found {len(paths)}."
            )
        records = _load_records(paths, workers)
        scores = [
            analysis.FitScore(
                dataset=DATASET,
                fit_seed=int(record["fit_seed"]),
                log_likelihood=float(record["log_likelihood"]),
                path=Path(str(record["path"])),
            )
            for record in records
        ]
        selected_count, gap, threshold, significant = (
            analysis.detect_high_quality_count(scores)
        )
        expected_selected = int(group.selected_counts[index])
        if selected_count != expected_selected:
            raise RuntimeError(
                f"Selection changed for {group.group_id}/{model_id}: "
                f"{selected_count} != {expected_selected}."
            )
        selected_paths = {
            score.path.resolve()
            for score in analysis.select_top_scores(scores, selected_count)
        }
        selected_by_model[model_id] = selected_paths
        ranked = sorted(
            records,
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
            if path not in selected_paths:
                rejected.append(path)
        models[model_id] = {
            "datasets": {
                DATASET: {
                    "total_count": len(records),
                    "selected_count": selected_count,
                    "first_gap": float(gap),
                    "threshold": float(threshold),
                    "significant": bool(significant),
                    "records": compact_records,
                }
            }
        }
        print(
            f"{group.group_id}/{model_id}: "
            f"selected={selected_count}/{len(records)}",
            flush=True,
        )
    catalog = {
        "schema_version": 1,
        "experiment": "02_predict_single",
        "group_id": group.group_id,
        "selection_rule": {
            "name": "first_significant_nll_gap",
            "minimum_gap": 2.0,
            "robust_threshold": "median(gap) + 10 * 1.4826 * MAD(gap)",
        },
        "models": models,
    }
    return catalog, rejected, selected_by_model


def validate_selected(group: GroupSpec, selected_by_model: dict[str, set[Path]]) -> None:
    for model_id, expected in selected_by_model.items():
        actual = {
            path.resolve()
            for path in (group.data_root / model_id / DATASET).glob("*.joblib")
        }
        if actual != expected:
            raise RuntimeError(
                f"Retained files changed for {group.group_id}/{model_id}."
            )


def delete_rejected(
    rejected: list[Path],
    groups: tuple[GroupSpec, ...],
    selected_by_group: dict[str, dict[str, set[Path]]],
) -> None:
    quarantine = EXPERIMENT_ROOT / ".sensitivity_prune_quarantine"
    if quarantine.exists():
        raise FileExistsError(f"Quarantine already exists: {quarantine}")
    moved: list[tuple[Path, Path]] = []
    try:
        for source in rejected:
            destination = quarantine / source.relative_to(EXPERIMENT_ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
            moved.append((source, destination))
        for group in groups:
            validate_selected(group, selected_by_group[group.group_id])
    except BaseException:
        for source, destination in reversed(moved):
            source.parent.mkdir(parents=True, exist_ok=True)
            destination.replace(source)
        if quarantine.exists():
            shutil.rmtree(quarantine)
        raise
    if quarantine.exists():
        shutil.rmtree(quarantine)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--delete", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    groups = group_specs()
    all_rejected: list[Path] = []
    selected_by_group: dict[str, dict[str, set[Path]]] = {}
    for group in groups:
        catalog, rejected, selected = catalog_group(group, args.workers)
        prune.atomic_dump_catalog(
            catalog, group.data_root / CATALOG_FILENAME
        )
        all_rejected.extend(rejected)
        selected_by_group[group.group_id] = selected
        print(
            f"Wrote {group.data_root / CATALOG_FILENAME}",
            flush=True,
        )
    rejected_bytes = sum(path.stat().st_size for path in all_rejected)
    print(
        f"Reject {len(all_rejected)} files "
        f"({rejected_bytes / (1024 ** 3):.3f} GiB).",
        flush=True,
    )
    if not args.delete:
        print("Dry run complete; no files deleted.", flush=True)
        return 0
    delete_rejected(all_rejected, groups, selected_by_group)
    print("Rejected files deleted after retained-set validation.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
