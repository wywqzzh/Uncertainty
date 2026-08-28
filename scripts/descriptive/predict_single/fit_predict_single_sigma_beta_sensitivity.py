#!/usr/bin/env python
"""Fit Xixi_new sigma-cap and conditional signed-beta sensitivity models."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import fit_exploration_multiseed as multiseed  # noqa: E402
from scripts.descriptive.predict_single import (  # noqa: E402
    fit_predict_single_fixed_beta_forgetting as fixed,
)
from uncertainty.model.descriptive.params import (  # noqa: E402
    DESCRIPTIVE_SIGMA_MAX_CAP_LIMIT,
    exploration_optimizer_bounds,
    exploration_param_keys,
)
from uncertainty.paths import EXPLORATION_DIR, PROCESSED_DATA_DIR  # noqa: E402


DATASET = "Xixi_new"
SIGMA_OUTPUT_ROOT = (
    EXPLORATION_DIR / "02_predict_single" / "sigma_max_sensitivity"
)
SIGNED_OUTPUT_ROOT = (
    EXPLORATION_DIR / "02_predict_single" / "signed_beta_sensitivity"
)
SIGMA_BOUND_PRESET = "wide_noise_single_bias4"
SIGNED_PRESETS = {
    1: "wide_noise_single_bias4_signed_vd_50_10",
    2: "wide_noise_single_bias4_signed_vd_100_20",
    3: "wide_noise_single_bias4_signed_vd_200_40",
}
INITIAL_SEEDS = 30
FINAL_SEEDS = 100


@dataclass(frozen=True)
class SensitivityCell:
    variant: fixed.BiasVariant
    fixed_beta_u: float
    sigma_max_cap: float
    stage: str
    signed_level: int | None = None

    @property
    def bound_preset(self) -> str:
        if self.stage == "sigma":
            return SIGMA_BOUND_PRESET
        if self.signed_level not in SIGNED_PRESETS:
            raise ValueError(f"Invalid signed beta level: {self.signed_level}.")
        return SIGNED_PRESETS[int(self.signed_level)]

    @property
    def result_root(self) -> Path:
        cap_token = f"cap-{self.sigma_max_cap:g}"
        if self.stage == "sigma":
            return SIGMA_OUTPUT_ROOT / "data" / cap_token
        return (
            SIGNED_OUTPUT_ROOT
            / "data"
            / cap_token
            / f"bounds-{int(self.signed_level)}"
        )

    @property
    def key(self) -> str:
        return (
            f"{self.stage}/cap-{self.sigma_max_cap:g}/"
            f"{self.variant.model_id}"
        )


def build_cells(
    variants: tuple[fixed.BiasVariant, ...],
    anchors: dict[tuple[str, str], float],
    *,
    sigma_max_cap: float,
    stage: str,
    signed_level: int | None,
) -> tuple[SensitivityCell, ...]:
    cap = float(sigma_max_cap)
    if (
        not cap > 10.0
        or cap > DESCRIPTIVE_SIGMA_MAX_CAP_LIMIT
    ):
        raise ValueError(
            f"sigma_max_cap must be in (10, "
            f"{DESCRIPTIVE_SIGMA_MAX_CAP_LIMIT:g}], got {sigma_max_cap}."
        )
    if stage not in {"sigma", "signed"}:
        raise ValueError(f"stage must be 'sigma' or 'signed', got {stage!r}.")
    if stage == "sigma" and signed_level is not None:
        raise ValueError("signed_level is only valid for stage='signed'.")
    if stage == "signed" and signed_level not in SIGNED_PRESETS:
        raise ValueError(f"signed_level must be one of {tuple(SIGNED_PRESETS)}.")
    return tuple(
        SensitivityCell(
            variant=variant,
            fixed_beta_u=float(anchors[(variant.model_id, DATASET)]),
            sigma_max_cap=cap,
            stage=stage,
            signed_level=signed_level,
        )
        for variant in variants
    )


def model_spec(cell: SensitivityCell) -> dict:
    spec = multiseed.experiment_model_spec(
        forgetting=True,
        fixed_beta_u=cell.fixed_beta_u,
        exploration_policy="direct",
        enabled_biases=cell.variant.enabled_biases,
        use_distance=True,
        fixed_gamma_obs=1.0,
        sigma_max_cap=cell.sigma_max_cap,
    )
    keys = exploration_param_keys(spec)
    bounds = exploration_optimizer_bounds(spec, cell.bound_preset)
    if "beta_u" in keys or "retention" not in keys:
        raise RuntimeError(f"Invalid optimizer keys for {cell.key}: {keys}")
    if cell.stage == "sigma":
        if bounds["beta_v"] != (0.0, 20.0) or bounds["beta_d"] != (0.0, 3.0):
            raise RuntimeError("Sigma-cap stage must preserve beta_v/beta_d bounds.")
    else:
        if bounds["beta_v"][0] >= 0.0 or bounds["beta_d"][0] >= 0.0:
            raise RuntimeError("Signed-beta stage must allow negative beta_v/beta_d.")
    return spec


def build_tasks(
    cells: tuple[SensitivityCell, ...],
    data_dir: str | Path,
    seed_root: int,
    seed_count: int,
) -> list[multiseed.FitTask]:
    seeds = multiseed.generate_fit_seeds(seed_root, seed_count)
    tasks: list[multiseed.FitTask] = []
    for cell in cells:
        tasks.extend(
            multiseed.build_tasks(
                (DATASET,),
                data_dir,
                cell.result_root / cell.variant.model_id,
                seeds,
                model_spec(cell),
                cell.bound_preset,
            )
        )
    paths = [task.result_path.resolve() for task in tasks]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Sensitivity registry produced duplicate result paths.")
    return tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sigma", "signed"), required=True)
    parser.add_argument("--sigma-max-cap", type=float, required=True)
    parser.add_argument("--signed-level", type=int, choices=tuple(SIGNED_PRESETS))
    parser.add_argument("--variants", default="all")
    parser.add_argument("--n-seeds", type=int, default=INITIAL_SEEDS)
    parser.add_argument("--seed-root", type=int, default=20260717)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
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
    if args.n_seeds < 1 or args.n_seeds > FINAL_SEEDS:
        parser.error(f"--n-seeds must be within [1, {FINAL_SEEDS}].")
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1.")
    try:
        variants = fixed.parse_variants(args.variants)
        anchors = fixed.load_beta_u_anchors()
        cells = build_cells(
            variants,
            anchors,
            sigma_max_cap=args.sigma_max_cap,
            stage=args.stage,
            signed_level=args.signed_level,
        )
        tasks = build_tasks(cells, args.data_dir, args.seed_root, args.n_seeds)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.validate_only:
        invalid = multiseed.invalid_result_tasks(tasks, min(args.max_workers, 64))
        print(
            f"Validated {len(tasks) - len(invalid)}/{len(tasks)} results; "
            f"invalid={len(invalid)}",
            flush=True,
        )
        return 1 if invalid else 0
    return fixed.run_tasks(
        tasks,
        max_workers=args.max_workers,
        skip_existing=bool(args.skip_existing),
        dry_run=bool(args.dry_run),
    )


if __name__ == "__main__":
    raise SystemExit(main())
