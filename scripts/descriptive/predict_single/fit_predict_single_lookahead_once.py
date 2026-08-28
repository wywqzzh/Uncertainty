#!/usr/bin/env python
"""Run one predict-single sigma-confidence lookahead exploration fit."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.descriptive.core import fit_subject_stages as staged_fit  # noqa: E402
from uncertainty.model.descriptive.fitting import get_default_explore_params  # noqa: E402
from uncertainty.model.descriptive.params import (  # noqa: E402
    DEFAULT_EXPLORE_BOUND_PRESET,
    VALID_EXPLORE_BOUND_PRESETS,
    exploration_optimizer_bounds,
    normalize_model_spec,
)
from uncertainty.outputs import (  # noqa: E402
    atomic_dump_fit_result,
    dataset_token,
    fit_result_path,
)
from uncertainty.paths import EXPLORATION_DIR, PROCESSED_DATA_DIR  # noqa: E402


THREAD_LIMIT_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}
DEFAULT_OUTPUT_DIR = EXPLORATION_DIR / "02_predict_single" / "lookahead_once" / "data"


def resolve_joblib_path(dataset: str, data_dir: Path) -> Path:
    name = str(dataset).strip()
    if name.endswith("_clean"):
        name = name[: -len("_clean")]
    path = data_dir / f"{name}_clean.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Could not find processed dataset: {path}")
    return path


def build_model_spec(
    *,
    sigma_prior: float,
    fixed_gamma_obs: float,
    sigma_max_cap: float,
) -> dict:
    """Return the one-off lookahead model requested for this experiment."""
    return normalize_model_spec(
        {
            "update_mode": "single",
            "initialization_mode": "center_observation",
            "first_fixation_mode": "predict",
            "normalization": "raw",
            "enabled_biases": ("side", "switch", "class", "tree"),
            "sigma_prior_mode": "fixed",
            "sigma_prior_value": float(sigma_prior),
            "observation_mode": "expected",
            "forgetting": False,
            "fixed_gamma_obs": float(fixed_gamma_obs),
            "sigma_max_cap": float(sigma_max_cap),
            "exploration_policy": "lookahead_focal",
            "use_distance": True,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fit one exploration-only predict-single lookahead model. "
            "Lookahead is fixed by the core model to sigma_confidence + margin confidence."
        )
    )
    parser.add_argument("--dataset", default="Xixi_new")
    parser.add_argument("--joblib-path", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fit-seed", type=int, default=20260717)
    parser.add_argument(
        "--optimizer",
        choices=("lbfgsb", "de", "de_lbfgsb", "cmaes"),
        default="de_lbfgsb",
    )
    parser.add_argument(
        "--bound-preset",
        choices=tuple(sorted(VALID_EXPLORE_BOUND_PRESETS)),
        default="wide_noise_single_bias4",
    )
    parser.add_argument("--sigma-prior", type=float, default=5.0)
    parser.add_argument("--fixed-gamma-obs", type=float, default=1.0)
    parser.add_argument("--sigma-max-cap", type=float, default=200.0)
    parser.add_argument("--trial-filter", choices=("all", "correct_only"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    for key, value in THREAD_LIMIT_ENV.items():
        os.environ.setdefault(key, value)

    args = build_parser().parse_args()
    joblib_path = (
        Path(args.joblib_path)
        if args.joblib_path is not None
        else resolve_joblib_path(args.dataset, args.data_dir)
    )
    model_spec = build_model_spec(
        sigma_prior=args.sigma_prior,
        fixed_gamma_obs=args.fixed_gamma_obs,
        sigma_max_cap=args.sigma_max_cap,
    )
    dataset_dir = Path(args.output_dir) / dataset_token(joblib_path)
    result_path = fit_result_path(
        dataset_dir,
        joblib_path,
        args.optimizer,
        model_spec,
        args.fit_seed,
    )

    print(f"joblib_path={joblib_path}")
    print(f"result_path={result_path}")
    print(f"model_spec={model_spec}")
    print(
        "note=lookahead_focal does not use beta_u; beta_u is intentionally absent "
        "from optimizer_param_keys."
    )
    if args.dry_run:
        return 0

    exploration = staged_fit.fit_exploration_stage(
        joblib_path=joblib_path,
        init_explore_params=get_default_explore_params(model_spec),
        n_restarts=1,
        seed=args.fit_seed,
        trial_filter=args.trial_filter,
        l=1.0,
        verbose=False,
        optimizer=args.optimizer,
        backend="numba",
        model_spec=model_spec,
        n_global_restarts=1,
        global_restart_workers=1,
        optimizer_bounds=exploration_optimizer_bounds(model_spec, args.bound_preset),
    )
    exploration["optimizer_bound_preset"] = str(args.bound_preset)
    result = staged_fit.build_fit_result(
        exploration,
        optimizer=args.optimizer,
        backend="numba",
        n_restarts=1,
        n_global_restarts=1,
        global_restart_workers=1,
        seed=args.fit_seed,
        l=1.0,
    )
    saved_path = atomic_dump_fit_result(result, result_path)
    print(f"saved={saved_path}")
    print(f"ll={float(exploration['ll']):.9f}")
    print(f"optimizer_param_keys={exploration['optimizer_param_keys']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
