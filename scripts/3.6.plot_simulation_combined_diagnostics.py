from __future__ import annotations

import argparse
import csv
import importlib.util
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any
import types

import joblib


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)
sys.modules[__name__].__dict__.update(globals())

from model.utils import expand_sigma_prior_model_specs, model_spec_suffix, normalize_model_spec


SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"
SIMULATION_FIT_DIR = PROJECT_ROOT / "outputs" / "simulation_fit"
SIMULATION_FIGS_DIR = PROJECT_ROOT / "scripts" / "simulation_figs"


@dataclass(frozen=True)
class SimulationCombinedTask:
    dataset: str
    optimizer: str
    simulation_data_path: Path
    fit_output_dir: Path
    simulation_update_mode: str
    simulation_normalization: str
    simulation_biases: str
    sigma_prior_mode: str
    sigma_prior_value: float
    fit_update_mode: str
    fit_normalization: str
    fit_biases: str
    fit_model_spec: dict[str, Any]
    fixation_node: int
    title: str
    trim_largest: int
    output_path: Path


@dataclass(frozen=True)
class TaskResult:
    dataset: str
    simulation_update_mode: str
    simulation_normalization: str
    fit_update_mode: str
    fit_normalization: str
    sigma_prior_mode: str
    sigma_prior_value: float
    output_path: Path
    elapsed_seconds: float
    status: str


def _print_task_start(prefix: str, **items: object) -> None:
    """并行生成仿真诊断图时先输出当前组合，方便追踪任务状态。"""
    details = " ".join(f"{key}={value}" for key, value in items.items())
    print(f"[{prefix}] start {details}", flush=True)


def _load_script_module(module_name: str, script_name: str):
    spec = importlib.util.spec_from_file_location(module_name, PROJECT_ROOT / "scripts" / script_name)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load script module {script_name}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


combined_script = _load_script_module("combined_diagnostics_for_simulation", "3.5.plot_combined_diagnostics.py")


def _normalize_dataset_name(dataset: str) -> str:
    name = str(dataset).strip()
    if not name:
        raise ValueError("Dataset names must not be empty.")
    for suffix in ("_sim_clean.joblib", "_clean.joblib", ".joblib", "_sim_clean", "_clean"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def parse_csv_values(value: str, label: str) -> list[str]:
    values = [part.strip() for part in str(value).split(",") if part.strip()]
    if not values:
        raise ValueError(f"At least one {label} must be provided.")
    return values


def parse_datasets(datasets: str) -> list[str]:
    return [_normalize_dataset_name(item) for item in parse_csv_values(datasets, "dataset")]


def parse_choice_list(value: str, valid_values: tuple[str, ...], label: str) -> list[str]:
    choices = parse_csv_values(value, label)
    invalid = [choice for choice in choices if choice not in valid_values]
    if invalid:
        raise ValueError(
            f"Invalid {label}: {','.join(invalid)}. Valid values are: {','.join(valid_values)}."
        )
    return choices


def _metadata_path_from_simulation_path(joblib_path: str | Path) -> Path:
    path = Path(joblib_path)
    name = path.name
    if not name.endswith("_sim_clean.joblib"):
        raise ValueError(f"Simulation joblib must end with '_sim_clean.joblib': {path}")
    return path.with_name(name[: -len("_sim_clean.joblib")] + "_sim_metadata.joblib")


def _load_simulation_model_spec(joblib_path: str | Path) -> dict:
    metadata = _load_simulation_metadata(joblib_path)
    if "model_spec" not in metadata:
        metadata_path = _metadata_path_from_simulation_path(joblib_path)
        raise ValueError(f"Simulation metadata is missing 'model_spec': {metadata_path}")
    return normalize_model_spec(metadata["model_spec"])


def _load_simulation_metadata(joblib_path: str | Path) -> dict:
    metadata_path = _metadata_path_from_simulation_path(joblib_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Could not find simulation metadata file: {metadata_path}")
    metadata = joblib.load(metadata_path)
    if not isinstance(metadata, dict):
        raise TypeError(f"Simulation metadata must be a dict, got {type(metadata).__name__}.")
    return metadata


def _true_behavioral_params_from_metadata(metadata: dict[str, Any]) -> dict[str, list[tuple[str, float]]] | None:
    if "explore_params" not in metadata or "choice_params" not in metadata:
        return None
    return combined_script.summary_script.extract_behavioral_params(
        {"params": metadata["explore_params"]},
        {"params": metadata["choice_params"]},
    )


def _true_obs_sigma_profile_from_metadata(
    metadata: dict[str, Any],
    fixation_node: int,
    stage: str,
) -> dict[str, Any] | None:
    if "explore_params" not in metadata:
        return None
    return combined_script.obs_sigma_script.compute_obs_sigma_profile(
        payload={"params": metadata["explore_params"]},
        fixation_node=fixation_node,
        stage=stage,
        l=1.0,
    )


def discover_simulation_joblib_paths(datasets: list[str], simulation_data_dir: str | Path) -> list[Path]:
    root = Path(simulation_data_dir)
    paths: list[Path] = []
    for dataset in datasets:
        paths.extend(sorted(root.glob(f"**/{_normalize_dataset_name(dataset)}_sim_clean.joblib")))
    unique_paths: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique_paths.append(path)
    if not unique_paths:
        raise FileNotFoundError(
            f"Could not find any simulation joblib files under {root} for datasets={datasets!r}"
        )
    return unique_paths


def _result_prefix(dataset: str, optimizer: str) -> str:
    # dataset may be a full simulation joblib path; only the filename belongs in result names.
    return f"{_normalize_dataset_name(Path(dataset).name)}_sim_{str(optimizer).lower()}"


def _fit_result_dir(output_dir: str | Path, model_spec: dict) -> Path:
    return Path(output_dir) / model_spec_suffix(model_spec)


def _fit_result_dirs(output_dir: str | Path, model_spec: dict) -> list[Path]:
    """兼容当前平铺结果目录，以及旧版可能出现的双层 spec 目录。"""
    base_dir = _fit_result_dir(output_dir, model_spec)
    legacy_dir = base_dir / model_spec_suffix(model_spec)
    if legacy_dir == base_dir:
        return [base_dir]
    return [base_dir, legacy_dir]


def _resolve_fit_output_dir(fit_output_dir: str | Path) -> Path:
    """把误传成 simulation 数据目录的 fit_output_dir 自动回正到 simulation_fit。"""
    path = Path(fit_output_dir)
    simulation_root = SIMULATION_DIR.resolve()
    try:
        if path.resolve() == simulation_root or path.resolve().is_relative_to(simulation_root):
            return SIMULATION_FIT_DIR
    except FileNotFoundError:
        if path == SIMULATION_DIR or simulation_root in path.parents:
            return SIMULATION_FIT_DIR
    return path


def _candidate_fit_roots(fit_output_dir: str | Path) -> list[Path]:
    """优先查仓库标准 simulation_fit，再退回用户显式传入的目录。"""
    preferred = _normalize_fit_output_dir(fit_output_dir)
    fallback = _resolve_fit_output_dir(fit_output_dir)
    standard = Path(SIMULATION_FIT_DIR)
    roots: list[Path] = []
    for root in (preferred, fallback, standard):
        if root not in roots:
            roots.append(root)
    return roots


def _normalize_fit_output_dir(fit_output_dir: str | Path) -> Path:
    """把错误传入 simulation 数据目录的 fit_output_dir 回正到 simulation_fit。"""
    resolved = _resolve_fit_output_dir(fit_output_dir)
    if resolved != Path(fit_output_dir):
        return resolved
    return Path(fit_output_dir)


def _fit_paths(
    simulation_joblib_path: str | Path,
    optimizer: str,
    output_dir: str | Path,
    fit_model_spec: dict | None = None,
) -> tuple[Path, Path, Path]:
    model_spec = (
        _load_simulation_model_spec(simulation_joblib_path)
        if fit_model_spec is None
        else normalize_model_spec(fit_model_spec)
    )
    prefix = _result_prefix(simulation_joblib_path, optimizer)
    candidate_dirs: list[Path] = []
    for root in _candidate_fit_roots(output_dir):
        for result_dir in _fit_result_dirs(root, model_spec):
            if result_dir not in candidate_dirs:
                candidate_dirs.append(result_dir)
    missing_candidates: list[tuple[Path, Path, Path]] = []
    for result_dir in candidate_dirs:
        belief_path = result_dir / f"{prefix}_exploration_belief.joblib"
        exploration_path = result_dir / f"{prefix}_exploration_params.joblib"
        choice_path = result_dir / f"{prefix}_choice_params.joblib"
        if belief_path.exists() and exploration_path.exists() and choice_path.exists():
            return belief_path, exploration_path, choice_path
        missing_candidates.append((belief_path, exploration_path, choice_path))

    checked = "\n".join(
        f"  - {belief}\n    {exploration}\n    {choice}"
        for belief, exploration, choice in missing_candidates
    )
    raise FileNotFoundError(
        "Could not find simulation fit result files for this simulation dataset.\n"
        f"Checked candidate locations:\n{checked}"
    )


def _figure_dir(
    figs_dir: str | Path,
    model_spec: dict,
) -> Path:
    return Path(figs_dir) / model_spec_suffix(model_spec)


def default_max_workers(n_tasks: int) -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(int(n_tasks), max(1, cpu_count // 2)))


def load_simulation_combined_inputs(
    optimizer: str,
    simulation_data_path: str | Path,
    fit_output_dir: str | Path,
    fixation_node: int = 3,
    fit_model_spec: dict | None = None,
) -> dict[str, Any]:
    data_path = Path(simulation_data_path)
    simulation_metadata = _load_simulation_metadata(data_path)
    if "model_spec" not in simulation_metadata:
        metadata_path = _metadata_path_from_simulation_path(data_path)
        raise ValueError(f"Simulation metadata is missing 'model_spec': {metadata_path}")
    simulation_model_spec = normalize_model_spec(simulation_metadata["model_spec"])
    model_spec = (
        simulation_model_spec if fit_model_spec is None else normalize_model_spec(fit_model_spec)
    )
    belief_path, exploration_path, choice_path = _fit_paths(
        data_path,
        optimizer,
        fit_output_dir,
        fit_model_spec=model_spec,
    )
    df = combined_script.summary_script.load_trial_dataframe(data_path)
    belief_payload = combined_script.summary_script.load_belief_payload(belief_path)
    exploration_payload = combined_script.summary_script._load_params_payload(exploration_path, "exploration")
    choice_payload = combined_script.summary_script._load_params_payload(choice_path, "choice")

    exploration_metrics = combined_script.summary_script.compute_stepwise_top1_accuracy(belief_payload, df)
    choice_metrics = combined_script.summary_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    behavioral_params = combined_script.summary_script.extract_behavioral_params(exploration_payload, choice_payload)
    true_behavioral_params = _true_behavioral_params_from_metadata(simulation_metadata)
    belief_metrics = combined_script.belief_script.compute_belief_over_time(
        combined_script.belief_script.load_belief_payload(belief_path),
        params_payload=combined_script.belief_script.load_params_payload(exploration_path),
    )
    obs_profiles = []
    for stage in combined_script.obs_sigma_script._stages_for_update_mode(model_spec["update_mode"]):
        fit_profile = combined_script.obs_sigma_script.compute_obs_sigma_profile(
            payload=exploration_payload,
            fixation_node=fixation_node,
            stage=stage,
            l=1.0,
        )
        true_profile = _true_obs_sigma_profile_from_metadata(
            simulation_metadata,
            fixation_node=fixation_node,
            stage=stage,
        )
        if true_profile is not None:
            fit_profile = dict(fit_profile)
            fit_profile["true_profile"] = true_profile
        obs_profiles.append(fit_profile)
    return {
        "data_path": data_path,
        "simulation_model_spec": simulation_model_spec,
        "model_spec": model_spec,
        "belief_path": belief_path,
        "exploration_path": exploration_path,
        "choice_path": choice_path,
        "exploration_metrics": exploration_metrics,
        "choice_metrics": choice_metrics,
        "behavioral_params": behavioral_params,
        "true_behavioral_params": true_behavioral_params,
        "belief_metrics": belief_metrics,
        "obs_profiles": obs_profiles,
    }


def _output_path_for_task(
    figs_dir: str | Path,
    dataset: str,
    optimizer: str,
    simulation_model_spec: dict,
    fit_model_spec: dict,
) -> Path:
    sim_suffix = model_spec_suffix(simulation_model_spec)
    fit_suffix = model_spec_suffix(fit_model_spec)
    spec_part = f"sim-{sim_suffix}" if sim_suffix == fit_suffix else f"sim-{sim_suffix}__fit-{fit_suffix}"
    return _figure_dir(figs_dir, fit_model_spec) / (
        f"{dataset}__{spec_part}__{str(optimizer).lower()}_combined_diagnostics.png"
    )


def run_single_simulation_combined_task(
    optimizer: str,
    simulation_data_path: str | Path,
    fit_output_dir: str | Path,
    fixation_node: int,
    title: str,
    trim_largest: int,
    output_path: str | Path,
    fit_model_spec: dict | None = None,
) -> Path:
    diagnostics = load_simulation_combined_inputs(
        optimizer,
        simulation_data_path,
        fit_output_dir,
        fixation_node=fixation_node,
        fit_model_spec=fit_model_spec,
    )
    return combined_script.plot_combined_diagnostics(
        diagnostics,
        output_path,
        title,
        trim_largest=trim_largest,
    )


def expand_tasks(
    datasets: list[str],
    optimizer: str,
    simulation_data_dir: str | Path,
    fit_output_dir: str | Path,
    fixation_node: int,
    title: str,
    trim_largest: int,
    simulation_update_modes: list[str],
    simulation_normalizations: list[str],
    sigma_prior_modes: list[str],
    sigma_prior_value: float | None,
    figs_dir: str | Path = SIMULATION_FIGS_DIR,
) -> list[SimulationCombinedTask]:
    tasks: list[SimulationCombinedTask] = []
    for data_path in discover_simulation_joblib_paths(datasets, simulation_data_dir):
        model_spec = _load_simulation_model_spec(data_path)
        if model_spec["update_mode"] not in simulation_update_modes:
            continue
        if model_spec["normalization"] not in simulation_normalizations:
            continue
        sim_biases = "none" if not model_spec["enabled_biases"] else ",".join(model_spec["enabled_biases"])
        for fit_spec in [
            fit_spec
            for sigma_mode in sigma_prior_modes
            for fit_spec in expand_sigma_prior_model_specs(
                model_spec,
                sigma_prior_mode=sigma_mode,
                sigma_prior_value=sigma_prior_value,
            )
        ]:
            fit_biases = "none" if not fit_spec["enabled_biases"] else ",".join(fit_spec["enabled_biases"])
            tasks.append(
                SimulationCombinedTask(
                    dataset=_normalize_dataset_name(data_path.stem),
                    optimizer=optimizer,
                    simulation_data_path=Path(data_path),
                    fit_output_dir=Path(fit_output_dir),
                    simulation_update_mode=model_spec["update_mode"],
                    simulation_normalization=model_spec["normalization"],
                    simulation_biases=sim_biases,
                    sigma_prior_mode=str(fit_spec["sigma_prior_mode"]),
                    sigma_prior_value=float(fit_spec["sigma_prior_value"]),
                    fit_update_mode=fit_spec["update_mode"],
                    fit_normalization=fit_spec["normalization"],
                    fit_biases=fit_biases,
                    fit_model_spec=fit_spec,
                    fixation_node=int(fixation_node),
                    title=title,
                    trim_largest=int(trim_largest),
                    output_path=_output_path_for_task(
                        figs_dir,
                        _normalize_dataset_name(data_path.stem),
                        optimizer,
                        model_spec,
                        fit_spec,
                    ),
                )
            )
    if not tasks:
        raise FileNotFoundError(
            "No simulation joblib files matched the requested update_mode/normalization filters."
        )
    return tasks


def task_output_exists(task: SimulationCombinedTask) -> bool:
    return task.output_path.exists()


def run_task(task: SimulationCombinedTask) -> TaskResult:
    start = time.perf_counter()
    _print_task_start(
        "plot-sim-combined",
        dataset=task.dataset,
        data_path=task.simulation_data_path,
        sim_update=task.simulation_update_mode,
        sim_norm=task.simulation_normalization,
        sim_biases=task.simulation_biases,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        fit_update=task.fit_update_mode,
        fit_norm=task.fit_normalization,
        fit_biases=task.fit_biases,
        output=task.output_path,
    )
    run_single_simulation_combined_task(
        optimizer=task.optimizer,
        simulation_data_path=task.simulation_data_path,
        fit_output_dir=task.fit_output_dir,
        fixation_node=task.fixation_node,
        title=task.title,
        trim_largest=task.trim_largest,
        output_path=task.output_path,
        fit_model_spec=task.fit_model_spec,
    )
    return TaskResult(
        dataset=task.dataset,
        simulation_update_mode=task.simulation_update_mode,
        simulation_normalization=task.simulation_normalization,
        fit_update_mode=task.fit_update_mode,
        fit_normalization=task.fit_normalization,
        sigma_prior_mode=task.sigma_prior_mode,
        sigma_prior_value=task.sigma_prior_value,
        output_path=task.output_path,
        elapsed_seconds=float(time.perf_counter() - start),
        status="ok",
    )


def write_summary(results: list[TaskResult], summary_path: str | Path) -> Path:
    path = Path(summary_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "simulation_update_mode",
                "simulation_normalization",
                "fit_update_mode",
                "fit_normalization",
                "sigma_prior_mode",
                "sigma_prior_value",
                "status",
                "elapsed_seconds",
                "output_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "dataset": result.dataset,
                    "simulation_update_mode": result.simulation_update_mode,
                    "simulation_normalization": result.simulation_normalization,
                    "fit_update_mode": result.fit_update_mode,
                    "fit_normalization": result.fit_normalization,
                    "sigma_prior_mode": result.sigma_prior_mode,
                    "sigma_prior_value": f"{result.sigma_prior_value:.6f}",
                    "status": result.status,
                    "elapsed_seconds": f"{result.elapsed_seconds:.6f}",
                    "output_path": str(result.output_path),
                }
            )
    return path


def run_grid(
    tasks: list[SimulationCombinedTask],
    max_workers: int | None,
    dry_run: bool,
    skip_existing: bool,
    summary_path: str | Path,
) -> int:
    results: list[TaskResult] = []
    runnable: list[SimulationCombinedTask] = []
    for task in tasks:
        if skip_existing and task_output_exists(task):
            results.append(
                TaskResult(
                    task.dataset,
                    task.simulation_update_mode,
                    task.simulation_normalization,
                    task.fit_update_mode,
                    task.fit_normalization,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "skipped",
                )
            )
            continue
        if dry_run:
            print(task.output_path)
            results.append(
                TaskResult(
                    task.dataset,
                    task.simulation_update_mode,
                    task.simulation_normalization,
                    task.fit_update_mode,
                    task.fit_normalization,
                    task.sigma_prior_mode,
                    task.sigma_prior_value,
                    task.output_path,
                    0.0,
                    "dry_run",
                )
            )
            continue
        runnable.append(task)
    if runnable:
        workers = int(max_workers) if max_workers is not None else default_max_workers(len(runnable))
        workers = max(1, min(workers, len(runnable)))
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_task, task): task for task in runnable}
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(
        key=lambda item: (
            item.dataset,
            item.simulation_update_mode,
            item.simulation_normalization,
            item.fit_update_mode,
            item.fit_normalization,
            item.sigma_prior_mode,
            item.sigma_prior_value,
        )
    )
    write_summary(results, summary_path)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    # 只需要指定数据集前缀，simulation spec 会从 metadata 中自动读取。
    parser = argparse.ArgumentParser(description="Plot combined diagnostics for simulated data fits.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument(
        "--simulation-update-modes",
        "--update-modes",
        "--update-mode",
        dest="simulation_update_modes",
        type=str,
        default="single,init_sigma,separate",
    )
    parser.add_argument(
        "--simulation-normalizations",
        "--normalizations",
        "--normalization",
        dest="simulation_normalizations",
        type=str,
        default="raw,global_scaling,stepwise_zscore",
    )
    parser.add_argument("--fit-output-dir", type=Path, default=SIMULATION_FIT_DIR)
    parser.add_argument("--figs-dir", type=Path, default=SIMULATION_FIGS_DIR)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument("--fixation-node", type=int, default=3)
    parser.add_argument("--title", type=str, default="Simulation Combined Diagnostics")
    parser.add_argument("--trim-largest", type=int, default=9)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument(
        "--sigma-prior-mode",
        type=str,
        default="learn",
        help="Comma-separated fit sigma_prior modes to plot: learn, fixed, or both.",
    )
    parser.add_argument(
        "--sigma-prior",
        type=float,
        default=10,
        help="Fixed fit sigma_prior value used when sigma_prior_mode includes fixed.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summary-path", type=Path, default=None)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        simulation_update_modes = parse_choice_list(
            args.simulation_update_modes,
            ("single", "init_sigma", "separate"),
            "simulation update mode",
        )
        simulation_normalizations = parse_choice_list(
            args.simulation_normalizations,
            ("raw", "global_scaling", "stepwise_zscore"),
            "simulation normalization",
        )
        sigma_prior_modes = parse_choice_list(
            args.sigma_prior_mode,
            ("learn", "fixed", "both"),
            "sigma_prior_mode",
        )
        if args.sigma_prior is None and any(mode in {"fixed", "both"} for mode in sigma_prior_modes):
            parser.error("--sigma-prior is required when sigma_prior_mode includes fixed or both.")
    except ValueError as exc:
        parser.error(str(exc))

    fit_output_dir = _normalize_fit_output_dir(args.fit_output_dir)

    tasks = expand_tasks(
        datasets=datasets,
        optimizer=args.optimizer,
        simulation_data_dir=args.simulation_data_dir,
        fit_output_dir=fit_output_dir,
        fixation_node=args.fixation_node,
        title=args.title,
        trim_largest=args.trim_largest,
        simulation_update_modes=simulation_update_modes,
        simulation_normalizations=simulation_normalizations,
        sigma_prior_modes=sigma_prior_modes,
        sigma_prior_value=args.sigma_prior,
        figs_dir=args.figs_dir,
    )
    n_tasks = len(tasks)
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")
    if n_tasks == 1 and not args.dry_run:
        task = tasks[0]
        output_path = args.output_path if args.output_path is not None else task.output_path
        saved_path = run_single_simulation_combined_task(
            optimizer=task.optimizer,
            simulation_data_path=task.simulation_data_path,
            fit_output_dir=task.fit_output_dir,
            fixation_node=task.fixation_node,
            title=task.title,
            trim_largest=task.trim_largest,
            output_path=output_path,
            fit_model_spec=task.fit_model_spec,
        )
        print(f"Saved figure: {saved_path}")
        return 0
    return run_grid(
        tasks=tasks,
        max_workers=args.max_workers,
        dry_run=bool(args.dry_run),
        skip_existing=bool(args.skip_existing),
        summary_path=args.summary_path or args.figs_dir / "simulation_combined_parallel_summary.csv",
    )


if __name__ == "__main__":
    raise SystemExit(main())
