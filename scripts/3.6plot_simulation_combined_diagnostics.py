from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.utils import model_spec_suffix, normalize_model_spec


SIMULATION_DIR = PROJECT_ROOT / "data" / "simulation"
SIMULATION_FIT_DIR = PROJECT_ROOT / "outputs" / "simulation_fit"
SIMULATION_FIGS_DIR = PROJECT_ROOT / "scripts" / "simulation_figs"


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


def parse_bias_specs(value: str) -> list[str]:
    specs = [part.strip() for part in str(value).split(";") if part.strip()]
    if not specs:
        raise ValueError("At least one bias specification must be provided.")
    return specs


def parse_biases(biases_text: str) -> tuple[str, ...]:
    text = str(biases_text).strip().lower()
    if text in {"", "none"}:
        return ()
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    dedup: list[str] = []
    for token in tokens:
        if token not in dedup:
            dedup.append(token)
    return tuple(dedup)


def _spec(update_mode: str, normalization: str, biases: str) -> dict:
    return normalize_model_spec(
        {
            "update_mode": update_mode,
            "normalization": normalization,
            "enabled_biases": parse_biases(biases),
        }
    )


def _simulation_data_path(
    dataset: str,
    simulation_data_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    path = Path(simulation_data_dir) / model_spec_suffix(_spec(update_mode, normalization, biases)) / (
        f"{_normalize_dataset_name(dataset)}_sim_clean.joblib"
    )
    if not path.exists():
        raise FileNotFoundError(f"Could not find simulation data file: {path}")
    return path


def _result_prefix(dataset: str, optimizer: str) -> str:
    return f"{_normalize_dataset_name(dataset)}_sim_{str(optimizer).lower()}"


def _fit_result_dir(
    output_dir: str | Path,
    simulation_update_mode: str,
    simulation_normalization: str,
    simulation_biases: str,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    sim_suffix = model_spec_suffix(
        _spec(simulation_update_mode, simulation_normalization, simulation_biases)
    )
    fit_suffix = model_spec_suffix(_spec(update_mode, normalization, biases))
    return Path(output_dir) / sim_suffix / fit_suffix


def _fit_paths(
    dataset: str,
    optimizer: str,
    output_dir: str | Path,
    simulation_update_mode: str,
    simulation_normalization: str,
    simulation_biases: str,
    update_mode: str,
    normalization: str,
    biases: str,
) -> tuple[Path, Path, Path]:
    result_dir = _fit_result_dir(
        output_dir,
        simulation_update_mode,
        simulation_normalization,
        simulation_biases,
        update_mode,
        normalization,
        biases,
    )
    prefix = _result_prefix(dataset, optimizer)
    belief_path = result_dir / f"{prefix}_exploration_belief.joblib"
    exploration_path = result_dir / f"{prefix}_exploration_params.joblib"
    choice_path = result_dir / f"{prefix}_choice_params.joblib"
    for path in (belief_path, exploration_path, choice_path):
        if not path.exists():
            raise FileNotFoundError(f"Could not find simulation fit result file: {path}")
    return belief_path, exploration_path, choice_path


def _figure_dir(
    figs_dir: str | Path,
    update_mode: str,
    normalization: str,
    biases: str,
) -> Path:
    return Path(figs_dir) / model_spec_suffix(_spec(update_mode, normalization, biases))


def load_simulation_combined_inputs(
    dataset: str,
    optimizer: str,
    simulation_data_dir: str | Path,
    fit_output_dir: str | Path,
    simulation_update_mode: str,
    simulation_normalization: str,
    simulation_biases: str,
    fit_update_mode: str,
    fit_normalization: str,
    fit_biases: str,
    fixation_node: int = 3,
) -> dict[str, Any]:
    data_path = _simulation_data_path(
        dataset,
        simulation_data_dir,
        simulation_update_mode,
        simulation_normalization,
        simulation_biases,
    )
    belief_path, exploration_path, choice_path = _fit_paths(
        dataset,
        optimizer,
        fit_output_dir,
        simulation_update_mode,
        simulation_normalization,
        simulation_biases,
        fit_update_mode,
        fit_normalization,
        fit_biases,
    )
    df = combined_script.summary_script.load_trial_dataframe(data_path)
    belief_payload = combined_script.summary_script.load_belief_payload(belief_path)
    exploration_payload = combined_script.summary_script._load_params_payload(exploration_path, "exploration")
    choice_payload = combined_script.summary_script._load_params_payload(choice_path, "choice")

    exploration_metrics = combined_script.summary_script.compute_stepwise_top1_accuracy(belief_payload, df)
    choice_metrics = combined_script.summary_script.compute_choice_accuracy_metrics(choice_payload, belief_payload, df)
    behavioral_params = combined_script.summary_script.extract_behavioral_params(exploration_payload, choice_payload)
    belief_metrics = combined_script.belief_script.compute_belief_over_time(
        combined_script.belief_script.load_belief_payload(belief_path),
        params_payload=combined_script.belief_script.load_params_payload(exploration_path),
    )
    obs_profiles = [
        combined_script.obs_sigma_script.compute_obs_sigma_profile(
            payload=exploration_payload,
            fixation_node=fixation_node,
            stage=stage,
            l=1.0,
        )
        for stage in combined_script.obs_sigma_script._stages_for_update_mode(fit_update_mode)
    ]
    return {
        "data_path": data_path,
        "belief_path": belief_path,
        "exploration_path": exploration_path,
        "choice_path": choice_path,
        "exploration_metrics": exploration_metrics,
        "choice_metrics": choice_metrics,
        "behavioral_params": behavioral_params,
        "belief_metrics": belief_metrics,
        "obs_profiles": obs_profiles,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot combined diagnostics for simulated data fits.")
    parser.add_argument("--datasets", type=str, default="Yaya_mask,eyeMovement_Yaya_20sessions,Xixi")
    parser.add_argument("--simulation-data-dir", type=Path, default=SIMULATION_DIR)
    parser.add_argument("--fit-output-dir", type=Path, default=SIMULATION_FIT_DIR)
    parser.add_argument("--figs-dir", type=Path, default=SIMULATION_FIGS_DIR)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--optimizer", type=str, default="de_lbfgsb")
    parser.add_argument("--simulation-update-modes", type=str, default="init_sigma")
    parser.add_argument("--simulation-normalizations", type=str, default="global_scaling")
    parser.add_argument("--simulation-biases", type=str, default="side,switch,class")
    parser.add_argument("--update-mode", "--update-modes", dest="update_modes", type=str, default="init_sigma")
    parser.add_argument("--normalization", "--normalizations", dest="normalizations", type=str, default="global_scaling")
    parser.add_argument("--biases", type=str, default="side,switch,class")
    parser.add_argument("--fixation-node", type=int, default=3)
    parser.add_argument("--title", type=str, default="Simulation Combined Diagnostics")
    parser.add_argument("--trim-largest", type=int, default=9)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        datasets = parse_datasets(args.datasets)
        sim_update_modes = parse_choice_list(args.simulation_update_modes, ("single", "init_sigma", "separate"), "simulation_update_mode")
        sim_normalizations = parse_choice_list(args.simulation_normalizations, ("raw", "global_scaling", "stepwise_zscore"), "simulation_normalization")
        sim_biases = parse_bias_specs(args.simulation_biases)
        fit_update_modes = parse_choice_list(args.update_modes, ("single", "init_sigma", "separate"), "update_mode")
        fit_normalizations = parse_choice_list(args.normalizations, ("raw", "global_scaling", "stepwise_zscore"), "normalization")
        fit_biases = parse_bias_specs(args.biases)
    except ValueError as exc:
        parser.error(str(exc))

    n_tasks = (
        len(datasets)
        * len(sim_update_modes)
        * len(sim_normalizations)
        * len(sim_biases)
        * len(fit_update_modes)
        * len(fit_normalizations)
        * len(fit_biases)
    )
    if args.output_path is not None and n_tasks != 1:
        parser.error("--output-path can only be used when exactly one plot is requested.")

    for dataset in datasets:
        for sim_update in sim_update_modes:
            for sim_norm in sim_normalizations:
                for sim_bias in sim_biases:
                    sim_suffix = model_spec_suffix(_spec(sim_update, sim_norm, sim_bias))
                    for fit_update in fit_update_modes:
                        for fit_norm in fit_normalizations:
                            for fit_bias in fit_biases:
                                diagnostics = load_simulation_combined_inputs(
                                    dataset,
                                    args.optimizer,
                                    args.simulation_data_dir,
                                    args.fit_output_dir,
                                    sim_update,
                                    sim_norm,
                                    sim_bias,
                                    fit_update,
                                    fit_norm,
                                    fit_bias,
                                    fixation_node=args.fixation_node,
                                )
                                if args.output_path is None:
                                    output_path = _figure_dir(args.figs_dir, fit_update, fit_norm, fit_bias) / (
                                        f"{dataset}__sim-{sim_suffix}__{str(args.optimizer).lower()}_combined_diagnostics.png"
                                    )
                                else:
                                    output_path = args.output_path
                                title = (
                                    f"{args.title}: {dataset} | "
                                    f"sim={sim_update}/{sim_norm} | fit={fit_update}/{fit_norm}"
                                )
                                saved_path = combined_script.plot_combined_diagnostics(
                                    diagnostics,
                                    output_path,
                                    title,
                                    trim_largest=args.trim_largest,
                                )
                                print(f"Simulation data file: {diagnostics['data_path']}")
                                print(f"Belief file: {diagnostics['belief_path']}")
                                print(f"Exploration params file: {diagnostics['exploration_path']}")
                                print(f"Choice params file: {diagnostics['choice_path']}")
                                print(f"Saved figure: {saved_path}")


if __name__ == "__main__":
    main()
