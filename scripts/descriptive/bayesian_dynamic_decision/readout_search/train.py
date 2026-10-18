#!/usr/bin/env python
"""Fit one readout candidate, preserving the last optimizer state for continuation."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch
from torch import nn

from scripts.descriptive.bayesian_dynamic_decision.common import (
    SCHEMA,
    build_model,
    default_config,
    evaluate_model,
    load_dataset,
    load_result,
    make_tensors,
    save_result,
)
from scripts.descriptive.bayesian_dynamic_decision.fit import (
    HISTORY_KEYS,
    observation_parameters,
    train_epoch,
)
from uncertainty.bayesian_dynamic_decision.readouts import DecisionReadout


def _configuration(config, seed, max_epochs, patience, trial_limit):
    result = default_config("linear", "node_linear")
    for key, value in deepcopy(config).items():
        if key in ("task", "model", "training"):
            result[key].update(value)
        else:
            result[key] = value
    if max_epochs < 1 or patience < 1 or (trial_limit is not None and trial_limit < 1):
        raise ValueError("max_epochs, patience and any trial_limit must be positive.")
    if "dataset" not in result or "decision_readouts" not in result["model"]:
        raise ValueError("config requires dataset and model.decision_readouts.")
    if result["model"].get("hidden_size", 16) != 16:
        raise ValueError("Readout searches keep the STOP hidden size fixed at 16.")
    result["model"].update(readout="linear", choice_readout="node_linear", hidden_size=16)
    result["seed"] = seed
    result["training"].update(max_epochs=max_epochs, patience=patience, trial_limit=trial_limit)
    return result


def _comparable(config):
    result = deepcopy(config)
    result["training"].pop("max_epochs", None)
    if isinstance(result.get("experiment"), dict):
        result["experiment"].pop("stage", None)
    return result


def _check_configuration(saved, requested, path):
    if _comparable(saved) != _comparable(requested):
        raise ValueError(f"Configuration differs from {path}; use another output or --fresh.")


def _initialize_modules(model, config, seed):
    """Give each module the same initialization independently of its partners."""
    for name, size, outputs, offset in (("fixation", 43, 14, 101), ("choice", 28, 8, 202)):
        with torch.random.fork_rng(devices=[]):
            # These temporary modules are on CPU; leave CUDA's random stream alone.
            torch.random.default_generator.manual_seed(seed + offset)
            head = DecisionReadout(size, outputs, **config["model"]["decision_readouts"][name])
        getattr(model, f"{name}_head").load_state_dict(head.state_dict())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 303)
        encoder = nn.Sequential(nn.Linear(28, 16, dtype=torch.float64), nn.Tanh())
        head = nn.Linear(16, 2, bias=False, dtype=torch.float64)
        nn.init.zeros_(head.weight)
    model.stop_encoder.load_state_dict(encoder.state_dict())
    model.stop_head.load_state_dict(head.state_dict())


def _state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        array = value.detach().cpu().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _save_resume(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _summary(result, status):
    return {
        "candidate": result["config"].get("experiment", result["config"]["model"]["decision_readouts"]),
        "dataset": result["dataset"],
        "seed": result["fit_seed"],
        "status": status,
        "best_epoch": result["best_epoch"],
        "epochs": result["epochs"],
        "stop_reason": result["stop_reason"],
        "fit_seconds": result["fit_seconds"],
        "validation": result["validation"]["selection_score"],
    }


def _evaluate_test(result, prepared, device):
    model = build_model(result["config"], prepared["geometry"]).to(device)
    model.load_state_dict({key: torch.from_numpy(value).to(device) for key, value in result["state_dict"].items()})
    test_data = {**prepared, "subsets": {"test": prepared["subsets"]["test"]}}
    tensors = make_tensors(test_data, result["config"], device)["test"]
    result["test"] = evaluate_model(model, tensors, prepared["subsets"]["test"],
                                    prepared["geometry"], result["config"]["training"]["batch_size"])


def fit_one(config, output_path, seed=1234, device="cuda", max_epochs=500,
            patience=100, trial_limit=None, resume=True, evaluate_test=False):
    """Fit train/validation only; an explicit evaluate_test=True unlocks test evaluation.

    The joblib artifact contains the best validation model. The sibling
    ``.resume.pt`` contains the last model, optimizer and random streams, so a
    larger epoch budget continues exactly where training stopped.
    """
    config = _configuration(config, seed, max_epochs, patience, trial_limit)
    output_path = Path(output_path)
    resume_path = output_path.with_suffix(".resume.pt")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device)

    prepared = load_dataset(config["dataset"], config, trial_limit)
    training = config["training"]
    for subset in ("train", "validation"):
        if not prepared["subsets"][subset]["trials"].trial_count:
            raise ValueError(f"{subset} has no trials.")
    lengths = prepared["subsets"]["train"]["trials"].lengths
    train_mean_length = float(lengths.mean())
    events = np.bincount(lengths)
    at_risk = events[::-1].cumsum()[::-1]
    hazard = (events + .5) / (at_risk + 1.)
    config["model"]["stop_baseline"] = np.log(hazard / (1. - hazard)).tolist()

    if not resume:
        output_path.unlink(missing_ok=True)
        resume_path.unlink(missing_ok=True)
    previous = None
    if resume and output_path.exists():
        previous = load_result(output_path)
        _check_configuration(previous["config"], config, output_path)
        if previous["split"] != prepared["split"]:
            raise ValueError(f"Session split differs from {output_path}.")
        if previous["stop_reason"] == "patience" or previous["epochs"] >= max_epochs:
            if evaluate_test and "test" not in previous:
                _evaluate_test(previous, prepared, device)
                save_result(output_path, previous)
            summary = _summary(previous, "skipped")
            print(json.dumps(summary), flush=True)
            return summary
        if not resume_path.exists():
            raise ValueError(f"Cannot extend {output_path} without its last-state checkpoint {resume_path}.")

    # make_tensors sees only these two subsets during every search fit.
    search_data = {**prepared, "subsets": {key: prepared["subsets"][key] for key in ("train", "validation")}}
    values = make_tensors(search_data, config, device)
    model = build_model(config, prepared["geometry"])
    _initialize_modules(model, config, seed)
    initial_state = model.state_dict()
    initial_hash = _state_hash(initial_state)
    module_hashes = {
        name: _state_hash({key: value for key, value in initial_state.items()
                          if key.startswith(prefixes)})
        for name, prefixes in {
            "fixation": ("fixation_head.",), "choice": ("choice_head.",),
            "stop": ("stop_encoder.", "stop_head.", "stop_baseline"), "belief": ("belief.",),
        }.items()
    }
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    best_score = meaningful_score = np.inf
    stale = best_epoch = completed_epochs = 0
    best_state = best_metrics = None
    history = []
    elapsed_before = 0.
    resumed = False

    if resume and resume_path.exists():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        _check_configuration(checkpoint["target_config"], config, resume_path)
        if checkpoint["split"] != prepared["split"]:
            raise ValueError(f"Session split differs from {resume_path}.")
        if checkpoint["initial_state_sha256"] != initial_hash:
            raise ValueError(f"Module initialization differs from {resume_path}.")
        completed_epochs = checkpoint["epochs"]
        if completed_epochs > max_epochs or (previous is not None and completed_epochs < previous["epochs"]):
            raise ValueError(f"Epoch budget or result is inconsistent with {resume_path}.")
        model.load_state_dict(checkpoint["last_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for parameter, state in optimizer.state.items():
            for name, value in state.items():
                if torch.is_tensor(value) and name != "step":
                    state[name] = value.to(parameter.device)
        rng.bit_generator.state = checkpoint["np_rng_state"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if device.type == "cuda" and checkpoint["cuda_rng_state_all"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        best_score = checkpoint["best_score"]
        meaningful_score = checkpoint["meaningful_score"]
        stale = checkpoint["stale"]
        best_epoch = checkpoint["best_epoch"]
        best_state = checkpoint["best_state"]
        best_metrics = checkpoint["best_metrics"]
        history = checkpoint["history"]
        elapsed_before = checkpoint["elapsed_seconds"]
        resumed = True

    started = perf_counter()

    def save_checkpoint():
        _save_resume(resume_path, {
            "target_config": deepcopy(config), "split": prepared["split"],
            "last_state_dict": _cpu_tree(model.state_dict()),
            "optimizer_state_dict": _cpu_tree(optimizer.state_dict()),
            "np_rng_state": rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "best_state": best_state, "best_metrics": best_metrics,
            "best_score": best_score, "meaningful_score": meaningful_score,
            "best_epoch": best_epoch, "stale": stale, "history": history,
            "epochs": completed_epochs,
            "elapsed_seconds": elapsed_before + perf_counter() - started,
            "initial_state_sha256": initial_hash, "initial_module_sha256": module_hashes,
        })

    for epoch in range(completed_epochs + 1, max_epochs + 1):
        if stale >= patience:
            break
        row = {"epoch": epoch, **train_epoch(model, optimizer, values["train"], train_mean_length, training, rng)}
        summaries = {
            key: evaluate_model(model, values[key], search_data["subsets"][key],
                                prepared["geometry"], training["batch_size"])
            for key in ("train", "validation")
        }
        score = summaries["validation"]["selection_score"]
        row.update(observation_parameters(model))
        for subset, metrics in summaries.items():
            row.update({f"{subset}_{key}": metrics[key] for key in HISTORY_KEYS})
        history.append(row)
        completed_epochs = epoch
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}
            best_metrics = summaries
        threshold = meaningful_score - abs(meaningful_score) * training["relative_improvement"]
        if not np.isfinite(meaningful_score) or score < threshold:
            meaningful_score, stale = score, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            elapsed = elapsed_before + perf_counter() - started
            candidate = config.get("experiment", config["model"]["decision_readouts"])
            print(f"{candidate} seed={seed} epoch={epoch} best_validation={best_score:.6f} elapsed={elapsed:.1f}s", flush=True)
        if epoch % 25 == 0:
            save_checkpoint()
        if stale >= patience:
            break

    save_checkpoint()
    if best_state is None:
        raise ValueError("Training produced no finite validation score.")
    data_path = Path(prepared["path"])
    result = {
        "schema_version": SCHEMA, "dataset": config["dataset"], "model": "linear", "fit_seed": seed,
        "config": config, "split": prepared["split"],
        "data_path": str(data_path.relative_to(ROOT)) if data_path.is_relative_to(ROOT) else str(data_path),
        "state_dict": best_state, "train_mean_length": train_mean_length, "history": history,
        "best_epoch": best_epoch, "epochs": completed_epochs,
        "stop_reason": "patience" if stale >= patience else "max_epochs",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "fit_seconds": elapsed_before + perf_counter() - started,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "device": str(device), "torch_version": str(torch.__version__),
        "train": best_metrics["train"], "validation": best_metrics["validation"],
        "initial_state_sha256": initial_hash, "initial_module_sha256": module_hashes,
        "fit_result": {"objective_value": best_metrics["train"]["selection_score"]},
    }
    if evaluate_test:
        _evaluate_test(result, prepared, device)
    save_result(output_path, result)
    summary = _summary(result, "resumed" if resumed else "fitted")
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Complete or partial candidate configuration JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Best-model joblib artifact path.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda", help="PyTorch device, for example cpu, cuda or cuda:0.")
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--trial-limit", type=int)
    parser.add_argument("--evaluate-test", action="store_true", help="Explicitly evaluate the best model on test.")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing result/resume states and fit from initialization.")
    args = parser.parse_args(argv)
    with args.config.open() as stream:
        config = json.load(stream)
    fit_one(config, args.output, seed=args.seed, device=args.device, max_epochs=args.max_epochs,
            patience=args.patience, trial_limit=args.trial_limit, resume=not args.fresh,
            evaluate_test=args.evaluate_test)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
