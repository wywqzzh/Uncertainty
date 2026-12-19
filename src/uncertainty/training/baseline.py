"""Jointly fit Bayesian dynamic decision fixation, stopping and choice parameters."""

from __future__ import annotations

import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from uncertainty.config import default_config
from uncertainty.data.datasets import load_dataset, make_tensors
from uncertainty.data.splits import input_hashes
from uncertainty.evaluation.prediction import evaluate_model
from uncertainty.models.baseline import SCHEMA
from uncertainty.models.baseline import build_model_from_config as build_model
from uncertainty.models.bayesian import joint_loss
from uncertainty.paths import ROOT, ensure_writable_destination, fit_path
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import (
    deterministic_fit,
    guard_training,
    load_result,
    restore_training_state,
    resume_path,
    save_result,
    save_training_state,
    state_copy,
)
from uncertainty.training.integrity import (
    check_selected,
    check_signature,
    check_state,
    require_fingerprints,
    state_digest,
)

HISTORY_KEYS = (
    "selection_score",
    "fixation_nll_mean",
    "balanced_stop_nll_mean",
    "stopping_time_nll_mean",
    "continue_nll_mean",
    "terminal_stop_nll_mean",
    "choice_nll_mean",
    "fixation_top1",
    "fixation_top2",
    "continue_top1",
    "terminal_stop_top1",
    "balanced_stop_top1",
    "choice_top1",
    "choice_top2",
)


def train_epoch(model, optimizer, values, train_mean_length: float, training: dict, rng) -> dict:
    model.train()
    order = rng.permutation(len(values.lengths))
    norms = []
    belief_gradients = []
    for start in range(0, len(order), training["batch_size"]):
        index = torch.as_tensor(
            order[start : start + training["batch_size"]], device=values.lengths.device
        )
        batch = values.select(index)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch.value_indices, batch.fixations, batch.lengths)
        loss = joint_loss(model, outputs, batch, train_mean_length)
        loss.backward()
        belief_gradients.append(
            torch.stack(
                (
                    model.belief.q_near.grad,
                    model.belief.a_far.grad,
                    model.belief.log_gamma.grad,
                )
            )
            .detach()
            .abs()
        )
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), training["gradient_clip"], error_if_nonfinite=True
        )
        norms.append(norm.detach())
        optimizer.step()
        model.belief.project_parameters_()
    norms = torch.stack(norms)
    gradients = torch.stack(belief_gradients).mean(0).cpu().tolist()
    return {
        "gradient_norm_mean": float(norms.mean()),
        "gradient_norm_max": float(norms.max()),
        "gradient_clip_fraction": float((norms > training["gradient_clip"]).double().mean()),
        "q_near_gradient_mean": gradients[0],
        "a_far_gradient_mean": gradients[1],
        "log_gamma_gradient_mean": gradients[2],
    }


def observation_parameters(model) -> dict:
    return {
        "q_near": float(model.belief.q_near.detach().cpu()),
        "a_far": float(model.belief.a_far.detach().cpu()),
        "gamma": float(model.belief.gamma.detach().cpu()),
    }


def needs_fit(path: Path, overwrite: bool, smoke: bool) -> bool:
    if overwrite or smoke or not path.exists():
        return True
    record = load_result(path)
    with torch.random.fork_rng(devices=[]):
        model = build_model(record["config"], make_geometry(**record["config"]["task"]))
    check_state(model, record.get("state_dict"), record.get("state_sha256"))
    return False


def summary(result):
    keys = ("dataset", "best_epoch", "epochs", "stop_reason", "fit_seconds")
    return dict(
        {k: result[k] for k in keys},
        seed=result["fit_seed"],
        validation=result["validation"]["selection_score"],
    )


def finalize_result(path, result, model, device):
    """Only an explicit request may evaluate the frozen best state, once."""
    ensure_writable_destination(path)
    if result.get('stop_reason') not in ('max_epochs', 'patience'):
        raise ValueError("Resume the interrupted fit before final evaluation")
    if result.get("evaluation_stage") == "test_finalized":
        if 'test' not in result:
            raise ValueError("Missing finalized metrics")
    else:
        if result.get('evaluation_stage') != 'validation_only' or 'test' in result:
            raise ValueError("Unexpected evaluation stage")
        config = result["config"]
        model.load_state_dict({k: torch.from_numpy(v) for k, v in result["state_dict"].items()})
        held_out = load_dataset(
            result["dataset"], config, split=result["split"], subsets_to_load=("test",)
        )
        result["test"] = evaluate_model(
            model,
            make_tensors(held_out, config, device)["test"],
            held_out["subsets"]["test"],
            held_out["geometry"],
            config["training"]["batch_size"],
        )
        result["evaluation_stage"] = "test_finalized"
        save_result(path, result)
    return dict(
        summary(result),
        **{
            f"test_{key}": result["test"][key]
            for key in (
                "fixation_top1",
                "stop_top1",
                "balanced_stop_top1",
                "terminal_stop_top1",
                "choice_top1",
            )
        },
    )


@deterministic_fit
def fit_dataset(
    dataset: str,
    output_dir: Path,
    seed: int,
    device: str,
    training_override: dict | None = None,
    smoke: bool = False,
    data_config: dict | None = None,
    cpu_threads: int = 1,
    *,
    finalize_test: bool = False,
    resume: bool = False,
    overwrite: bool = False,
) -> dict:
    if (resume and overwrite) or (smoke and (resume or finalize_test)):
        raise ValueError("Incompatible resume, overwrite or smoke options")
    path = fit_path(output_dir, dataset, seed)
    progress_path = path.with_suffix(".progress.joblib")
    state_path = resume_path(path, 'baseline')
    stop_path = path.parent / "STOP"
    if not smoke:
        ensure_writable_destination(path)
    reuse = not resume and not needs_fit(path, overwrite, smoke)
    if not smoke and not reuse:
        guard_training(path, state_path, resume=resume, overwrite=overwrite)
    torch.set_num_threads(cpu_threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    config = default_config()
    config["dataset"] = dataset
    config["seed"] = seed
    if cpu_threads != 1:
        config["training"]["cpu_threads"] = cpu_threads
    if data_config:
        config["data"] = data_config.copy()
    if training_override:
        config["training"].update(training_override)
    existing = load_result(path) if reuse else None
    if reuse and finalize_test:
        # An explicit finalize-only request may omit the original CLI epoch limits.
        for key in ("max_epochs", "patience"):
            if key not in (training_override or {}):
                config["training"][key] = existing["config"]["training"][key]
    if config['training']['max_epochs'] < 1 or config['training']['patience'] < 1:
        raise ValueError('Expected a positive epoch limit and patience')
    if smoke:
        config["training"]["max_epochs"] = 2
        trial_limit = 32
    else:
        trial_limit = None

    prepared = load_dataset(dataset, config, trial_limit, subsets_to_load=("train", "validation"))
    train_mean_length = float(prepared["subsets"]["train"]["trials"].lengths.mean())
    model = build_model(config, prepared["geometry"]).to(device)

    best_score = np.inf
    meaningful_score = np.inf
    meaningful_epoch = 0
    history = []
    started = perf_counter()
    training = config["training"]
    best_epoch = 0
    first, elapsed_before = 1, 0.0
    stop_reason = "max_epochs"
    result = {
        "evaluation_stage": "validation_only",
        "input_sha256": input_hashes({dataset: prepared}),
        "schema_version": SCHEMA,
        "dataset": dataset,
        "model": "linear",
        "fit_seed": seed,
        "config": config,
        "split": prepared["split"],
        "data_path": str(prepared["path"].relative_to(ROOT)),
        "train_mean_length": train_mean_length,
        "history": history,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "device": device,
        "torch_version": str(torch.__version__),
    }

    if reuse:
        require_fingerprints(existing)
        check_signature(
            existing, result, ("schema_version", "dataset", "fit_seed", "split", "input_sha256")
        )
        check_selected(existing, model, baseline=True)
        if existing["stop_reason"] not in ("max_epochs", "patience"):
            raise FileExistsError(f"Interrupted fit at {path}. Use --resume.")
        if finalize_test:
            return finalize_result(path, existing, model, device)
        return summary(existing)

    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    values = make_tensors(prepared, config, device)
    if resume:
        result, meaningful_score, meaningful_epoch = restore_training_state(
            state_path, result, model, optimizer, rng, baseline=True
        )
        history = result["history"]
        first, elapsed_before = result["epochs"] + 1, result["fit_seconds"]
        best_epoch = result["best_epoch"]
        best_score = result["validation"]["selection_score"]
    epoch = first - 1
    if resume and epoch - meaningful_epoch >= training["patience"]:
        stop_reason = "patience"
    end = first if stop_reason == "patience" else training["max_epochs"] + 1
    for epoch in range(first, end):
        row = {
            "epoch": epoch,
            **train_epoch(model, optimizer, values["train"], train_mean_length, training, rng),
        }
        summaries = {
            subset: evaluate_model(
                model, values[subset], part, prepared["geometry"], training["batch_size"]
            )
            for subset, part in prepared["subsets"].items()
            if subset != "test"
        }
        score = summaries["validation"]["selection_score"]
        if not np.isfinite(score):
            raise FloatingPointError(f"Nonfinite validation NLL at epoch {epoch}")
        row.update(observation_parameters(model))
        for subset, metrics in summaries.items():
            for key in HISTORY_KEYS:
                row[f"{subset}_{key}"] = metrics[key]
        history.append(row)

        improved = score < best_score
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = state_copy(model)
            result.update(
                state_dict=best_state,
                state_sha256=state_digest(best_state),
                best_epoch=best_epoch,
                epochs=epoch,
                stop_reason="running",
                train=summaries["train"],
                validation=summaries["validation"],
            )
        threshold = meaningful_score - abs(meaningful_score) * training["relative_improvement"]
        if not np.isfinite(meaningful_score) or score < threshold:
            meaningful_score = score
            meaningful_epoch = epoch
        result.update(
            epochs=epoch,
            stop_reason="running",
            fit_seconds=elapsed_before + perf_counter() - started,
        )
        if not smoke:
            save_training_state(
                state_path, model, optimizer, result, rng, meaningful_score, meaningful_epoch
            )
            if improved:
                save_result(progress_path, result)
        if epoch == 1 or epoch % 25 == 0:
            elapsed = perf_counter() - started
            print(
                f"{dataset} seed={seed} epoch={epoch} best_validation={best_score:.6f} elapsed={elapsed:.1f}s",
                flush=True,
            )
        if epoch - meaningful_epoch >= training["patience"]:
            stop_reason = "patience"
            break
        if not smoke and epoch < training["max_epochs"] and stop_path.exists():
            stop_reason = "requested"
            break

    result.update(
        epochs=epoch,
        stop_reason=stop_reason,
        fit_seconds=elapsed_before + perf_counter() - started,
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    )
    if smoke:
        return summary(result)
    result["fit_result"] = {"objective_value": result["train"]["selection_score"]}
    save_result(path, result)
    progress_path.unlink(missing_ok=True)
    if finalize_test and stop_reason != "requested":
        return finalize_result(path, result, model, device)
    return summary(result)
