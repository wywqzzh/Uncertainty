#!/usr/bin/env python
"""Jointly fit Bayesian dynamic decision fixation, stopping and choice parameters."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    build_model,
    default_config,
    DATA_DIR,
    DATASETS,
    fit_path,
    evaluate_model,
    load_dataset,
    load_result,
    make_tensors,
    save_result,
    SCHEMA,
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
        index = torch.as_tensor(order[start:start + training["batch_size"]], device=values.lengths.device)
        batch = values.select(index)
        optimizer.zero_grad(set_to_none=True)
        fixations, stops, choices, _ = model(batch.value_indices, batch.fixations, batch.lengths)
        loss = model.loss(fixations, stops, choices, batch.fixations, batch.lengths, batch.choices, train_mean_length)
        loss.backward()
        q_near_gradient = (model.belief.q_near.grad if model.belief.q_near.requires_grad
                           else torch.zeros_like(model.belief.q_near))
        belief_gradients.append(torch.stack((
            q_near_gradient,
            model.belief.a_far.grad,
            model.belief.log_gamma.grad,
        )).detach().abs())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"], error_if_nonfinite=True)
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
    load_result(path)
    return False


def fit_dataset(dataset: str, output_dir: Path, seed: int, device: str,
                training_override: dict | None = None, smoke: bool = False,
                data_config: dict | None = None, cpu_threads: int = 1,
                fixed_q_near: float | None = None) -> dict:
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    config = default_config()
    config["dataset"] = dataset
    config["seed"] = seed
    if fixed_q_near is not None:
        config["model"]["belief"]["fixed_q_near"] = fixed_q_near
    if cpu_threads != 1:
        config["training"]["cpu_threads"] = cpu_threads
    if data_config:
        config["data"] = data_config.copy()
    if training_override:
        config["training"].update(training_override)
    if smoke:
        config["training"]["max_epochs"] = 2
        trial_limit = 32
    else:
        trial_limit = None

    prepared = load_dataset(dataset, config, trial_limit)
    values = make_tensors(prepared, config, device)
    train_mean_length = float(prepared["subsets"]["train"]["trials"].lengths.mean())
    model = build_model(config, prepared["geometry"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    best_score = np.inf
    meaningful_score = np.inf
    stale = 0
    history = []
    started = perf_counter()
    training = config["training"]
    best_epoch = 0
    best_state = None
    path = fit_path(output_dir, dataset, seed)
    progress_path = path.with_suffix(".progress.joblib")
    stop_path = path.parent / "STOP"
    stop_reason = "max_epochs"
    result = {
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

    for epoch in range(1, training["max_epochs"] + 1):
        row = {"epoch": epoch, **train_epoch(model, optimizer, values["train"], train_mean_length, training, rng)}
        summaries = {
            subset: evaluate_model(model, values[subset], part, prepared["geometry"], training["batch_size"])
            for subset, part in prepared["subsets"].items()
            if subset != "test"
        }
        score = summaries["validation"]["selection_score"]
        row.update(observation_parameters(model))
        for subset, metrics in summaries.items():
            for key in HISTORY_KEYS:
                row[f"{subset}_{key}"] = metrics[key]
        history.append(row)

        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}
            result.update(state_dict=best_state, best_epoch=best_epoch, epochs=epoch,
                          stop_reason="running", train=summaries["train"], validation=summaries["validation"])
            if not smoke:
                save_result(progress_path, result)
        threshold = meaningful_score - abs(meaningful_score) * training["relative_improvement"]
        if not np.isfinite(meaningful_score) or score < threshold:
            meaningful_score = score
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0:
            elapsed = perf_counter() - started
            print(f"{dataset} seed={seed} epoch={epoch} best_validation={best_score:.6f} elapsed={elapsed:.1f}s", flush=True)
        if stale >= training["patience"]:
            stop_reason = "patience"
            break
        if stop_path.exists():
            stop_reason = "requested"
            break

    result.update(epochs=epoch, stop_reason=stop_reason, fit_seconds=perf_counter() - started,
                  peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    model.load_state_dict({key: torch.from_numpy(value).to(device) for key, value in best_state.items()})
    result["test"] = evaluate_model(model, values["test"], prepared["subsets"]["test"], prepared["geometry"], training["batch_size"])
    result["fit_result"] = {"objective_value": result["train"]["selection_score"]}

    if not smoke:
        save_result(path, result)
        progress_path.unlink(missing_ok=True)
    return {
        "dataset": dataset,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs": epoch,
        "stop_reason": result["stop_reason"],
        "fit_seconds": result["fit_seconds"],
        "validation": result["validation"]["selection_score"],
        "test_fixation_top1": result["test"]["fixation_top1"],
        "test_stop_top1": result["test"]["stop_top1"],
        "test_balanced_stop_top1": result["test"]["balanced_stop_top1"],
        "test_terminal_stop_top1": result["test"]["terminal_stop_top1"],
        "test_choice_top1": result["test"]["choice_top1"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=1, help="PyTorch CPU threads per fit process.")
    parser.add_argument("--split-method", choices=("session", "trial"), default="trial",
                        help="Split by sorted sessions or randomly assign whole trials (70/15/15).")
    parser.add_argument("--yaya-reveal-radius", type=float, default=2.4,
                        help="Keep this reveal radius in Yaya mask datasets; Yaya20 has no radius field.")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--fixed-q-near", type=float, help="Fix q_near instead of learning it.")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    data_config = {"split_method": args.split_method, "yaya_reveal_radius": args.yaya_reveal_radius}
    overrides = {}
    if args.max_epochs is not None:
        overrides["max_epochs"] = args.max_epochs
    if args.patience is not None:
        overrides["patience"] = args.patience
    pending = []
    for dataset in dict.fromkeys(args.datasets):
        path = fit_path(args.output_dir, dataset, args.seed)
        if needs_fit(path, args.overwrite, args.smoke_test):
            pending.append(dataset)
    print(f"pending={len(pending)} device={args.device} workers={min(args.max_workers, len(pending) or 1)}", flush=True)
    if not pending:
        return 0
    if args.max_workers == 1:
        for dataset in pending:
            print(fit_dataset(dataset, args.output_dir, args.seed, args.device,
                              overrides, args.smoke_test, data_config, args.cpu_threads, args.fixed_q_near), flush=True)
        return 0
    with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context("spawn")) as pool:
        futures = [
            pool.submit(fit_dataset, dataset, args.output_dir, args.seed, args.device,
                        overrides, args.smoke_test, data_config, args.cpu_threads, args.fixed_q_near)
            for dataset in pending
        ]
        for done, future in enumerate(as_completed(futures), 1):
            print(f"[{done}/{len(futures)}] {future.result()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
