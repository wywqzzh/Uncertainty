#!/usr/bin/env python
"""Measure exact features and short joint training; print results, save nothing."""

import argparse
from copy import deepcopy
import gc
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch
import yaml

from uncertainty.differentiable import TrialTensors
from uncertainty.differentiable.path_information import PathInformation
from scripts.descriptive.differentiable.common import build_model, evaluate, load_subset, observation_parameters
from scripts.descriptive.differentiable.fit import train_epoch
from scripts.descriptive.path_information.fit import CONFIGS, MODES


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def memory(device):
    return torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.


def time_features(module, beliefs, kernel, repeats, device):
    for _ in range(2):
        x = beliefs.detach().requires_grad_()
        torch.autograd.grad(module(x, kernel).sum(), x)
    synchronize(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    forward, backward = [], []
    for _ in range(repeats):
        x = beliefs.detach().requires_grad_()
        start = perf_counter()
        output = module(x, kernel)
        synchronize(device)
        middle = perf_counter()
        torch.autograd.grad(output.sum(), x)
        synchronize(device)
        stop = perf_counter()
        forward.append(middle - start)
        backward.append(stop - middle)
    return dict(forward_ms=1000*np.median(forward), backward_ms=1000*np.median(backward),
                peak_gib=memory(device))


def training_benchmark(config, prepared, values, device, epochs):
    torch.manual_seed(config["seed"])
    model = build_model(config, prepared["train"]["geometry"]).to(device)
    settings = config["training"]
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    rng = np.random.default_rng(config["seed"])
    mean_length = float(values["train"].lengths.double().mean())
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for epoch in range(1, epochs + 1):
        synchronize(device)
        start = perf_counter()
        gradients = train_epoch(model, optimizer, values["train"], mean_length, settings, rng)
        summaries = {}
        for name in ("train", "validation"):
            summaries[name] = evaluate(model, values[name], prepared[name], mean_length, settings["batch_size"])
        synchronize(device)
        seconds = perf_counter() - start
        times.append(seconds)
        print(dict(epoch=epoch, seconds=round(seconds, 4),
                   validation_score=summaries["validation"]["selection_score"],
                   **gradients, **observation_parameters(model)), flush=True)
    # First epoch includes remaining initialization overhead.
    steady = float(np.median(times[1:] or times))
    return dict(seconds_per_epoch=steady, hours_at_1500_epochs=steady*1500/3600,
                peak_gib=memory(device), parameters=sum(p.numel() for p in model.parameters()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--sizes", nargs="+", type=int, default=[32, 128, 512])
    parser.add_argument("--chunks", nargs="+", type=int, default=[32, 128, 512])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--micro-only", action="store_true")
    args = parser.parse_args(argv)
    if min(*args.sizes, *args.chunks, args.repeats, args.epochs) < 1:
        parser.error("Sizes, chunks, repeats and epochs must be positive.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = yaml.safe_load((CONFIGS / "baseline.yaml").read_text())
    prepared, values = {}, {}
    for name in ("train", "validation"):
        prepared[name] = load_subset(config, name)
        part = prepared[name]
        values[name] = TrialTensors.from_trials(part["trials"], part["geometry"], range(1, 7)).to(args.device)
    model = build_model(config, prepared["train"]["geometry"]).to(args.device)
    sample = values["train"].select(slice(0, 256))
    with torch.no_grad():
        beliefs = model.belief(sample.value_indices, sample.fixations, sample.lengths)
        active = torch.arange(beliefs.shape[1], device=args.device)[None] <= sample.lengths[:, None]
        beliefs = beliefs[active]
        kernel = model.belief.foveal_kernel()
    print(f"device={args.device}; states={len(beliefs)}; test not loaded", flush=True)
    selected = {}
    for mode in args.modes:
        if mode == "baseline":
            continue
        candidates = []
        for chunk in args.chunks:
            module = PathInformation(prepared["train"]["geometry"].paths, range(1, 7), mode, chunk).to(args.device)
            for size in args.sizes:
                timing = time_features(module, beliefs[:size], kernel, args.repeats, args.device)
                print(dict(mode=mode, states=min(size, len(beliefs)), chunk=chunk, **timing), flush=True)
                if size == max(args.sizes) and timing["peak_gib"] <= 12:
                    candidates.append((timing["forward_ms"] + timing["backward_ms"], chunk))
            del module
        if not candidates:
            raise RuntimeError("No chunk met the 12 GiB feature benchmark limit; rerun with smaller chunks.")
        selected[mode] = min(candidates)[1]
    print(f"Feature benchmark candidate chunks: {selected}", flush=True)
    del model, beliefs, kernel
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
    if not args.micro_only:
        for mode in args.modes:
            current = deepcopy(config)
            if mode != "baseline":
                current["model"]["path_information"] = dict(mode=mode, chunk_size=selected[mode])
            print(f"TRAINING BENCHMARK {mode}", flush=True)
            result = training_benchmark(current, prepared, values, args.device, args.epochs)
            print(dict(mode=mode, **result), flush=True)
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
