#!/usr/bin/env python
"""Fixed small-network experiment: train/validation only, one best checkpoint per seed."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from contextlib import nullcontext
import hashlib
from multiprocessing import get_context
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root), str(root / "src")]

import joblib
import numpy as np
import torch
import yaml
from uncertainty.benchmarks.recurrent import make_network, sequence_loss, validate_batch
from scripts.descriptive.sequence.evaluation import metrics
from scripts.descriptive.sequence.common import NETWORK_KINDS
from scripts.descriptive.sequence.recurrent.data import load_anchor, prepare_subset


def tensors(prepared, device, timed):
    return {
        "inputs": torch.as_tensor(prepared["inputs"] if timed else prepared["inputs"][:, :, :43],
                                  dtype=torch.float64, device=device),
        **{key: torch.as_tensor(prepared[key], dtype=torch.int64, device=device)
           for key in ("targets", "lengths", "choice_targets")},
    }


def evaluate(network, values, prepared, config, train_mean_length):
    network.eval()
    with torch.no_grad():
        outputs = network(values["inputs"], values["lengths"])
        objective = float(sequence_loss(outputs, values["targets"], values["lengths"],
                          values["choice_targets"], train_mean_length,
                          config["choice_lambda"], config["accuracy_lambda"], config["accuracy_tau"]))
        log_eye, log_choice = (torch.log_softmax(x, dim=-1).cpu().numpy() for x in outputs)
    active = np.arange(log_eye.shape[1])[None, :] < prepared["lengths"][:, None]
    losses = -np.take_along_axis(log_eye, np.maximum(prepared["targets"], 0)[:, :, None], axis=2)[:, :, 0]
    losses[~active] = 0.
    run = SimpleNamespace(fixation_probabilities=np.exp(log_eye), fixation_losses=losses,
                          choice_probabilities=np.exp(log_choice), choice_log_probabilities=log_choice,
                          score=SimpleNamespace(exploration_nll=float(losses.sum())))
    result = metrics(run, prepared["data"], prepared["geometry"], prepared["sessions"])
    result["objective_per_training_prediction"] = objective
    return result


def train_epoch(network, optimizer, values, config, train_mean_length, rng):
    network.train()
    order = rng.permutation(len(values["lengths"]))
    for start in range(0, len(order), config["batch_size"]):
        index = torch.as_tensor(order[start:start + config["batch_size"]], device=values["inputs"].device)
        batch = {key: value[index] for key, value in values.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = sequence_loss(network(batch["inputs"], batch["lengths"]), batch["targets"],
                             batch["lengths"], batch["choice_targets"], train_mean_length,
                             config["choice_lambda"], config["accuracy_lambda"], config["accuracy_tau"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), config["gradient_clip"])
        optimizer.step()


def fit_one(task):
    cache_path, configuration, kind, seed, device, output, smoke = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cache = joblib.load(cache_path)
    if "snapshot_sha256" not in cache:
        anchor_path = root / configuration["anchor"]
        anchor = load_anchor({"config": configuration, "anchor_sha256": cache["anchor_sha256"],
                              "split": cache["split"]}, anchor_path)
        cache.update(snapshot_sha256=hashlib.sha256(anchor_path.read_bytes()).hexdigest(),
                     snapshot_source=anchor["source"])
    config = deepcopy(configuration)
    if smoke:
        config["max_epochs"] = 2
    train, validation = cache["train"], cache["validation"]
    values = tensors(train, device, kind.endswith("-time"))
    val_values = tensors(validation, device, kind.endswith("-time"))
    for batch in (values, val_values):
        validate_batch(batch["inputs"], batch["lengths"], batch["targets"], batch["choice_targets"])
    mean_length = float(train["lengths"].mean())
    network = make_network(NETWORK_KINDS[kind], values["inputs"].shape[2],
                           config["hidden_size"]).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=config["learning_rate"])
    history = []
    best_score = meaningful_score = np.inf
    stale = 0
    start = perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        train_epoch(network, optimizer, values, config, mean_length, rng)
        train_metrics = evaluate(network, values, train, config, mean_length)
        val_metrics = evaluate(network, val_values, validation, config, mean_length)
        score = val_metrics["selection_score"]
        if not np.isfinite(score):
            raise ValueError(f"Non-finite validation score: {kind}, seed {seed}, epoch {epoch}")
        history.append({"epoch": epoch, **{f"{subset}_{key}": result[key]
                       for subset, result in (("train", train_metrics), ("validation", val_metrics))
                       for key in ("selection_score", "objective_per_training_prediction", "eye_nll_mean",
                                   "choice_nll_mean", "eye_top1", "eye_top2", "choice_top1", "choice_top2")}})
        # Checkpoint every real improvement; the patience threshold only controls stopping.
        if score < best_score:
            best_score = score
            checkpoint = {key: value.detach().cpu().numpy().copy() for key, value in network.state_dict().items()}
            best_epoch, best_train, best_validation = epoch, train_metrics, val_metrics
        if not np.isfinite(meaningful_score) or score < meaningful_score - abs(meaningful_score) * config["relative_improvement"]:
            meaningful_score, stale = score, 0
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    gamma_constant = config["gamma_lambda"] * cache["gamma"]
    objective = (best_train["objective_per_training_prediction"] + gamma_constant) * train["lengths"].sum()
    payload = {
        "schema_version": "sequence-recurrent-v1", "dataset": cache["split"]["dataset"],
        "model": kind, "fit_seed": seed, "config": configuration, "split": cache["split"],
        "anchor_sha256": cache["anchor_sha256"], "feature_schema": cache["feature_schema"],
        "snapshot_sha256": cache["snapshot_sha256"], "snapshot_source": cache["snapshot_source"],
        "input_size": values["inputs"].shape[2],
        "train": best_train, "validation": best_validation, "history": history,
        "state_dict": checkpoint, "best_epoch": best_epoch, "epochs": epoch,
        "stop_reason": "patience" if stale >= config["patience"] else "max_epochs",
        "parameter_count": sum(p.numel() for p in network.parameters()),
        "fit_result": {"objective_value": float(objective)}, "gamma_constant": gamma_constant,
        "fit_seconds": perf_counter() - start, "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "device": device, "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
    }
    if not smoke:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp")
        try:
            joblib.dump(payload, temporary, compress=3)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return {key: payload[key] for key in ("model", "fit_seed", "epochs", "best_epoch", "stop_reason",
                                          "fit_seconds", "peak_rss_gib", "gpu_peak_gib")} | {"validation": best_score}


def prepare_cache(config, output):
    anchor_path = root / config["anchor"]
    anchor = load_anchor(snapshot_path=anchor_path)
    snapshot_hash = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
    anchor_hash = anchor["source"]["sha256"]
    duration = config.get("duration")
    provenance = {"snapshot_sha256": snapshot_hash, "snapshot_source": deepcopy(anchor["source"])}
    feature_schema = "causal-mean-entropy-previous-node-completed-time-v1"
    if output.exists():
        old = joblib.load(output)
        if (old["anchor_sha256"] != anchor_hash or old["duration"] != duration
                or old.get("feature_schema") != feature_schema or old["split"] != anchor["split"]
                or old.get("snapshot_sha256", snapshot_hash) != snapshot_hash):
            raise ValueError("Feature cache provenance mismatch")
        # Historical caches are reusable without modifying their serialized bytes.
        old.update(provenance)
        return old
    cache = {subset: prepare_subset(anchor, subset, duration) for subset in ("train", "validation")}
    cache.update(anchor_sha256=anchor_hash, duration=duration, split=anchor["split"],
                 gamma=anchor["params"]["gamma"], feature_schema=feature_schema, **provenance)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        joblib.dump(cache, temporary, compress=0)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "scripts/descriptive/sequence/configs/recurrent.yaml")
    parser.add_argument("--output-dir", type=Path, help="Result root; required with --flat-output")
    parser.add_argument("--flat-output", action="store_true",
                        help="Single model: save data/<dataset> directly under output root; temporary feature cache")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-workers", type=int, default=50)
    parser.add_argument("--count", type=int, help="Prefix of configured seeds")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Three full TRAIN epochs per model, no fit results")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    models = config["models"]
    if not models or len(set(models)) != len(models) or set(models) - NETWORK_KINDS.keys():
        parser.error(f"models must be unique names from {tuple(NETWORK_KINDS)}")
    if "gru16-time" in models and config.get("duration") is None:
        parser.error("gru16-time requires duration configuration")
    if args.flat_output and (len(models) != 1 or args.output_dir is None):
        parser.error("--flat-output requires one model and an explicit --output-dir")
    if args.output_dir is None:
        args.output_dir = root / "exploration/categorical_sequence/04_recurrent"
    count = config["count"] if args.count is None else args.count
    if not 1 <= count <= config["count"] or args.max_workers < 1:
        parser.error("Invalid count or worker limit")
    with (TemporaryDirectory(prefix="sequence-features-") if args.flat_output
          else nullcontext(args.output_dir / "cache")) as cache_dir:
        return run_fits(args, config, count, Path(cache_dir) / "train_validation.joblib", parser)


def run_fits(args, config, count, cache_path, parser):
    """Use one shared feature cache for all seeds; no test inputs are prepared."""
    cache = prepare_cache(config, cache_path)
    if args.benchmark:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for kind in config["models"]:
            torch.manual_seed(config["seed"])
            values = tensors(cache["train"], args.device, kind.endswith("-time"))
            net = make_network(NETWORK_KINDS[kind], values["inputs"].shape[2], config["hidden_size"]).to(args.device)
            optimizer = torch.optim.Adam(net.parameters(), lr=config["learning_rate"])
            durations = []
            for repeat in range(3):
                start = perf_counter()
                train_epoch(net, optimizer, values, config, cache["train"]["lengths"].mean(), np.random.default_rng(1234 + repeat))
                evaluate(net, values, cache["train"], config, cache["train"]["lengths"].mean())
                evaluate(net, tensors(cache["validation"], args.device, kind.endswith("-time")), cache["validation"], config,
                         cache["train"]["lengths"].mean())
                durations.append(perf_counter() - start)
            print({"model": kind, "device": args.device, "epoch_seconds": durations,
                   "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}, flush=True)
        return 0
    tasks = []
    for index in range(1 if args.smoke_test else count):
        for kind in config["models"]:
            seed = config["seed"] + index
            model_dir = args.output_dir if args.flat_output else args.output_dir / kind
            output = model_dir / "data" / cache["split"]["dataset"] / f"{cache['split']['dataset']}_seed-{seed}.joblib"
            if output.exists() and not args.smoke_test:
                old = joblib.load(output)
                load_anchor(old, root / config["anchor"])
                old_config = {key: value for key, value in old["config"].items() if key != "anchor"}
                current_config = {key: value for key, value in config.items() if key != "anchor"}
                if (old_config != current_config or old["fit_seed"] != seed or old["model"] != kind
                        or old["anchor_sha256"] != cache["anchor_sha256"] or old["split"] != cache["split"]
                        or old["feature_schema"] != cache["feature_schema"]):
                    raise ValueError(f"Resume mismatch: {output}")
                continue
            tasks.append((cache_path, config, kind, seed, args.device, output, args.smoke_test))
    workers = min(args.max_workers, len(tasks))
    if args.device == "cuda" and workers > 4:
        parser.error("At most four workers on the single GPU")
    print(f"pending={len(tasks)} workers={workers} device={args.device}; test not loaded", flush=True)
    if args.dry_run or not tasks:
        return 0
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) / 2**20
    if 1.25 * 1.5 * workers + 20 >= available:
        raise RuntimeError(f"Memory gate failed: workers={workers}, available={available:.2f} GiB")
    start = perf_counter()
    if workers == 1:
        for task in tasks:
            print(fit_one(task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(fit_one, task) for task in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                print(f"[{done}/{len(tasks)}] {future.result()}", flush=True)
    print(f"wall_seconds={perf_counter()-start:.3f}; test not evaluated", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
