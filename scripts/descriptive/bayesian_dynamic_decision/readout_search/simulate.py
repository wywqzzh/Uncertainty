#!/usr/bin/env python
"""Simulate frozen readout finalists and compare fixation-count distributions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision import load_fitted_model
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, save_result
from scripts.descriptive.bayesian_dynamic_decision.simulate import legal_trials, simulate_frame
from scripts.descriptive.bayesian_dynamic_decision.readout_search.catalog import (
    DATASET, OUTPUT_DIR, result_path,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _counts(frame, support):
    return np.bincount(frame.fixation_seq.map(len).to_numpy(dtype=int), minlength=support)


def count_metrics(counts, real_probability, max_fixations):
    """Population moments and PMF distance, including any real tail above the cap."""
    probability = counts / counts.sum()
    values = np.arange(len(counts))
    mean = float(values @ probability)
    return {
        "mean": mean,
        "std": float(np.sqrt(((values - mean) ** 2) @ probability)),
        "tail_ge_10": float(probability[10:].sum()),
        "cap_reached_rate": float(probability[max_fixations:].sum()),
        "tvd": float(.5 * np.abs(probability - real_probability).sum()),
    }


def simulate_one(job):
    """Save every generated trial with the existing simulator's dataframe schema."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root, output, pair = Path(job["result_dir"]), Path(job["output_dir"]), tuple(job["pair"])
    fit_path = result_path(root, pair, job["fit_seed"], job["dataset"])
    data_path = DATASET_PATHS[job["dataset"]]
    destination = (output / "simulations" / "_".join(pair) / f"fit-seed-{job['fit_seed']}"
                   / f"repeat-{job['repeat']:03d}")
    simulated_path = destination / "data" / job["dataset"] / f"{job['dataset']}.joblib"
    metadata_path = destination / "fixation_count_pmf.json"
    simulation_seed = job["seed"] + 100000 * job["repeat"]
    request = {
        "dataset": job["dataset"], "pair": list(pair), "fit_seed": job["fit_seed"],
        "repeat": job["repeat"], "simulation_seed": simulation_seed,
        "policy": "stochastic", "max_fixations": job["max_fixations"],
        "trial_limit": job["trial_limit"], "source_fit": str(fit_path.resolve()),
        "source_fit_sha256": hashlib.sha256(fit_path.read_bytes()).hexdigest(),
        "source_data_sha256": job["source_data_sha256"],
    }
    if metadata_path.exists() and simulated_path.exists() and not job["overwrite"]:
        previous = json.loads(metadata_path.read_text())
        if previous["request"] != request:
            raise ValueError(f"Simulation settings differ from {metadata_path}; choose another output or --overwrite.")
        return {**previous, "status": "skipped"}

    started = perf_counter()
    frame = legal_trials(joblib.load(data_path))
    if job["trial_limit"] is not None:
        frame = frame.iloc[:job["trial_limit"]].copy()
    if not len(frame):
        raise ValueError("No legal trials to simulate.")
    model, geometry, result = load_fitted_model(fit_path, device="cpu")
    if result.get("dataset", job["dataset"]) != job["dataset"]:
        raise ValueError(f"Dataset differs from {fit_path}.")
    simulated = simulate_frame(frame, model, geometry, max_fixations=job["max_fixations"],
                               policy="stochastic", seed=simulation_seed)
    support = max(job["max_fixations"], int(frame.fixation_seq.map(len).max())) + 1
    real_counts = _counts(frame, support)
    simulated_counts = _counts(simulated, support)
    real_probability = real_counts / len(frame)
    probability = simulated_counts / len(simulated)
    save_result(simulated_path, simulated)
    pd.DataFrame({
        "fixation_count": np.arange(support), "count": simulated_counts, "probability": probability,
        "real_count": real_counts, "real_probability": real_probability,
    }).to_csv(destination / "fixation_count_pmf.csv", index=False)
    summary = {
        "candidate": "_".join(pair), "fit_seed": job["fit_seed"], "repeat": job["repeat"],
        "simulation_seed": simulation_seed, "trials": len(simulated),
        **count_metrics(simulated_counts, real_probability, job["max_fixations"]),
        "seconds": perf_counter() - started, "data_path": str(simulated_path),
    }
    artifact = {
        "request": request, "summary": summary,
        "counts": simulated_counts.tolist(), "probability": probability.tolist(),
        "real_counts": real_counts.tolist(), "real_probability": real_probability.tolist(),
        "cap_note": "cap reached means fixation_count >= max_fixations; the dataframe does not retain stop_reason.",
        "std_ddof": 0,
    }
    _write_json(metadata_path, artifact)
    return {**artifact, "status": "saved"}


def summarize(artifacts, output, max_fixations):
    """Report pooled PMFs and show variation across fit seeds and simulation repeats."""
    artifacts.sort(key=lambda item: (item["summary"]["candidate"], item["summary"]["fit_seed"], item["summary"]["repeat"]))
    simulation_root = output / "simulations"
    real_counts = np.asarray(artifacts[0]["real_counts"])
    real_probability = real_counts / real_counts.sum()
    support = np.arange(len(real_counts))
    real = count_metrics(real_counts, real_probability, max_fixations)
    real["fraction_ge_cap"] = real.pop("cap_reached_rate")
    real.update(trials=int(real_counts.sum()), std_ddof=0)
    pd.DataFrame([item["summary"] for item in artifacts]).to_csv(simulation_root / "fixation_count_runs.csv", index=False)
    candidates = sorted({item["summary"]["candidate"] for item in artifacts})
    figure, axes = plt.subplots(1, len(candidates), figsize=(5.2 * len(candidates), 4.3), squeeze=False,
                                sharex=True, sharey=True)
    summary_rows, pmf_rows, details = [], [], {}
    for index, candidate in enumerate(candidates):
        group = [item for item in artifacts if item["summary"]["candidate"] == candidate]
        if any(item["real_counts"] != real_counts.tolist() for item in group):
            raise ValueError("Simulations did not use identical real trials.")
        counts = np.asarray([item["counts"] for item in group], dtype=float)
        probabilities = counts / counts.sum(axis=1, keepdims=True)
        pooled = counts.sum(axis=0)
        mean_pmf = probabilities.mean(axis=0)
        row = {
            "candidate": candidate, "runs": len(group), "trials_per_run": int(real_counts.sum()),
            "total_simulated_trials": int(pooled.sum()), **count_metrics(pooled, real_probability, max_fixations),
            "between_run_mean_std": float(np.std([item["summary"]["mean"] for item in group])),
            "between_run_tvd_std": float(np.std([item["summary"]["tvd"] for item in group])),
        }
        summary_rows.append(row)
        details[candidate] = row
        low, high = probabilities.min(axis=0), probabilities.max(axis=0)
        for count in support:
            pmf_rows.append({"candidate": candidate, "fixation_count": int(count),
                             "mean_probability": float(mean_pmf[count]),
                             "min_probability": float(low[count]), "max_probability": float(high[count]),
                             "real_probability": float(real_probability[count])})
        ax = axes[0, index]
        color = plt.get_cmap("tab10")(index)
        ax.fill_between(support, low, high, color=color, alpha=.18, label="Fit seed × repeat range")
        ax.plot(support, mean_pmf, color=color, marker="o", markersize=3, linewidth=1.7, label="Simulation mean PMF")
        ax.plot(support, real_probability, color="black", marker="o", markersize=3, linewidth=1.6, label="Real legal trials")
        ax.set_title(f"{candidate}  |  TVD={row['tvd']:.3f}")
        ax.set_xlabel("Fixation count")
        ax.grid(alpha=.18)
        if index == 0:
            ax.set_ylabel("Probability")
            ax.legend(fontsize=8, frameon=False)
    figure.suptitle("Closed-loop fixation-count distributions", fontsize=13)
    figure.text(.5, .01, "Envelope: min–max across fitted seeds and simulation repeats; not a confidence interval for real trials.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .045, 1, .95))
    figure_path = output / "figs" / "fixation_count_distribution.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)
    pd.DataFrame(summary_rows).to_csv(simulation_root / "fixation_count_summary.csv", index=False)
    pd.DataFrame(pmf_rows).to_csv(simulation_root / "fixation_count_pmf.csv", index=False)
    report = {
        "real": real, "candidates": details, "figure": str(figure_path),
        "cap_note": "cap_reached_rate counts simulations reaching the imposed cap; stop_reason is not retained.",
        "envelope_note": "Min–max over fit seed × repeat PMFs; not real-sample confidence intervals.",
        "selection_note": "Frozen validation-selected architectures only; simulation and historically inspected test do not select models.",
    }
    _write_json(simulation_root / "fixation_count_summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, help="Default: result-dir. Smoke tests require a separate directory.")
    parser.add_argument("--fit-seeds", type=int, nargs="+", help="Default: protocol replicate_seeds, otherwise 2345 3456 4567.")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-fixations", type=int, default=30)
    parser.add_argument("--trial-limit", type=int, help="Smoke tests only; requires a separate --output-dir.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.result_dir = args.result_dir.resolve()
    output = args.output_dir.resolve() if args.output_dir is not None else args.result_dir
    if args.repeats < 1 or args.workers < 1 or args.max_fixations < 1 or (args.trial_limit is not None and args.trial_limit < 1):
        parser.error("repeats, workers, max-fixations and any trial-limit must be positive.")
    if args.trial_limit is not None and output == args.result_dir:
        parser.error("--trial-limit requires an independent --output-dir.")
    selection = json.loads((args.result_dir / "selection.json").read_text())
    finalists = [tuple(pair) for pair in selection["finalists"]]
    if len(finalists) != 2 or len(set(finalists)) != 2 or ("E0", "C0") in finalists:
        raise ValueError("selection.json must freeze two distinct non-baseline finalists.")
    protocol_path = args.result_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    dataset = protocol.get("dataset", DATASET)
    seeds = args.fit_seeds if args.fit_seeds is not None else protocol.get("replicate_seeds", [2345, 3456, 4567])
    seeds = list(dict.fromkeys(seeds))
    if not seeds:
        raise ValueError("At least one fit seed is required.")
    source_data_sha256 = hashlib.sha256(DATASET_PATHS[dataset].read_bytes()).hexdigest()
    if protocol.get("dataset_sha256", source_data_sha256) != source_data_sha256:
        raise ValueError("The simulation dataset differs from the frozen search protocol.")
    jobs = [{"result_dir": str(args.result_dir), "output_dir": str(output), "pair": pair,
             "dataset": dataset, "fit_seed": seed, "repeat": repeat, "seed": args.seed,
             "max_fixations": args.max_fixations, "trial_limit": args.trial_limit,
             "overwrite": args.overwrite, "source_data_sha256": source_data_sha256}
            for pair in [("E0", "C0")] + finalists for seed in seeds for repeat in range(args.repeats)]
    # Validate all source models before committing to a potentially long simulation.
    for job in jobs:
        path = result_path(args.result_dir, job["pair"], job["fit_seed"], dataset)
        if not path.exists():
            raise FileNotFoundError(path)
    artifacts = []
    started = perf_counter()
    if args.workers == 1:
        for job in jobs:
            artifact = simulate_one(job)
            artifacts.append(artifact)
            print(json.dumps({"completed": len(artifacts), "total": len(jobs), "status": artifact["status"],
                              **artifact["summary"]}), flush=True)
    else:
        with ProcessPoolExecutor(min(args.workers, len(jobs)), mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(simulate_one, job) for job in jobs]
            for future in as_completed(futures):
                artifact = future.result()
                artifacts.append(artifact)
                print(json.dumps({"completed": len(artifacts), "total": len(jobs), "status": artifact["status"],
                                  **artifact["summary"]}), flush=True)
    report = summarize(artifacts, output, args.max_fixations)
    print(json.dumps({"runs": len(artifacts), "wall_seconds": perf_counter() - started,
                      "figure": report["figure"], "summary": str(output / "simulations" / "fixation_count_summary.json")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
