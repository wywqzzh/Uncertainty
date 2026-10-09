#!/usr/bin/env python
"""After validation selection, simulate all legal tasks using the selected model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision import load_fitted_model, simulate_batch
from scripts.descriptive.bayesian_dynamic_decision.common import load_dataset, make_tensors
from scripts.descriptive.bayesian_dynamic_decision.optimization.fit import DATASET, OUTPUT, CANDIDATES, result_path
from scripts.descriptive.bayesian_dynamic_decision.optimization.analyze import (
    COLORS, distribution_metrics, histogram, save_simulated_frame,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--variant", choices=CANDIDATES, help="Simulate a named frozen comparison model; default is the validation selection.")
    parser.add_argument("--per-seed-dir", action="store_true", help="Keep simulations from different fitted seeds in separate subdirectories.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    selection = json.loads((args.output_dir / f"selection_{args.dataset}_seed-{args.seed}.json").read_text())
    variant = args.variant or selection["selected"]
    path = result_path(args.output_dir, variant, args.dataset, args.seed)
    if hashlib.sha256(path.read_bytes()).hexdigest() != selection["checkpoint_hashes"][variant]:
        raise ValueError("The selected checkpoint changed after validation selection.")
    model, geometry, result = load_fitted_model(path, args.device)
    prepared = load_dataset(args.dataset, result["config"])
    subsets = make_tensors(prepared, result["config"], args.device)
    values = torch.cat([part.value_indices for part in subsets.values()])
    real = np.concatenate([part.lengths.cpu().numpy() for part in subsets.values()])
    target = args.output_dir / variant / "simulations" / args.dataset
    if args.per_seed_dir:
        target = target / f"seed-{args.seed}"
    target.mkdir(parents=True, exist_ok=True)
    counts, metrics = [], []
    for repetition in range(args.repeats):
        generated = simulate_batch(model, values, max_fixations=30, seed=20260930+repetition)
        counts.append(generated["lengths"])
        metrics.append(distribution_metrics(real, generated["lengths"], generated["truncated"]))
        if repetition == 0:
            save_simulated_frame(prepared, generated, target / f"{args.dataset}.joblib")
    np.savez_compressed(target / "counts.npz", real=real, simulated=np.stack(counts))
    pd.DataFrame(metrics).to_csv(target / "simulation_repeats.csv", index=False)
    distributions = np.stack([histogram(c) for c in counts])
    lower, upper = np.quantile(distributions, [.1, .9], axis=0)
    observed = histogram(real)
    x = np.arange(32)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.bar(x, observed, color="black", alpha=.18, label="Observed")
    ax.plot(x, distributions.mean(0), color=COLORS[variant], label="Simulated")
    ax.fill_between(x, lower, upper, color=COLORS[variant], alpha=.15)
    support = np.flatnonzero(distributions.sum(0)+observed)[-1]
    ax.set(title="Fixation count", xlabel="Fixation count (31 = overflow)", ylabel="Probability", xlim=(-.5, support+.5))
    ax.legend()
    fig.savefig(target / "fixation_count.png", dpi=180)
    plt.close(fig)
    print(json.dumps(dict(variant=variant, fit_seed=args.seed, trials=len(real),
                          real_mean=float(real.mean()), simulated_mean=float(np.mean(counts)),
                          tv=float(abs(distributions.mean(0)-observed).sum()/2))), flush=True)


if __name__ == "__main__":
    main()
