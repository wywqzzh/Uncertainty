"""Run independent GRU seeds; freeze validation selection before optional TEST."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import pandas as pd

from scripts.descriptive.gru_decision.common import (
    GROUPS, METRICS, OUTPUT, file_hash, load_checkpoint, save_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="xixi_bhv")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1234, 1235, 1236])
    parser.add_argument("--devices", nargs="+", default=["cuda"])
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test", action="store_true", help="Evaluate TEST only after all seeds finish.")
    parser.add_argument("--no-simulate", action="store_true")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent

    def fit_seed(item):
        index, seed = item
        folder = args.output / args.group / f"seed-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        checkpoint = folder / "checkpoint.pt"
        if checkpoint.exists():
            _, record = load_checkpoint(checkpoint)
            if record["training_complete"] and (not args.resume or record["last_epoch"] >= args.max_epochs):
                return checkpoint
        command = [sys.executable, str(directory / "fit.py"), "--group", args.group,
                   "--output", str(args.output), "--seed", str(seed),
                   "--device", args.devices[index % len(args.devices)],
                   "--max-epochs", str(args.max_epochs)]
        if args.resume and (folder / "training_state.pt").exists():
            command.append("--resume")
        with (folder / "fit.log").open("a") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        return checkpoint

    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        checkpoints = list(pool.map(fit_seed, enumerate(args.seeds)))
    selected = []
    for path in checkpoints:
        _, record = load_checkpoint(path)
        if not record["training_complete"]:
            raise RuntimeError(f"Incomplete training: {path}")
        selected.append(dict(seed=record["fit_seed"], checkpoint=str(path), sha256=file_hash(path),
                             best_epoch=record["best_epoch"],
                             validation_score=record["validation"]["mean"]["selection_score"]))
    best = min(selected, key=lambda row: (row["validation_score"], row["seed"]))
    summary = args.output / args.group / "summary"
    save_json(summary / "selection.json", dict(selected_seed=best["seed"], seeds=selected,
                                               criterion="equal-condition validation NLL",
                                               test_requested=args.test))
    subsets = ("validation", "test") if args.test else ("validation",)
    for subset in subsets:
        tables = []
        for path in checkpoints:
            command = [sys.executable, str(directory / "analyze.py"), "--checkpoint", str(path),
                       "--subset", subset, "--device", args.devices[0]]
            if not args.no_simulate:
                command.append("--simulate")
            with (path.parent / f"{subset}.log").open("a") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            tables.append(pd.read_csv(path.parent / subset / "summary" / "metrics.csv"))
        combined = pd.concat(tables, ignore_index=True)
        combined.to_csv(summary / f"{subset}_all_seeds.csv", index=False)
        grouped = combined.groupby(["dataset", "condition"], sort=False)[list(METRICS)].agg(["mean", "std"])
        grouped.to_csv(summary / f"{subset}_mean_std.csv")
    save_json(summary / "status.json", dict(stage="complete", selected_seed=best["seed"],
                                            fit_seeds=args.seeds, subsets=list(subsets),
                                            simulation_complete=not args.no_simulate))
    print(f"Complete. Validation-selected seed: {best['seed']}; summary: {summary}", flush=True)


if __name__ == "__main__":
    main()
