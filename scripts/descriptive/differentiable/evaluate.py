#!/usr/bin/env python
"""Select a saved checkpoint by validation; explicitly unlock final test replay."""

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch

from uncertainty.differentiable import TrialTensors
from scripts.descriptive.differentiable.common import (
    evaluate, load_result, load_subset, restore_model, save_result, select_main)


def select_checkpoint(result_dir):
    paths = sorted(Path(result_dir).glob("data/*/*_seed-*.joblib"))
    if not paths:
        raise ValueError("No differentiable checkpoints found.")
    results = [load_result(path) for path in paths]
    if any(result["config"] != results[0]["config"] for result in results):
        raise ValueError("Result directory contains different experiment configurations.")
    selected = select_main(results)
    path = next(path for path, result in zip(paths, results) if result is selected)
    return path, selected, results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--unlock-test", action="store_true", help="Replay the validation-selected checkpoint on train/validation/test")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    path, result, _ = select_checkpoint(args.result_dir)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"selected seed={result['fit_seed']} epoch={result['best_epoch']} sha256={digest}", flush=True)
    if not args.unlock_test:
        print("Dry run: checkpoint selected; no dataset loaded.")
        return 0
    model = restore_model(result, args.device)
    config = result["config"]
    subsets = {}
    for subset in ("train", "validation", "test"):
        prepared = load_subset(config, subset)
        values = TrialTensors.from_trials(prepared["trials"], prepared["geometry"],
                                         config["model"]["belief"]["value_levels"]).to(args.device)
        subsets[subset] = evaluate(model, values, prepared, result["train_mean_length"], config["training"]["batch_size"])
        print(subset, {key: subsets[subset][key] for key in ("eye_top1", "choice_top1", "selection_score")}, flush=True)
    output = args.result_dir / "final/evaluation.joblib"
    save_result(output, dict(schema_version="differentiable-evaluation-v1", config=config,
                            fit_seed=result["fit_seed"], best_epoch=result["best_epoch"],
                            checkpoint=dict(path=str(path.resolve()), sha256=digest), subsets=subsets))
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
