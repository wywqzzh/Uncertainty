"""Fit or verify the six history-only choice groups on the frozen formal splits."""

from argparse import ArgumentParser

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

import pandas as pd
import torch

from uncertainty.config import FIT_GROUPS, MONKEYS
from uncertainty.training.history import CHOICE_ROOT as ROOT
from uncertainty.training.history import fit_choice_group as fit_group


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Replay saved fits without writing")
    args = parser.parse_args()
    run(verify_only=args.verify_only)


def run(*, verify_only):
    torch.set_num_threads(1)
    params, rows = [], []
    for monkey in MONKEYS:
        for group in FIT_GROUPS:
            record = fit_group(monkey, group, verify_only=verify_only)
            state = record["state_dict"]
            params.append(dict(
                monkey=monkey, group=group, train_nll=record["train_loss"],
                **{f"lambda_{i}": x for i, x in enumerate(state["retention"], 1)},
                **{f"w_{i}": x for i, x in enumerate(state["weights"], 1)},
            ))
            for name, scores in record["validation"].items():
                split = record["split"][name]
                rows.append(dict(monkey=monkey, group=group, dataset=name,
                                 train_trials=len(split["train"]), validation_trials=len(split["validation"]),
                                 **scores))
                print(f"{name}  Top 1 {scores['top1']:.2%}  Top 2 {scores['top2']:.2%}  "
                      f"NLL {scores['nll']:.4f}", flush=True)
    for name, results in (("parameters", params), ("validation", rows)):
        frame = pd.DataFrame(results)
        path = ROOT / f"{name}.csv"
        if not verify_only:
            frame.to_csv(path, index=False)
        pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=0, atol=1e-11)


if __name__ == "__main__":
    main()
