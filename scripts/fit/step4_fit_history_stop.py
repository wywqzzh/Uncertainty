"""Fit or replay ten independent history-only stopping models on the formal splits."""

from argparse import ArgumentParser

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import _bootstrap  # noqa: F401

import pandas as pd
import torch

from uncertainty.data.datasets import CONTRASTS, SUBJECTS, group_datasets
from uncertainty.training.history import NONNEGATIVE
from uncertainty.training.history import STOP_ROOT as ROOT
from uncertainty.training.history import fit_stop_condition as fit_condition


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check fits and tables without writing")
    args = parser.parse_args()
    run(verify_only=args.verify_only)


def run(*, verify_only):
    torch.set_num_threads(1)
    params, rows = [], []
    for monkey, group in SUBJECTS.items():
        for c, name in zip(("No mask", *CONTRASTS), group_datasets(group), strict=True):
            record, direction = fit_condition(name, verify_only=verify_only)
            meta = dict(monkey=monkey, condition=c, dataset=name)
            scores = record["validation"]
            rows.append(dict(**meta, train_trials=len(record["split"]["train"]),
                             validation_trials=len(record["split"]["validation"]),
                             train_nll=record["train_nll"], **scores))
            for i, term in enumerate(record["terms"]):
                estimate = record["state_dict"]["coefficients"][i]
                bounded = term in NONNEGATIVE
                params.append(dict(**meta, term=term, estimate=estimate, nonnegative=bounded,
                                   at_bound=bounded and estimate == 0., separation=direction is not None,
                                   max_projected_gradient=record["max_projected_gradient"]))
            print(f"{name}  NLL {scores['stopping_time_nll']:.4f}  "
                  f"terminal {scores['terminal_stop_top1']:.2%}  "
                  f"separating direction: {direction}", flush=True)
    for name, items in (("parameters", params), ("validation", rows)):
        frame = pd.DataFrame(items)
        path = ROOT / f"{name}.csv"
        if not verify_only:
            frame.to_csv(path, index=False)
        pd.testing.assert_frame_equal(frame, pd.read_csv(path), rtol=0, atol=1e-10)


if __name__ == "__main__":
    main()
