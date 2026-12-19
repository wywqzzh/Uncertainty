"""Common training protocol for the two STOP controls."""

import argparse

from uncertainty.config import FIT_GROUPS, MONKEYS, SEED
from uncertainty.training.bayesian import fit_dataset


def fit_stop(root, initializer, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("monkey", choices=MONKEYS)
    parser.add_argument("group", choices=FIT_GROUPS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.set_defaults(
        method="expected",
        seed=SEED,
        device="cuda",
        eager=False,
        reference_kernels=False,
        epochs=1000,
    )
    args = parser.parse_args()
    fit_dataset(
        root / "fits" / f"{args.monkey}_{args.group}",
        **vars(args),
        initializer=initializer,
    )
