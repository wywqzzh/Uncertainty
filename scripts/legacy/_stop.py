"""Common training protocol for the two STOP controls."""

import argparse

from uncertainty.data.datasets import prepare_conditions
from uncertainty.experiments.registry import GROUPS, MONKEYS, SEED
from uncertainty.training.paired import fit_dataset


def fit_stop(root, initializer, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("monkey", choices=MONKEYS)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.set_defaults(
        method="expected",
        seed=SEED,
        choice="depth",
        unit_weights=True,
        device="cuda",
        eager=False,
        reference_kernels=False,
        epochs=1000,
    )
    args = parser.parse_args()
    fit_dataset(
        args,
        root / "fits" / f"{args.monkey}_{args.group}",
        prepare_conditions,
        initializer=initializer,
    )
