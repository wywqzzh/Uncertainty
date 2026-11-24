"""Fit distribution-derived choices and confidence stopping on TRAIN only."""

import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    OUTPUT,
    GROUPS,
    initial_record,
    build_model_from_config,
    evaluate_conditions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--contrasts", nargs="+", choices=("reference", "1", "0.25", "0.125", "0.0625"),
                        help="Conditions for a fresh fit; resume uses the saved condition set.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=500)
    parser.add_argument("--validation-interval", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.set_defaults(forgetting=True)
    args = parser.parse_args()
    fit(
        args,
        create_record=partial(initial_record, contrasts=args.contrasts),
        model_factory=build_model_from_config,
        evaluator=evaluate_conditions,
    )


if __name__ == "__main__":
    main()
