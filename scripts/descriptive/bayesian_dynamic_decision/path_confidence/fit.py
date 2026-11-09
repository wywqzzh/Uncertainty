"""Fit noise-free path confidence, jointly across contrasts or on one dataset."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

# This loop accepts a model/factory/evaluator; no diffusion solver is invoked.
from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    GROUPS, OUTPUT, build_model, evaluate_conditions, initial_record,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--group', choices=GROUPS)
    target.add_argument('--dataset', choices=DATASET_PATHS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-forgetting', action='store_false', dest='forgetting', default=True)
    parser.add_argument('--max-epochs', type=int, default=1500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.resume and args.smoke_test:
        parser.error('--resume and --smoke-test cannot be combined.')
    args.group = args.dataset or args.group or 'xixi_bhv'
    fit(args, create_record=initial_record, model_factory=build_model, evaluator=evaluate_conditions)


if __name__ == '__main__':
    main()
