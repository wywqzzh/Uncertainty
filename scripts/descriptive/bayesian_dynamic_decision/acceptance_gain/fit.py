"""Fit path acceptance plus exploration-gain STOP without opening TEST."""

import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    GROUPS, OUTPUT, CONDITION_OUTPUT, CHOICE_OUTPUT, CHOICE_LABELS,
    build_model, evaluate_conditions, initial_record,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--condition-threshold', action='store_true',
                        help='Learn one reward criterion per condition, with shared learned smoothing.')
    parser.add_argument('--choice-mode', choices=['acceptance', *CHOICE_LABELS], default='acceptance')
    parser.add_argument('--device', default='cuda')
    parser.set_defaults(forgetting=True)
    parser.add_argument('--max-epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.output is None:
        args.output = (CHOICE_OUTPUT / args.choice_mode if args.choice_mode != 'acceptance'
                       else CONDITION_OUTPUT if args.condition_threshold else OUTPUT)
    if args.resume and args.smoke_test:
        parser.error('--resume and --smoke-test cannot be combined.')
    create_record = partial(initial_record, condition_threshold=args.condition_threshold,
                            choice_mode=args.choice_mode)
    fit(args, create_record=create_record, model_factory=build_model, evaluator=evaluate_conditions)


if __name__ == '__main__':
    main()
