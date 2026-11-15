"""Fit path acceptance plus exploration-gain STOP without opening TEST."""

import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    GROUPS, OUTPUT, PROGRESS_OUTPUT, CONFIRMATION_OUTPUT, build_model, evaluate_conditions, initial_record,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path)
    extension = parser.add_mutually_exclusive_group()
    extension.add_argument('--progress-weight', type=float,
                        help='Enable completed-fixation STOP term with this positive initial coefficient.')
    extension.add_argument('--confirmation-weight', type=float,
                        help='Enable 1 - minimum node entropy with this positive initial coefficient.')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-forgetting', action='store_false', dest='forgetting', default=True)
    parser.add_argument('--max-epochs', type=int, default=500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.progress_weight is not None and args.progress_weight <= 0:
        parser.error('--progress-weight must be positive.')
    if args.confirmation_weight is not None and args.confirmation_weight <= 0:
        parser.error('--confirmation-weight must be positive.')
    if args.output is None:
        args.output = OUTPUT if args.progress_weight is None else PROGRESS_OUTPUT
        if args.confirmation_weight is not None:
            args.output = CONFIRMATION_OUTPUT
    if args.resume and args.smoke_test:
        parser.error('--resume and --smoke-test cannot be combined.')
    create_record = partial(initial_record, progress_weight=args.progress_weight,
                            confirmation_weight=args.confirmation_weight)
    fit(args, create_record=create_record, model_factory=build_model, evaluator=evaluate_conditions)


if __name__ == '__main__':
    main()
