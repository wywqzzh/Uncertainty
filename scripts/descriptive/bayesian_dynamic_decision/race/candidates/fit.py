"""Fit one A/B/C experiment, reusing the five-condition training loop."""
import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import GROUPS
from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import (
    CANDIDATES, OUTPUT, build_model, evaluate_conditions, initial_record,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=CANDIDATES, required=True)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=1500)
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.resume and args.smoke_test:
        parser.error('--resume and --smoke-test cannot be combined.')
    args.output = args.output / args.candidate
    args.forgetting = False
    fit(args, create_record=partial(initial_record, candidate=args.candidate),
        model_factory=build_model, evaluator=evaluate_conditions)


if __name__ == '__main__':
    main()
