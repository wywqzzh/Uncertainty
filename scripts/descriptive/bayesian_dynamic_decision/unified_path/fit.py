"""Fit a STOP readout jointly across one subject's task conditions."""

import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import (
    GROUPS, OUTPUT, REVEALED_OUTPUT, build_model_from_config, evaluate_conditions, initial_record,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.set_defaults(forgetting=True)
    parser.add_argument('--max-epochs', type=int, default=1000)
    parser.add_argument('--patience', type=int, default=1000)
    parser.add_argument('--validation-interval', type=int, default=5)
    parser.add_argument('--revealed-observation', action='store_true',
                        help='Four mask conditions, revealed fixation and masked periphery, without gamma penalty.')
    parser.add_argument('--reference-train-size', type=int,
                        help='Subsample only reference TRAIN trials; keep validation/test fixed.')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    if args.output is None:
        args.output = REVEALED_OUTPUT if args.revealed_observation else OUTPUT
    if args.reference_train_size is None and args.group == 'yaya_mvb':
        args.reference_train_size = 2088
    fit(args, create_record=partial(initial_record, reference_train_size=args.reference_train_size,
                                   revealed_observation=args.revealed_observation),
        model_factory=build_model_from_config, evaluator=evaluate_conditions)


if __name__ == '__main__':
    main()
