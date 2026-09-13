#!/usr/bin/env python
"""Score D only after every requested observation/readout/fold selection is frozen."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import joblib

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.observation.fit import (
    READOUTS, STAGE, VARIANTS, load_state, metrics, model_name, predict,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--readouts', nargs='+', choices=READOUTS, default=['R0'])
    parser.add_argument('--variants', nargs='+', choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    parser.add_argument('--selection-stage', default=STAGE)
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if any(fold not in study['folds'] for fold in args.folds):
        parser.error('unknown study fold')
    if any(len(values) != len(set(values)) for values in (args.folds, args.readouts, args.variants)):
        parser.error('folds/readouts/variants must not repeat')
    # Complete this barrier, including checkpoint hash validation, before any D load.
    selected = {}
    for readout in args.readouts:
        for variant in args.variants:
            for fold in args.folds:
                name = model_name(readout, variant)
                result = common.load_selected(study, args.selection_stage, name, fold)
                if (result['study'] != study or result['readout'] != readout
                        or result['variant'] != variant or result['fold'] != fold):
                    raise ValueError('Frozen observation result identity mismatch.')
                path = common.selection_path(study, args.selection_stage, name, fold)
                selected[name, fold] = result, joblib.load(path), path.with_name('evaluation.joblib')
    for (name, fold), (result, selection, path) in selected.items():
        if path.exists():
            if joblib.load(path)['selection'] != selection:
                raise ValueError(f'Frozen evaluation mismatch: {path}')
            continue
        state = load_state(study, fold, 'development', result['config'])
        development = metrics(predict(result, state), state)
        common.atomic_save(dict(schema='belief-evaluation-v1', stage=args.selection_stage, model=name, fold=fold,
            study=study, selection=selection, fit_seed=result['fit_seed'],
            parameter_count=result['parameter_count'], train=result['train'],
            validation=result['validation'], development=development), path)
        print(name, fold, 'Top1', development['eye_top1'], 'Top2', development['eye_top2'],
              'NLL', development['eye_nll_mean'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
