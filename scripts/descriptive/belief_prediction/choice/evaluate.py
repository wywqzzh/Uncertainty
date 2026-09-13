#!/usr/bin/env python
"""Evaluate frozen choice heads on D only after every requested selection exists."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import joblib

from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.choice.fit import (
    STAGE, MODELS, model_name, load_source, load_state, metrics, predict,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--source-stage', required=True)
    parser.add_argument('--source-model', required=True)
    parser.add_argument('--selection-stage', default=STAGE)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--folds', nargs='+', default=['F1', 'F2', 'F3'])
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    if any(fold not in study['folds'] for fold in args.folds):
        parser.error('unknown study fold')
    if any(len(values) != len(set(values)) for values in (args.folds, args.models)):
        parser.error('folds/models must not repeat')
    references = {fold: load_source(study, args.source_stage, args.source_model, fold)[1] for fold in args.folds}
    selected = {}
    for kind in args.models:
        for fold in args.folds:
            name = model_name(args.source_stage, args.source_model, kind)
            result = common.load_selected(study, args.selection_stage, name, fold)
            if (result['study'] != study or result['model'] != name or result['fold'] != fold or result['kind'] != kind
                    or result['source_stage'] != args.source_stage or result['source_model'] != args.source_model
                    or result['source_selection'] != references[fold] or not result['exploration_confirmed']):
                raise ValueError('Frozen choice result/source identity mismatch.')
            path = common.selection_path(study, args.selection_stage, name, fold)
            selected[name, fold] = result, joblib.load(path), path.with_name('evaluation.joblib')
    for (name, fold), (result, selection, path) in selected.items():
        if path.exists():
            if joblib.load(path)['selection'] != selection:
                raise ValueError(f'Frozen choice evaluation mismatch: {path}')
            continue
        state = load_state(study, fold, 'development', result['exploration'])
        development = metrics(predict(result, state), state)
        common.atomic_save(dict(schema='belief-choice-evaluation-v1', stage=args.selection_stage, model=name, fold=fold,
            study=study, selection=selection, source_selection=result['source_selection'],
            fit_seed=result['fit_seed'], parameter_count=result['parameter_count'],
            train=result['train'], validation=result['validation'], development=development), path)
        print(name, fold, 'choice NLL', development['choice_nll_mean'], 'Top1', development['choice_top1'],
              'Top2', development['choice_top2'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
