#!/usr/bin/env python
"""Score frozen fixed-belief candidates; load every selection before opening D."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.readout.fit import states, metrics, stage_for
from uncertainty.benchmarks import belief_readout as br
import joblib
import numpy as np


def predict(result, state):
    kind = result['model']
    table, _ = br.categorical_bias_features(state['geometry'], state['config'])
    if kind in br.NETWORK_SIZES:
        # NumPy replay of the saved two-layer MLP; no GPU required for diagnostics.
        inputs = br.network_inputs(kind, state['means'], state['entropy'], state['belief'])
        weights = result['weights']
        hidden = np.tanh(inputs @ weights['0.weight'].T + weights['0.bias'])
        return hidden @ weights['2.weight'].T + weights['2.bias'] + (table @ result['bias_weights'])[state['current']]
    prepared = br.prepare_readout(kind, state['means'], state['entropy'], bias_features=table,
        current=state['current'], paths=state['geometry'].paths,
        interaction_center=result['interaction_center'], columns=result['columns'])
    return br.readout_logits(result['theta'], prepared)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=common.STUDY)
    parser.add_argument('--models', nargs='+', default=['R1','R2','R3','R4','R5'])
    parser.add_argument('--selection-stage')
    args = parser.parse_args(argv)
    study = common.load_study(args.study)
    selected = {(kind, fold): common.load_selected(study, args.selection_stage or stage_for(kind), kind, fold)
                for kind in args.models for fold in study['folds']}
    for (kind, fold), result in selected.items():
        stage = args.selection_stage or stage_for(kind)
        selection_file = common.selection_path(study, stage, kind, fold)
        selection = joblib.load(selection_file)
        path = selection_file.with_name('evaluation.joblib')
        if path.exists():
            if joblib.load(path)['selection'] != selection:
                raise ValueError(f'Frozen evaluation mismatch: {path}')
            continue
        anchor = dict(config=result['config'], params=result['anchor_params'])
        state = states(study, fold, 'development', anchor)
        development = metrics(predict(result, state), state)
        payload = dict(schema='belief-evaluation-v1', stage=stage, model=kind, fold=fold,
            selection=selection, study=study, fit_seed=result['fit_seed'],
            parameter_count=result['parameter_count'], train=result['train'],
            validation=result['validation'], development=development)
        common.atomic_save(payload, path)
        print(kind,fold,'Top1',development['eye_top1'],'Top2',development['eye_top2'],
              'NLL',development['eye_nll_mean'],flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
