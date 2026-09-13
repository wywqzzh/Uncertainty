#!/usr/bin/env python
"""Evaluate loss sensitivity on D only after all requested refits are frozen."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import joblib

from scripts.descriptive.belief_prediction.sensitivity import fit


def main(argv=None):
    args = fit.argument_parser(__doc__).parse_args(argv)
    study = fit.common.load_study(args.study)
    sources = fit.requested_sources(args, study)
    selected = {}
    counts = set()
    for (fold, readout, variant), (_, _, baseline, refs, _) in sources.items():
        name = fit.obs.model_name(readout, variant)
        result = fit.common.load_selected(study, fit.STAGE, name, fold)
        fit.validate_result(result, study, fold, readout, variant, refs, baseline)
        path = fit.common.selection_path(study, fit.STAGE, name, fold)
        selection, output = joblib.load(path), path.with_name('evaluation.joblib')
        counts.add(selection['count'])
        if output.exists() and joblib.load(output)['selection'] != selection:
            raise ValueError('Frozen sensitivity evaluation mismatch.')
        selected[name, fold] = result, selection, output
    if len(counts) != 1:
        raise ValueError('Paired sensitivity selections require the same start budget.')
    # No D access until all source hashes, model selections and existing outputs pass.
    for (name, fold), (result, selection, output) in selected.items():
        if output.exists():
            continue
        state = fit.obs.load_state(study, fold, 'development', result['config'])
        development = fit.obs.metrics(fit.obs.predict(result, state), state)
        fit.common.atomic_save(dict(schema='belief-evaluation-v1', stage=fit.STAGE, model=name, fold=fold,
            study=study, selection=selection, loss_settings=result['loss_settings'],
            source_selection=result['source_selection'], observation_selection=result['observation_selection'],
            fit_seed=result['fit_seed'], parameter_count=result['parameter_count'],
            train=result['train'], validation=result['validation'], development=development), output)
        print(name, fold, 'Top1', development['eye_top1'], 'Top2', development['eye_top2'],
              'NLL', development['eye_nll_mean'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
