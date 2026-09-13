#!/usr/bin/env python
"""Evaluate development sessions only after every fold's selection is frozen."""

import argparse
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.descriptive.belief_prediction import common
import joblib
from uncertainty.categorical import CategoricalParams, run_model


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=common.STUDY)
    parser.add_argument('--selection-stage',default='00_baseline')
    args=parser.parse_args(argv)
    study=common.load_study(args.study)
    selected={fold:common.load_selected(study,args.selection_stage,'R0',fold) for fold in study['folds']}
    for fold,payload in selected.items():
        selection=joblib.load(common.selection_path(study,args.selection_stage,'R0',fold))
        path=common.selection_path(study,args.selection_stage,'R0',fold).with_name('evaluation.joblib')
        if path.exists():
            if joblib.load(path)['selection']!=selection:
                raise ValueError('Existing evaluation refers to a different selection.')
            print('reusing',path,flush=True)
            continue
        data,geometry,model,frame=common.load_data(study,fold,'development',payload['config'])
        run=run_model(data,geometry,model,CategoricalParams(**payload['params']))
        values=common.eye_metrics(run.fixation_probabilities,run.fixation_losses,data,frame.session_id)
        output=dict(schema='belief-evaluation-v1',stage=args.selection_stage,model='R0',fold=fold,
            selection=selection,study=study,fit_seed=payload['fit_seed'],parameter_count=payload['parameter_count'],
            train=payload['train'],validation=payload['validation'],development=values)
        common.atomic_save(output,path)
        print(fold,'D Top1',values['eye_top1'],'Top2',values['eye_top2'],'NLL',values['eye_nll_mean'],flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
