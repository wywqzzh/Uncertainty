#!/usr/bin/env python
"""Separate target-data refitting from zero-shot parameter transfer on historical D."""

import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[4]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import joblib
import numpy as np
from uncertainty.categorical import CategoricalParams, run_model
from scripts.descriptive.belief_prediction import common
from scripts.descriptive.belief_prediction.readout.fit import states, metrics
from scripts.descriptive.belief_prediction.readout.evaluate import predict
from scripts.descriptive.belief_prediction.transfer.fit import load_checkpoint, load_studies


def evaluate_checkpoint(study,fold,result):
    if result['model']=='R0':
        data,geometry,config,frame=common.load_data(study,fold,'development',result['config'])
        run=run_model(data,geometry,config,CategoricalParams(**result['params']))
        return common.eye_metrics(run.fixation_probabilities,run.fixation_losses,data,frame.session_id)
    state=states(study,fold,'development',dict(config=result['config'],params=result['anchor_params']))
    return metrics(predict(result,state),state)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies',nargs='+',type=Path,required=True)
    parser.add_argument('--source-study',type=Path,default=common.STUDY)
    parser.add_argument('--models',nargs='+',choices=['R0','R4','R5'],default=['R0','R4','R5'])
    parser.add_argument('--source-baseline-stage',default='00_baseline_confirm')
    parser.add_argument('--source-readout-stage',default='01_readout_confirm')
    parser.add_argument('--target-baseline-stage',default='00_baseline')
    parser.add_argument('--target-readout-stage',default='01_readout')
    parser.add_argument('--comparison-stage',default='comparison')
    args=parser.parse_args(argv)
    source=common.load_study(args.source_study)
    targets=load_studies(args.studies)
    if len(set(args.models))!=len(args.models):
        parser.error('Models must not repeat.')
    # Freeze/load every source and target selection before any D data is read.
    checkpoints={}
    for study in targets:
        for fold in study['folds']:
            for kind in args.models:
                for mode,config,stage in [
                    ('parameter_transfer',source,args.source_baseline_stage if kind=='R0' else args.source_readout_stage),
                    ('refit',study,args.target_baseline_stage if kind=='R0' else args.target_readout_stage)]:
                    result,selection=load_checkpoint(config,stage,kind,fold)
                    checkpoints[study['dataset'],fold,kind,mode]=(result,selection)
    pending=[]
    for study in targets:
        for fold in study['folds']:
            for kind in args.models:
                path=ROOT/study['output']/args.comparison_stage/kind/fold/'evaluation.joblib'
                selected={mode:checkpoints[study['dataset'],fold,kind,mode][1] for mode in ('refit','parameter_transfer')}
                if path.exists():
                    record=joblib.load(path)
                    if (record['study']!=study or record['source_study']!=source or record['selections']!=selected
                            or record['model']!=kind or record['fold']!=fold):
                        raise ValueError(f'Frozen transfer evaluation mismatch: {path}')
                else:
                    record=None
                pending.append((study,fold,kind,path,selected,record))
    records=[]
    paired={}
    for study,fold,kind,path,selected,record in pending:
        fresh=record is None
        if fresh:
            record=dict(schema='belief-transfer-evaluation-v1',study=study,source_study=source,
                        model=kind,fold=fold,selections=selected)
            for mode in ('refit','parameter_transfer'):
                record[mode]=evaluate_checkpoint(study,fold,checkpoints[study['dataset'],fold,kind,mode][0])
        for mode in ('refit','parameter_transfer'):
            row=record[mode]
            reference=paired.setdefault((study['dataset'],fold),row)
            if (row['prediction_count']!=reference['prediction_count']
                    or any(not np.array_equal(row[field],reference[field]) for field in
                           ('trial_ids','sessions','trial_prediction_count'))):
                raise ValueError('Transfer and refit comparisons require identical ordered target D predictions.')
        if fresh:
            common.atomic_save(record,path)
        records.append(record)
        print(study['dataset'],fold,kind,[(m,record[m]['eye_top1'],record[m]['eye_nll_mean']) for m in ('refit','parameter_transfer')],flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from scripts.descriptive.belief_prediction.compare import save
    fig,axes=plt.subplots(len(targets),3,figsize=(17,5*len(targets)),squeeze=False,layout='constrained')
    for row,study in enumerate(targets):
        for ax,key in zip(axes[row],('eye_top1','eye_top2','eye_nll_mean')):
            for offset,mode,color in [(-.2,'refit','#3976aa'),(.2,'parameter_transfer','#cf8833')]:
                values=[]
                for kind in args.models:
                    items=[r[mode] for r in records if r['study']==study and r['model']==kind]
                    values.append(np.average([r[key] for r in items],weights=[r['prediction_count'] for r in items]))
                ax.bar(np.arange(len(args.models))+offset,values,.38,label=mode,color=color)
            ax.set(title=f"{study['dataset']}\n{key}",xticks=np.arange(len(args.models)),xticklabels=args.models,ylim=(0,1 if key!='eye_nll_mean' else None))
            if key!='eye_nll_mean':ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend()
    fig.suptitle(f"Historical chronological D: target refit versus direct {source['dataset']} parameter transfer\n"
                 'Own-V selections; budgets recorded in selections, not necessarily equal. Not a new blind test.')
    output=ROOT/source['output']/'05_transfer'
    if args.comparison_stage!='comparison':
        output=output/args.comparison_stage
    save(fig,output/'figs/structure_and_parameter_transfer.png')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
