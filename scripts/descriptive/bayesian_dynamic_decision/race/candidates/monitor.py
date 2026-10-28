"""Read saved candidate progress; never change fitting or evaluate predictions."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import CANDIDATES, OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import checkpoint_path, GROUPS


def snapshot(output, group):
    folder = output/'batch'/group
    status = json.loads((folder/'status.json').read_text())
    models = {}
    for candidate in CANDIDATES:
        path = checkpoint_path(output/candidate, group, False)
        progress = path.with_suffix('.progress.joblib')
        source = progress if progress.exists() else path
        if not source.exists():
            models[candidate] = dict(stage=status['jobs'][candidate]['stage'])
            continue
        record = joblib.load(source)
        models[candidate] = dict(epoch=record['epochs'], best_epoch=record['best_epoch'],
            parameters=record['parameter_count'], fit_seconds=record['fit_seconds'],
            evaluation_stage=record['evaluation_stage'], stop_reason=record['stop_reason'],
            best_validation=record['validation']['mean'],
            conditions={dataset:{key:float(metrics[key]) for key in
                ('fixation_top1','stop_top1','terminal_stop_top1','choice_top1','selection_score')}
                for dataset,metrics in record['validation']['conditions'].items()})
    value = dict(timestamp=datetime.now(timezone.utc).isoformat(), stage=status['stage'], models=models)
    destination = folder/'monitoring'
    destination.mkdir(parents=True,exist_ok=True)
    temporary = destination/'latest.tmp'
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(destination/'latest.json')
    with (destination/'history.jsonl').open('a') as stream:
        stream.write(json.dumps(value)+'\n')
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--group',choices=GROUPS,default='xixi_bhv')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=float,default=60.)
    args=parser.parse_args()
    while True:
        result=snapshot(args.output,args.group)
        print(json.dumps(dict(stage=result['stage'],epochs={c:r.get('epoch') for c,r in result['models'].items()})),flush=True)
        if not args.watch or result['stage'] in ('complete','failed'):
            break
        time.sleep(args.interval)
