"""Optional TRAIN-only forward/backward timing; no optimizer or saved checkpoint."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[5]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]

import numpy as np
import torch
from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import CANDIDATES,build_model,initial_record
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import GROUPS,prepare_conditions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',choices=CANDIDATES,required=True)
    parser.add_argument('--group',choices=GROUPS,default='xixi_bhv')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    record=initial_record(args.group,False,candidate=args.candidate)
    prepared,batches=prepare_conditions(record,('train',),args.device)
    geometry=next(iter(prepared.values()))['geometry']
    model=build_model(record['config'],geometry).to(args.device).train()
    batches=[parts['train'] for parts in batches.values()]
    means=[float(b.lengths.double().mean()) for b in batches]

    def sync():
        if args.device.startswith('cuda'):torch.cuda.synchronize(args.device)

    durations=[]
    if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats(args.device)
    for repeat in range(args.repeats+1):
        sync();tick=perf_counter()
        model.zero_grad(set_to_none=True)
        for condition,(batch,mean) in enumerate(zip(batches,means)):
            part=batch.select(slice(0,args.batch_size))
            output=model(part.value_indices,part.fixations,part.lengths,condition)
            loss=model.loss(*output[:3],part.fixations,part.lengths,part.choices,mean)/len(batches)
            loss.backward()
        sync()
        if repeat:durations.append(perf_counter()-tick)
    steps=int(np.ceil(max(len(b.lengths) for b in batches)/args.batch_size))
    print(json.dumps(dict(candidate=args.candidate,parameters=sum(p.numel() for p in model.parameters()),
        seconds_per_five_condition_update=float(np.median(durations)),
        estimated_epoch_seconds=float(np.median(durations)*steps),
        peak_cuda_bytes=torch.cuda.max_memory_allocated(args.device) if args.device.startswith('cuda') else None,
        note='Untrained TRAIN-only timing; no optimizer, validation, TEST or saved artifacts.')))


if __name__=='__main__':
    main()
