"""Time the same TRAIN batch with path confidence and both retained DDM grids."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import load_dataset, make_tensors
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import (
    GROUPS, OUTPUT, build_model as build_confidence, initial_record,
)
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import (
    OUTPUT as DDM_OUTPUT, build_model as build_ddm, checkpoint_path, load_model as load_ddm,
)


def summarize(samples):
    milliseconds = np.asarray(samples) * 1000
    return dict(median_ms=float(np.median(milliseconds)),
                p25_ms=float(np.quantile(milliseconds, .25)),
                p75_ms=float(np.quantile(milliseconds, .75)),
                samples_ms=milliseconds.tolist())


def measure_models(models, batch, condition, mean_length, *, device, warmup, repeats):
    """Alternate model order and synchronize each complete forward/loss/backward."""
    results = {name: {} for name in models}

    def synchronize():
        if device.startswith('cuda'):
            torch.cuda.synchronize(device)

    for backward in (False, True):
        phase = 'forward_loss_backward' if backward else 'forward_loss'
        durations = {name: [] for name in models}
        peaks = {name: [] for name in models}
        names = list(models)
        for repeat in range(warmup + repeats):
            for name in (names if repeat % 2 == 0 else names[::-1]):
                model = models[name]
                model.train(backward)
                model.zero_grad(set_to_none=True)
                synchronize()
                if device.startswith('cuda'):
                    baseline_bytes = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                tick = perf_counter()
                with torch.set_grad_enabled(backward):
                    output = model(batch.value_indices, batch.fixations, batch.lengths, condition)
                    loss = model.loss(*output[:3], batch.fixations, batch.lengths, batch.choices, mean_length)
                    if backward:
                        loss.backward()
                del output, loss
                synchronize()
                duration = perf_counter() - tick
                if repeat >= warmup:
                    durations[name].append(duration)
                    if device.startswith('cuda'):
                        peaks[name].append((torch.cuda.max_memory_allocated(device) - baseline_bytes) / 2**20)
        for name in models:
            results[name][phase] = summarize(durations[name])
            if peaks[name]:
                results[name][phase]['incremental_peak_cuda_mib'] = float(max(peaks[name]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--dataset', help='A condition of this group; defaults to c0.0625.')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)

    path = checkpoint_path(DDM_OUTPUT, args.group, True)
    original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    evaluation_ddm, geometry, record = load_ddm(path, args.device)
    dataset = args.dataset or f'{GROUPS[args.group]}-c0.0625_dedup'
    datasets = record['config']['model']['joint_contrast']['datasets']
    condition = datasets.index(dataset)
    data = load_dataset(dataset, record['config'], split=dict(train=record['split'][dataset]['train']))
    train = make_tensors(data, record['config'], args.device)['train']
    indices = np.random.default_rng(1234).permutation(len(train.lengths))[:args.batch_size]
    batch = train.select(torch.as_tensor(indices, device=args.device))
    mean_length = float(train.lengths.double().mean())

    training_config = deepcopy(record.get('fitting_config', record['config']))
    training_ddm = build_ddm(training_config, geometry).to(args.device)
    # Numerical grid buffers belong to their respective solvers. Copy learned
    # parameters only, keeping both grids and all original files unchanged.
    with torch.no_grad():
        source = dict(evaluation_ddm.named_parameters())
        for name, parameter in training_ddm.named_parameters():
            parameter.copy_(source[name])

    confidence_config = initial_record(args.group, True)['config']
    confidence = build_confidence(confidence_config, geometry).to(args.device)
    confidence.belief.load_state_dict(evaluation_ddm.belief.state_dict())
    confidence.fixation_head.load_state_dict(evaluation_ddm.fixation_head.state_dict())
    models = dict(path_confidence=confidence, ddm_training_grid=training_ddm, ddm_evaluation_grid=evaluation_ddm)
    with torch.no_grad():
        reference = evaluation_ddm.belief(batch.value_indices, batch.fixations, batch.lengths, condition)
        for model in models.values():
            beliefs = model.belief(batch.value_indices, batch.fixations, batch.lengths, condition)
            torch.testing.assert_close(beliefs, reference, atol=0., rtol=0.)
            features = model.features(beliefs, batch.fixations, batch.lengths)
            expected = evaluation_ddm.fixation_head(features)
            torch.testing.assert_close(model.fixation_head(features), expected, atol=0., rtol=0.)

    results = measure_models(models, batch, condition, mean_length, device=args.device,
                             warmup=args.warmup, repeats=args.repeats)
    for name, result in results.items():
        result['parameter_count'] = sum(p.numel() for p in models[name].parameters())
        for phase in ('forward_loss', 'forward_loss_backward'):
            result[phase]['relative_to_path_confidence'] = (
                result[phase]['median_ms'] / results['path_confidence'][phase]['median_ms'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != original_hash:
        raise RuntimeError('The original checkpoint changed during benchmarking.')
    report = dict(dataset=dataset, group=args.group, device=args.device,
        hardware=torch.cuda.get_device_name(args.device) if args.device.startswith('cuda') else 'CPU',
        dtype='float64', torch_version=str(torch.__version__), warmup=args.warmup, repeats=args.repeats,
        batch=dict(trials=len(batch.lengths), fixations=int(batch.lengths.sum()),
                   active_states=int((batch.lengths + 1).sum()), padded_steps=batch.fixations.shape[1],
                   mean_fixations=float(batch.lengths.double().mean()), max_fixations=int(batch.lengths.max()),
                   trial_ids=data['subsets']['train']['trials'].trial_ids[indices].tolist()),
        ddm_training_grid=training_config['model']['adaptive_race'],
        ddm_evaluation_grid=record['config']['model']['adaptive_race'],
        common_belief_and_fixation_exactly_equal=True, original_checkpoint_sha256=original_hash,
        note='Same TRAIN trials, fitted DDM belief/fixation parameters, no optimizer updates or TEST. '
             'New confidence threshold/temperatures retain their initial values. '
             'Forward includes belief, all readouts and loss; backward includes all learnable parameters. '
             'Data loading, GPU transfer and zero_grad are outside timing.', results=results)
    destination = args.output or OUTPUT / 'benchmarks' / f'{dataset}_same_batch.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + '\n')
    summary = {}
    for name, result in results.items():
        summary[name] = {}
        for phase in ('forward_loss', 'forward_loss_backward'):
            metrics = dict(result[phase])
            metrics.pop('samples_ms')
            summary[name][phase] = metrics
    print(json.dumps(dict(output=str(destination), dataset=dataset, trials=len(batch.lengths),
                          fixations=int(batch.lengths.sum()), results=summary), indent=2))


if __name__ == '__main__':
    main()
