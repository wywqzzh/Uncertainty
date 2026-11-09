"""Audit the selected fit, cache TEST predictions, simulate and draw figures."""

import argparse
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, evaluate_prediction, predict, save_result, select_trials,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import plot_stop_probabilities
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.analyze import (
    distribution_metrics, parameter_hash, simulate_frame,
)
from scripts.descriptive.bayesian_dynamic_decision.path_confidence.common import OUTPUT as CONFIDENCE_OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import OUTPUT as DDM_OUTPUT
from scripts.descriptive.bayesian_dynamic_decision.path_satisficing.common import (
    GROUPS, METRICS, OUTPUT, checkpoint_path, condition_snapshot, load_model, prepare_conditions,
)
from scripts.descriptive.bayesian_dynamic_decision.path_satisficing.plot import (
    plot_evidence, plot_accuracy_summary, plot_count_summary, plot_counts, plot_history,
    plot_observation_summary, plot_predictions,
)


@torch.no_grad()
def decision_details(model, prediction, trials, batch_size=512):
    """Independent NumPy decision formulas, using exact reward PMFs from torch."""
    active = np.arange(prediction.beliefs.shape[1])[None] <= trials.lengths[:, None]
    states = prediction.beliefs[active]
    device = next(model.parameters()).device
    good, complement = [], []
    for start in range(0, len(states), batch_size):
        probability, other = model.acceptability(torch.tensor(states[start:start + batch_size], device=device))
        good.append(probability.cpu().numpy())
        complement.append(other.cpu().numpy())
    q, other = np.concatenate(good), np.concatenate(complement)
    evidence = np.log(q) - np.log(other)
    stop = expit((evidence.max(-1) - float(model.stop_boundary)) / float(model.stop_temperature))
    choice = softmax(evidence / float(model.choice_temperature), axis=-1)
    values = dict(good_probability=q, path_evidence=evidence,
                  conditional_choice=choice, commitment_probability=stop[:, None] * choice)
    details = {}
    for name, value in values.items():
        details[name] = np.full((*active.shape, 8), np.nan)
        details[name][active] = value
    details['stop_probability'] = np.full(active.shape, np.nan)
    details['stop_probability'][active] = stop
    return details


def audit_validation(model, record, device, root):
    prepared, tensors = prepare_conditions(record, ('validation',), device)
    audits = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        snapshot = condition_snapshot(model, record['config'], data['geometry'], condition)
        trials = data['subsets']['validation']['trials']
        first = predict(snapshot, tensors[dataset]['validation'], 128)
        second = predict(snapshot, tensors[dataset]['validation'], 64)
        details = decision_details(snapshot, first, trials)
        active = np.arange(first.beliefs.shape[1])[None] <= trials.lengths[:, None]
        expected_stop = details['stop_probability'][active]
        terminal = details['conditional_choice'][np.arange(trials.trial_count), trials.lengths]
        errors = [float(np.max(np.abs(getattr(first, name) - getattr(second, name))))
                  for name in ('fixation_probabilities', 'stop_probabilities', 'choice_probabilities', 'beliefs')]
        errors += [float(np.max(np.abs(expected_stop - first.stop_probabilities[..., 1][active]))),
                   float(np.max(np.abs(details['commitment_probability'][active].sum(-1) - expected_stop))),
                   float(np.max(np.abs(terminal - first.choice_probabilities))),
                   float(np.max(np.abs(first.beliefs.sum(-1) - 1.)))]
        normalized = all(np.max(np.abs(getattr(first, name).sum(-1) - 1.)) < 1e-12
                         for name in ('fixation_probabilities', 'stop_probabilities', 'choice_probabilities'))
        audits[dataset] = dict(passed=bool(np.isfinite(errors).all() and max(errors) < 1e-10 and normalized),
                               max_probability_error=max(errors))
        print(json.dumps(dict(stage='validation_audit', dataset=dataset, **audits[dataset])), flush=True)
    (root / 'validation_audit.json').write_text(json.dumps(audits, indent=2) + '\n')
    if not all(row['passed'] for row in audits.values()):
        raise RuntimeError('Validation probability audit failed; TEST remains closed.')
    return audits


def evaluate_test(model, record, device, root):
    prepared, tensors = prepare_conditions(record, ('test',), device)
    metrics = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        snapshot = condition_snapshot(model, record['config'], data['geometry'], condition)
        prediction = predict(snapshot, tensors[dataset]['test'], 128)
        part = data['subsets']['test']
        metrics[dataset] = evaluate_prediction(prediction, part['trials'], data['geometry'], part['sessions'])
        save_result(root / 'data' / dataset / 'test_prediction.joblib', prediction)
        print(json.dumps(dict(stage='test', dataset=dataset,
            **{key: metrics[dataset][key] for key in METRICS})), flush=True)
    record['test'] = dict(conditions=metrics,
        mean={key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS})
    record['evaluation_stage'] = 'test_finalized'


def analyze(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = checkpoint_path(args.output, args.group, args.forgetting)
    model, geometry, record = load_model(path, args.device)
    root, figures = path.parent, path.parent / 'figs'
    if record['stop_reason'] == 'running':
        raise RuntimeError('Training has not finished.')
    original = parameter_hash(model)
    if record['evaluation_stage'] != 'test_finalized':
        record['numerical_audit'] = audit_validation(model, record, args.device, root)
        evaluate_test(model, record, args.device, root)
        record['parameters'] = model.parameters_summary()
        save_result(path, record)
    prepared, _ = prepare_conditions(record, ('test',), 'cpu')
    summary = figures / 'summary'
    plot_history(record, summary)
    plot_observation_summary(model, record, geometry, summary)
    metric_rows, simulation_rows, distributions = [], [], {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        output, destination = figures / dataset, root / 'data' / dataset
        snapshot = condition_snapshot(model, record['config'], geometry, condition)
        prediction = joblib.load(destination / 'test_prediction.joblib')
        trials = data['subsets']['test']['trials']
        details = decision_details(snapshot, prediction, trials)
        save_result(destination / 'test_decision_details.joblib', details)
        plot_evidence(details, trials, geometry, float(snapshot.stop_boundary), output)
        plot_predictions(record['test']['conditions'][dataset], dataset, output)
        plot_stop_probabilities(prediction, trials, output)
        contrast = record['config']['model']['joint_contrast']['contrasts'][condition]
        metric_rows.append(dict(dataset=dataset, contrast=contrast, model='Path satisficing',
            **{key: record['test']['conditions'][dataset][key] for key in METRICS}))
        radius = record['config']['data']['yaya_reveal_radius']
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, radius)
        real = frame.fixation_seq.map(len).to_numpy()
        counts = {}
        for seed in args.seeds:
            file = destination / 'simulation' / f'stochastic_maxfix-{args.max_fixations}_seed-{seed}.joblib'
            state_file = file.with_name(f'state_maxfix-{args.max_fixations}_seed-{seed}.joblib')
            if state_file.exists() and file.exists():
                saved = joblib.load(state_file)
                if saved['parameters_sha256'] != original or saved['batch_size'] != args.batch_size:
                    raise ValueError(f'Existing simulation has different parameters or batch size: {state_file}')
                state, generated = saved['state'], joblib.load(file)
            else:
                generated, state = simulate_frame(frame, snapshot, geometry, seed=seed,
                    batch_size=args.batch_size, max_fixations=args.max_fixations)
                save_result(file, generated)
                save_result(state_file, dict(state=state, seed=seed, batch_size=args.batch_size,
                    parameters_sha256=original, max_fixations=args.max_fixations))
            np.testing.assert_array_equal(frame.trial_uid.to_numpy(), generated.trial_uid.to_numpy())
            counts[seed] = state.lengths
            simulation_rows.append(dict(dataset=dataset, contrast=contrast, seed=seed,
                **distribution_metrics(real, state.lengths, state.truncated)))
            print(json.dumps(dict(stage='simulation', **simulation_rows[-1])), flush=True)
        table = plot_counts(real, counts, output)
        table.to_csv(destination / 'fixation_count_distribution.csv', index=False)
        distributions[dataset] = table
    for previous_root, label in ((CONFIDENCE_OUTPUT, 'Path confidence'), (DDM_OUTPUT, 'F8-8 DDM')):
        previous = checkpoint_path(previous_root, args.group, args.forgetting)
        if not previous.exists():
            continue
        old = joblib.load(previous)
        for condition, dataset in enumerate(record['config']['model']['joint_contrast']['datasets']):
            if old['split'][dataset] != record['split'][dataset]:
                raise ValueError('Comparison requires identical trial splits.')
            contrast = record['config']['model']['joint_contrast']['contrasts'][condition]
            metric_rows.append(dict(dataset=dataset, contrast=contrast, model=label,
                **{key: old['test']['conditions'][dataset][key] for key in METRICS}))
    table = pd.DataFrame(metric_rows)
    table.to_csv(root / 'test_metrics.csv', index=False)
    pd.DataFrame(simulation_rows).to_csv(root / 'simulation_counts.csv', index=False)
    plot_accuracy_summary(table, summary)
    plot_count_summary(distributions, record['config']['model']['joint_contrast']['contrasts'], summary)
    if parameter_hash(model) != original:
        raise RuntimeError('Analysis modified model parameters.')
    status = dict(stage='complete', parameters_sha256=original, best_epoch=record['best_epoch'],
        epochs=record['epochs'], parameters=record['parameters'], simulation_seeds=args.seeds,
        max_fixations=args.max_fixations, figure_count=len(list(figures.rglob('*.png'))))
    (root / 'analysis_status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-forgetting', action='store_false', dest='forgetting', default=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1234, 1235, 1236])
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-fixations', type=int, default=30)
    analyze(parser.parse_args())


if __name__ == '__main__':
    main()
