"""Audit acceptance-plus-gain STOP, evaluate once, simulate and draw figures."""

import argparse
from dataclasses import fields
import hashlib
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
from scipy.stats import wasserstein_distance
import torch

from uncertainty.bayesian_dynamic_decision.simulation import BatchSimulation, simulate_batch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, evaluate_prediction, predict, save_result, select_trials,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import plot_stop_probabilities
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    GROUPS, METRICS, OUTPUT, checkpoint_path, condition_snapshot, load_model, prepare_conditions,
)
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import (
    plot_accuracy_summary, plot_count_summary, plot_counts, plot_component_summary, plot_component_trials,
    plot_history, plot_observation_summary, plot_predictions, plot_validation_comparison,
)


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()

def simulate_frame(frame, model, geometry, *, seed, batch_size, max_fixations):
    device = next(model.parameters()).device
    values = torch.tensor(np.stack(frame.node_values), dtype=torch.long, device=device) - 1
    parts = []
    for start in range(0, len(frame), batch_size):
        parts.append(simulate_batch(model, values[start:start + batch_size],
                                    seed=seed + start, max_fixations=max_fixations))
    joined = {}
    for field in fields(BatchSimulation):
        joined[field.name] = np.concatenate([getattr(part, field.name) for part in parts])
    state = BatchSimulation(**joined)
    generated = frame.copy(deep=True)
    generated['fixation_seq'] = [tuple(row[:length]) for row, length in zip(state.fixations, state.lengths)]
    generated['chosen_path'] = [tuple(geometry.paths[index]) for index in state.choices]
    rewards = np.stack(frame.node_values)[:, geometry.paths - 1].sum(-1)
    generated['chosen_path_value'] = rewards[np.arange(len(frame)), state.choices]
    generated['optimal_path_value'] = rewards.max(-1)
    generated['optimal_path'] = [tuple(geometry.paths[index]) for index in rewards.argmax(-1)]
    generated['is_optimal'] = generated.chosen_path_value == generated.optimal_path_value
    generated['choice_valid'] = True
    if 'trial_error' in generated:
        generated['trial_error'] = 0
    return generated, state

def distribution_metrics(real, simulation, truncated):
    size = max(int(real.max()), int(simulation.max())) + 1
    p = np.bincount(real, minlength=size) / len(real)
    q = np.bincount(simulation, minlength=size) / len(simulation)
    return dict(real_mean=float(real.mean()), simulated_mean=float(simulation.mean()),
                real_sd=float(real.std()), simulated_sd=float(simulation.std()),
                real_tail_ge10=float((real >= 10).mean()), simulated_tail_ge10=float((simulation >= 10).mean()),
                truncation_fraction=float(truncated.mean()), wasserstein=float(wasserstein_distance(real, simulation)),
                total_variation=float(np.abs(p - q).sum() / 2), trials=len(real))

@torch.no_grad()
def numpy_planning(model, states, previous):
    """Independent NumPy enumeration: conditional path utility for all 84 cases."""
    paths = model.path_rewards.path_nodes.cpu().numpy()
    threshold = float(model.reward_threshold)
    values = np.arange(1, 7)
    rewards = values[:, None, None] + values[None, :, None] + values[None, None, :]
    smoothing = float(model.reward_smoothing)
    utility = expit((rewards-threshold) / smoothing)
    own = states[:, paths]
    q = np.einsum('npa,npb,npc,abc->np', own[:, :, 0], own[:, :, 1], own[:, :, 2], utility, optimize=True)
    complement = np.einsum('npa,npb,npc,abc->np', own[:, :, 0], own[:, :, 1], own[:, :, 2],
                           expit((threshold-rewards) / smoothing), optimize=True)
    retention = getattr(model.belief, 'memory_retention', None)
    rate = 1. if retention is None else float(retention)
    before = rate*states + (1.-rate)*model.belief.prior.cpu().numpy()
    near = float(model.belief.q_near)
    kernel = near*np.eye(6) + (1.-near)*model.belief.confusion.cpu().numpy()
    mass = before[:, :, None, :] * kernel
    probability = mass.sum(-1)
    posterior = mass / np.where(probability == 0, 1., probability)[..., None]
    own = before[:, paths]
    prior_q = np.einsum('npa,npb,npc,abc->np', own[:, :, 0], own[:, :, 1], own[:, :, 2], utility, optimize=True)
    conditional = []
    for first, second in ((1, 2), (0, 2), (0, 1)):
        conditional.append(np.einsum('npb,npc,abc->npa', own[:, :, first], own[:, :, second], utility, optimize=True))
    gains = []
    for node in range(14):
        after = np.broadcast_to(prior_q[:, None], (len(states), 6, 8)).copy()
        for path, slot in np.argwhere(paths == node):
            after[:, :, path] = np.einsum('nov,nv->no', posterior[:, node], conditional[slot][:, path])
        gains.append((probability[:, node] * after.max(-1)).sum(-1) - q.max(-1))
    gains = np.stack(gains, -1)
    entropy = -(states*np.log(np.maximum(states, np.finfo(float).tiny))).sum(-1) / np.log(6.)
    features = np.concatenate((states @ values, entropy, np.eye(15)[previous]), -1)
    fixation = features @ model.fixation_head.weight.cpu().numpy().T + model.fixation_head.bias.cpu().numpy()
    gain = (softmax(fixation, axis=-1)*gains).sum(-1)
    evidence = np.log(q)-np.log(complement)
    logits = evidence / float(model.choice_temperature)
    pmf = None
    if model.choice_mode == 'mean_entropy':
        own = states[:, paths]
        mass = np.einsum('npa,npb,npc->npabc', own[:, :, 0], own[:, :, 1], own[:, :, 2])
        pmf = mass.reshape(len(states), 8, 216) @ np.eye(16)[rewards.ravel() - 3]
        mean = pmf @ np.arange(3, 19)
        uncertainty = -(pmf * np.log(np.maximum(pmf, np.finfo(float).tiny))).sum(-1) / np.log(16.)
        logits = (mean - float(model.choice_weight) * uncertainty) / float(model.choice_temperature)
    choice = softmax(logits, axis=-1)
    result = dict(good_probability=q, path_evidence=evidence, node_gain=gains, exploration_gain=gain,
                  conditional_choice=choice)
    if pmf is not None:
        result['reward_distribution'] = pmf
    return result


@torch.no_grad()
def numpy_values(model, states, previous):
    """Independent planning and scalar STOP calculation, without Torch readout."""
    values = numpy_planning(model, states, previous)
    gain = -float(model.gain_weight)*values['exploration_gain']
    bias = np.full(len(states), float(model.stop_bias))
    acceptance = float(model.acceptance_weight)*values['path_evidence'].max(-1)
    values['acceptance_term'] = acceptance
    score = bias + acceptance + gain
    entropy = -(states*np.log(np.maximum(states, np.finfo(float).tiny))).sum(-1) / np.log(6.)
    values['confirmation'] = 1. - entropy.min(-1)
    values['confirmation_term'] = float(model.confirmation_weight)*(values['confirmation']-model.confirmation_center)
    score = score + values['confirmation_term']
    stop = expit(score)
    return dict(values, gain_term=gain, bias_term=bias, stop_score=score,
                commitment_probability=stop[:, None]*values['conditional_choice'], stop_probability=stop)


@torch.no_grad()
def decision_details(model, prediction, trials, batch_size=512):
    active = np.arange(prediction.beliefs.shape[1])[None] <= trials.lengths[:, None]
    states = prediction.beliefs[active]
    previous = np.concatenate((np.zeros((trials.trial_count, 1), dtype=int), trials.fixations), axis=1)[active]
    chunks = []
    for start in range(0, len(states), batch_size):
        part = slice(start, start + batch_size)
        chunks.append(numpy_values(model, states[part], previous[part]))
    details = {}
    for name in chunks[0]:
        value = np.concatenate([part[name] for part in chunks])
        details[name] = np.full((*active.shape, *value.shape[1:]), np.nan)
        details[name][active] = value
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
        stop = details['stop_probability'][active]
        terminal = details['conditional_choice'][np.arange(trials.trial_count), trials.lengths]
        errors = [float(np.max(np.abs(getattr(first, name)-getattr(second, name))))
                  for name in ('fixation_probabilities', 'stop_probabilities', 'choice_probabilities', 'beliefs')]
        errors += [float(np.max(np.abs(stop-first.stop_probabilities[..., 1][active]))),
                   float(np.max(np.abs(details['commitment_probability'][active].sum(-1)-stop))),
                   float(np.max(np.abs(terminal-first.choice_probabilities))),
                   float(np.max(np.abs(first.beliefs.sum(-1)-1.)))]
        normalized = all(np.max(np.abs(getattr(first, name).sum(-1)-1.)) < 1e-12
                         for name in ('fixation_probabilities', 'stop_probabilities', 'choice_probabilities'))
        audits[dataset] = dict(passed=bool(np.isfinite(errors).all() and max(errors)<1e-10 and normalized),
                               max_probability_error=max(errors))
        print(json.dumps(dict(stage='validation_audit', dataset=dataset, **audits[dataset])), flush=True)
    (root/'validation_audit.json').write_text(json.dumps(audits, indent=2)+'\n')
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
        save_result(root/'data'/dataset/'test_prediction.joblib', prediction)
        print(json.dumps(dict(stage='test', dataset=dataset,
            **{key: metrics[dataset][key] for key in METRICS})), flush=True)
    record['test'] = dict(conditions=metrics,
        mean={key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS})
    record['evaluation_stage'] = 'test_finalized'


def diagnose_validation(args):
    """Inspect an early STOP checkpoint without opening TEST or simulating."""
    torch.set_num_threads(1)
    path = checkpoint_path(args.output, args.group, args.forgetting)
    model, geometry, record = load_model(path, args.device)
    output = path.parent/'validation'
    output.mkdir(exist_ok=True)
    original = parameter_hash(model)
    audit_validation(model, record, args.device, output)
    prepared, tensors = prepare_conditions(record, ('validation',), args.device)
    figures = output/'figs'
    plot_history(record, figures/'summary')
    plot_observation_summary(model, record, geometry, figures/'summary')
    rows, components = [], {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        snapshot = condition_snapshot(model, record['config'], geometry, condition)
        trials = data['subsets']['validation']['trials']
        prediction = predict(snapshot, tensors[dataset]['validation'], 128)
        details = decision_details(snapshot, prediction, trials)
        save_result(output/dataset/'prediction.joblib', prediction)
        save_result(output/dataset/'decision_details.joblib', details)
        metrics = record['validation']['conditions'][dataset]
        confusion = np.asarray(metrics['stop_confusion'])
        terminal = details['stop_probability'][np.arange(trials.trial_count), trials.lengths]
        active = np.arange(prediction.beliefs.shape[1])[None] <= trials.lengths[:, None]
        rows.append(dict(dataset=dataset, states=int(active.sum()), trials=trials.trial_count,
            contrast=record['config']['model']['joint_contrast']['contrasts'][condition],
            **{key: metrics[key] for key in METRICS},
            always_continue_accuracy=float(confusion[0].sum()/confusion.sum()),
            predicted_stop_count=int((details['stop_probability'][active] > .5).sum()),
            terminal_probability_mean=float(terminal.mean()), terminal_probability_max=float(terminal.max())))
        plot_component_trials(details, trials, figures/dataset)
        plot_predictions(metrics, dataset, figures/dataset, subset='Validation')
        plot_stop_probabilities(prediction, trials, figures/dataset)
        components[dataset] = details, trials
    contrasts = record['config']['model']['joint_contrast']['contrasts']
    plot_component_summary(components, contrasts, figures/'summary')
    plot_accuracy_summary(pd.DataFrame(rows), figures/'summary', subset='validation')
    if args.compare_with is not None:
        baseline = joblib.load(args.compare_with)
        baseline_hazard = args.compare_with.parent/'validation/figs/summary/stop_components.csv'
        plot_validation_comparison(record, baseline, baseline_hazard, figures/'summary')
    pd.DataFrame(rows).to_csv(output/'metrics.csv', index=False)
    if parameter_hash(model) != original:
        raise RuntimeError('Diagnostics modified model parameters.')
    status = dict(stage='validation_only', epochs=record['epochs'], best_epoch=record['best_epoch'],
        parameters=model.parameters_summary(), mean=record['validation']['mean'], conditions=rows,
        test_evaluated=False, simulation_generated=False)
    (output/'status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status), flush=True)


def analyze(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = checkpoint_path(args.output, args.group, args.forgetting)
    model, geometry, record = load_model(path, args.device)
    root, figures = path.parent, path.parent/'figs'
    if record['stop_reason'] == 'running':
        raise RuntimeError('Training has not finished.')
    original = parameter_hash(model)
    if record['evaluation_stage'] != 'test_finalized':
        record['numerical_audit'] = audit_validation(model, record, args.device, root)
        evaluate_test(model, record, args.device, root)
        record['parameters'] = model.parameters_summary()
        save_result(path, record)
    prepared, _ = prepare_conditions(record, ('test',), 'cpu')
    summary = figures/'summary'
    plot_history(record, summary)
    plot_observation_summary(model, record, geometry, summary)
    metric_rows, simulation_rows, distributions, gain_data = [], [], {}, {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        output, destination = figures/dataset, root/'data'/dataset
        snapshot = condition_snapshot(model, record['config'], geometry, condition)
        prediction = joblib.load(destination/'test_prediction.joblib')
        trials = data['subsets']['test']['trials']
        details = decision_details(snapshot, prediction, trials)
        save_result(destination/'test_decision_details.joblib', details)
        plot_component_trials(details, trials, output)
        plot_predictions(record['test']['conditions'][dataset], dataset, output)
        plot_stop_probabilities(prediction, trials, output)
        contrast = record['config']['model']['joint_contrast']['contrasts'][condition]
        metric_rows.append(dict(dataset=dataset, contrast=contrast, model='Acceptance + gain',
            **{key: record['test']['conditions'][dataset][key] for key in METRICS}))
        radius = record['config']['data']['yaya_reveal_radius']
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, radius)
        real = frame.fixation_seq.map(len).to_numpy()
        counts = {}
        for seed in args.seeds:
            file = destination/'simulation'/f'stochastic_maxfix-{args.max_fixations}_seed-{seed}.joblib'
            state_file = file.with_name(f'state_maxfix-{args.max_fixations}_seed-{seed}.joblib')
            if state_file.exists() and file.exists():
                saved = joblib.load(state_file)
                if saved['parameters_sha256'] != original or saved['batch_size'] != args.batch_size:
                    raise ValueError(f'Existing simulation parameters or batch size differ: {state_file}')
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
        table.to_csv(destination/'fixation_count_distribution.csv', index=False)
        distributions[dataset] = table
        gain_data[dataset] = details, trials
    table = pd.DataFrame(metric_rows)
    table.to_csv(root/'test_metrics.csv', index=False)
    pd.DataFrame(simulation_rows).to_csv(root/'simulation_counts.csv', index=False)
    plot_accuracy_summary(table, summary)
    contrasts = record['config']['model']['joint_contrast']['contrasts']
    plot_count_summary(distributions, contrasts, summary)
    plot_component_summary(gain_data, contrasts, summary)
    if parameter_hash(model) != original:
        raise RuntimeError('Analysis modified model parameters.')
    protection = root/'protected_results.json'
    if protection.exists():
        changed = [name for name, digest in json.loads(protection.read_text()).items()
                   if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest]
        if changed:
            raise RuntimeError(f'Protected old inputs/results changed: {changed}')
    status = dict(stage='complete', parameters_sha256=original, best_epoch=record['best_epoch'],
        epochs=record['epochs'], parameters=record['parameters'], simulation_seeds=args.seeds,
        max_fixations=args.max_fixations, figure_count=len(list(figures.rglob('*.png'))))
    (root/'analysis_status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.set_defaults(forgetting=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[1234, 1235, 1236])
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-fixations', type=int, default=30)
    parser.add_argument('--validation-only', action='store_true', help='Draw early diagnostics; do not open TEST or simulate.')
    parser.add_argument('--compare-with', type=Path, help='Saved reference checkpoint for validation comparison figures.')
    args = parser.parse_args()
    if args.validation_only:
        diagnose_validation(args)
    else:
        analyze(args)


if __name__ == '__main__':
    main()
