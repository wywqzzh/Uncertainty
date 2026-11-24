"""Independent numerical audit, paired validation simulation and diagnostics."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, evaluate_prediction, predict, save_result, select_trials,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import plot_stop_probabilities
from scripts.descriptive.bayesian_dynamic_decision.unified_path.simulation_analysis import (
    distribution_metrics, parameter_hash, simulate_frame,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot import (
    METRICS, TITLES, plt, save, style, plot_predictions, plot_counts, plot_observation_summary,
    plot_accuracy_summary, plot_count_summary,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import (
    GROUPS, OUTPUT, checkpoint_path, condition_snapshot, load_fitted_model, numpy_decision, prepare_conditions,
)


def plot_history(record, output):
    history = record['history']
    valid = [row for row in history if 'validation' in row]
    epochs = [row['epoch'] for row in history]
    times = [row['epoch'] for row in valid]
    figure, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained')
    axes[0, 0].plot(epochs, [row['train_objective'] for row in history])
    axes[0, 0].set(ylabel='Loss', title='Training objective')
    for key, label in zip(('selection_score', 'fixation_nll_mean', 'stopping_time_nll_mean', 'choice_nll_mean'),
                          ('Total', 'Fixation', 'STOP', 'Choice')):
        axes[0, 1].plot(times, [row['validation'][key] for row in valid], label=label)
    axes[0, 1].set(ylabel='NLL', title='Validation loss')
    for key, title in zip(METRICS, TITLES):
        axes[0, 2].plot(times, [row['validation'][key] for row in valid], label=title)
    axes[0, 2].set(title='Validation accuracy', ylim=(0, 1))
    for key in ('entropy_weight', 'choice_temperature', 'stop_bias', 'policy_confirmation_weight',
                'path_confirmation_weight', 'confidence_weight'):
        if key in history[0]:
            axes[1, 0].plot(epochs, [row[key] for row in history], label=key.replace('_', ' '))
    axes[1, 0].set(title='Decision parameters')
    belief_keys = ['q_near', 'a_far', 'memory_retention']
    if 'peripheral_strength' in history[0]:
        belief_keys.append('peripheral_strength')
    for key in belief_keys:
        values = np.asarray([row[key] for row in history])
        if values.ndim == 2:
            for i, contrast in enumerate(record['config']['model']['joint_contrast']['contrasts']):
                label = key.replace('peripheral_strength', 'kappa').replace('_', ' ')
                axes[1, 1].plot(epochs, values[:, i], label=f'{label} {contrast}')
        else:
            axes[1, 1].plot(epochs, values, label=key.replace('_', ' '))
    axes[1, 1].set(title='Belief parameters', ylim=(0, 1.05))
    gammas = np.asarray([row['gamma'] for row in history])
    if gammas.ndim == 1:
        axes[1, 2].plot(epochs, gammas, label='Shared')
    else:
        for i, contrast in enumerate(record['config']['model']['joint_contrast']['contrasts']):
            axes[1, 2].plot(epochs, gammas[:, i], label=contrast)
    axes[1, 2].set(title='Observation decay', ylabel='Gamma')
    for axis in axes.flat:
        axis.set_xlabel('Epoch')
        axis.axvline(record['best_epoch'], color='gray', lw=.8, ls=':')
        if axis.get_legend_handles_labels()[0]:
            if axis is axes[1, 1] and 'peripheral_strength' in history[0]:
                axis.legend(frameon=False, fontsize=7, loc='lower left', ncol=2)
            else:
                axis.legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    save(figure, output/'1.1_training.png')


def plot_components(rows, contrasts, output, model):
    table = pd.DataFrame(rows)
    figure, axes = plt.subplots(1, len(contrasts), figsize=(3.4*len(contrasts), 3.8), layout='constrained', sharey=True)
    for axis, (dataset, data), contrast in zip(axes, table.groupby('dataset', sort=False), contrasts):
        for key, label, color, line in (
            ('bias_term', 'Bias', '#777777', ':'),
            ('policy_confirmation_term', 'Policy node certainty', '#0072b2', '-'),
            ('path_confirmation_term', 'Max path certainty', '#cc79a7', '-'),
            ('stop_logit', 'Total', '#222222', '--')):
            axis.plot(data.time, data[key], color=color, ls=line, label=label)
        axis.axhline(0., color='gray', lw=.8)
        axis.set(title=contrast, xlabel='Completed fixations')
    axes[0].set_ylabel('STOP logit contribution')
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    save(figure, output/'4.1_stop_components.png')


def analyze(args):
    torch.set_num_threads(1)
    path = getattr(args, 'checkpoint', None) or checkpoint_path(args.output or OUTPUT, args.group, True)
    model, geometry, record = load_fitted_model(path, args.device)
    assert record['stop_reason'] != 'running'
    original_hash = parameter_hash(model)
    output = path.parent/'validation'
    figures = output/'figs'
    summary = figures/'summary'
    summary.mkdir(parents=True, exist_ok=True)
    prepared, tensors = prepare_conditions(record, ('validation',), args.device)
    contrasts = record['config']['model']['joint_contrast']['contrasts']
    plot_history(record, summary)
    plot_observation_summary(model, record, geometry, summary)
    audits, metrics, simulations, diagnostics = [], [], [], []
    counts = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        snapshot = condition_snapshot(model, record['config'], geometry, condition)
        trials = data['subsets']['validation']['trials']
        prediction = predict(snapshot, tensors[dataset]['validation'], 128)
        evaluated = evaluate_prediction(prediction, trials, geometry, data['subsets']['validation']['sessions'])
        for key in ('selection_score', *METRICS):
            np.testing.assert_allclose(evaluated[key], record['validation']['conditions'][dataset][key], atol=3e-12, rtol=0)
        sample_count = min(8, len(trials.lengths))
        mask = np.arange(prediction.beliefs.shape[1])[None] <= trials.lengths[:sample_count, None]
        sample = prediction.beliefs[:sample_count][mask]
        previous = np.concatenate((np.zeros((sample_count, 1), dtype=int), trials.fixations[:sample_count]), axis=1)[mask]
        with torch.no_grad():
            states = torch.tensor(sample, device=args.device)
            logits = snapshot.fixation_head(snapshot.state_features(states, torch.tensor(previous, device=args.device)))
            values = snapshot.decision_values(states, logits)
        choice, stop = numpy_decision(snapshot, sample, logits.cpu().numpy())
        errors = [float(np.abs(choice-values['choice_probability'].cpu().numpy()).max()),
                  float(np.abs(stop-values['stop_score'].sigmoid().cpu().numpy()).max())]
        if max(errors) > 3e-12:
            raise AssertionError(f'Numerical audit failed for {dataset}: {errors}')
        audits.append(dict(dataset=dataset, states=len(sample), choice_error=errors[0], stop_error=errors[1]))
        save_result(output/dataset/'prediction.joblib', prediction)
        metrics.append(dict(dataset=dataset, contrast=contrasts[condition], **{k:v for k,v in evaluated.items() if np.isscalar(v)}))
        plot_predictions(evaluated, dataset, figures/dataset, subset='Validation')
        plot_stop_probabilities(prediction, trials, figures/dataset)
        steps = np.arange(prediction.beliefs.shape[1])[None]
        active = steps <= trials.lengths[:, None]
        policy_confirmation_term = np.zeros(active.shape)
        path_confirmation_term = np.zeros(active.shape)
        with torch.no_grad():
            states = torch.tensor(prediction.beliefs[active], device=args.device)
            previous = np.concatenate((np.zeros((len(trials.lengths), 1), dtype=int), trials.fixations), axis=1)[active]
            logits = snapshot.fixation_head(snapshot.state_features(states, previous))
            decision = snapshot.decision_values(states, logits)
            policy_confirmation_term[active] = decision['policy_confirmation_term'].cpu().numpy()
            path_confirmation_term[active] = decision['path_confirmation_term'].cpu().numpy()
        logit = prediction.stop_log_probabilities[..., 1]-prediction.stop_log_probabilities[..., 0]
        bias_term = float(model.stop_bias)
        np.testing.assert_allclose(logit[active],
            (bias_term+policy_confirmation_term+path_confirmation_term)[active], atol=3e-12, rtol=0)
        for time in range(min(21, int(trials.lengths.max())+1)):
            selected = trials.lengths >= time
            if not selected.any():
                continue
            diagnostics.append(dict(dataset=dataset, time=time, trials=int(selected.sum()),
                observed_stop=float((trials.lengths[selected] == time).mean()),
                predicted_stop=float(prediction.stop_probabilities[selected,time,1].mean()),
                bias_term=bias_term,
                policy_confirmation_term=float(policy_confirmation_term[selected,time].mean()),
                path_confirmation_term=float(path_confirmation_term[selected,time].mean()),
                stop_logit=float(logit[selected,time].mean())))
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, record['config']['data']['yaya_reveal_radius'])
        frame = frame[frame.trial_uid.isin(record['split'][dataset]['validation'])].copy()
        np.testing.assert_array_equal(frame.trial_uid, trials.trial_ids)
        real = frame.fixation_seq.map(len).to_numpy()
        repeated = {}
        for seed in (1234,1235,1236):
            folder = output/'simulation'/dataset
            generated_path = folder/f'stochastic_seed-{seed}.joblib'
            state_path = folder/f'state_seed-{seed}.joblib'
            if state_path.exists():
                saved = joblib.load(state_path)
                assert saved['parameters_sha256'] == original_hash
                generated, state = joblib.load(generated_path), saved['state']
            else:
                generated, state = simulate_frame(frame, snapshot, geometry, seed=seed, batch_size=256, max_fixations=30)
                save_result(generated_path, generated)
                save_result(state_path, dict(state=state, parameters_sha256=original_hash, subset='validation',
                    seed=seed, batch_size=256, max_fixations=30))
            np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
            simulations.append(dict(dataset=dataset, contrast=contrasts[condition], seed=seed,
                **distribution_metrics(real, state.lengths, state.truncated)))
            repeated[seed] = state.lengths
        counts[dataset] = plot_counts(real, repeated, figures/dataset)
        counts[dataset].to_csv(output/dataset/'fixation_count_distribution.csv', index=False)
        print(json.dumps(dict(variant=record['variant'], dataset=dataset, audit_error=max(errors), stage='analyzed')), flush=True)
    table = pd.DataFrame(metrics)
    table.to_csv(output/'metrics.csv', index=False)
    pd.DataFrame(simulations).to_csv(output/'simulation_counts.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output/'stop_by_time.csv', index=False)
    (output/'numerical_audit.json').write_text(json.dumps(audits, indent=2)+'\n')
    plot_accuracy_summary(table, summary, subset='validation')
    plot_count_summary(counts, contrasts, summary)
    plot_components(diagnostics, contrasts, summary, model)
    assert parameter_hash(model) == original_hash
    status = dict(stage='complete', group=args.group, test_evaluated=False, epochs=record['epochs'], best_epoch=record['best_epoch'],
        parameter_count=record['parameter_count'], parameters=model.parameters_summary(), validation=record['validation']['mean'],
        simulation_seeds=[1234,1235,1236], max_fixations=30, figures=len(list(figures.rglob('*.png'))),
        note='Simulation band is the three-seed range, not a confidence interval.')
    (output/'status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path, help='Result root containing <group>/forgetting.')
    parser.add_argument('--checkpoint', type=Path, help='Explicit retained checkpoint to analyze.')
    parser.add_argument('--device', default='cuda')
    analyze(parser.parse_args())


if __name__ == '__main__':
    main()
