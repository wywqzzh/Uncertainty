"""Compare frozen candidates on paired VALIDATION tasks without opening TEST."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, save_result, select_trials
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import load_model, condition_snapshot
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze import simulate_frame, distribution_metrics, parameter_hash
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import (
    plt, COLORS, CHOICE_COLORS, METRICS, TITLES, save, style, model_label,
)


def legend_label(record):
    label = model_label(record).replace(' + shared delta', '')
    return f"{label} ({record['epochs']} epochs)"


def run(checkpoints, output, device, labels=None):
    torch.set_num_threads(1)
    models = [load_model(path, device) for path in checkpoints]
    if labels is not None:
        if len(labels) != len(models):
            raise ValueError('Provide one label for each checkpoint.')
        for (_, _, record), label in zip(models, labels):
            record['experiment_label'] = label
    labels = [model_label(record) for _, _, record in models]
    if len(set(labels)) != len(labels):
        raise ValueError('Comparison models must have distinct experiment labels.')
    defaults = plt.get_cmap('tab10').colors
    colors = [CHOICE_COLORS.get(label, defaults[i % len(defaults)]) for i, label in enumerate(labels)]
    reference = models[0][2]
    datasets = reference['config']['model']['joint_contrast']['datasets']
    contrasts = reference['config']['model']['joint_contrast']['contrasts']
    for _, _, record in models:
        assert record['split'] == reference['split']
        assert record['stop_reason'] != 'running'
    figure, axes = plt.subplots(1, len(datasets), figsize=(17, 3.8), layout='constrained', sharey=True)
    metrics, distribution, hashes = [], [], {}
    for condition, (dataset, contrast, axis) in enumerate(zip(datasets, contrasts, axes)):
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset,
                              reference['config']['data']['yaya_reveal_radius'])
        frame = frame[frame.trial_uid.isin(reference['split'][dataset]['validation'])].copy()
        assert set(frame.trial_uid) == set(reference['split'][dataset]['validation'])
        real = frame.fixation_seq.map(len).to_numpy()
        size = max(31, int(real.max()) + 1)
        x = np.arange(size)
        observed = np.bincount(real, minlength=size) / len(real)
        axis.plot(x, observed, 'o-', color='#222222', ms=3, label='Observed')
        for checkpoint, (model, geometry, record), color in zip(checkpoints, models, colors):
            label = model_label(record)
            hashes[label] = parameter_hash(model)
            snapshot = condition_snapshot(model, record['config'], geometry, condition)
            repetitions = []
            for seed in (1234, 1235, 1236):
                destination = checkpoint.parent / 'validation' / 'simulation' / dataset
                generated_path = destination / f'stochastic_seed-{seed}.joblib'
                state_path = destination / f'state_seed-{seed}.joblib'
                if generated_path.exists() and state_path.exists():
                    saved = joblib.load(state_path)
                    if saved['parameters_sha256'] != hashes[label] or saved['batch_size'] != 256:
                        raise ValueError(f'Simulation does not match checkpoint: {state_path}')
                    generated, state = joblib.load(generated_path), saved['state']
                else:
                    generated, state = simulate_frame(frame, snapshot, geometry, seed=seed,
                                                     batch_size=256, max_fixations=30)
                    save_result(generated_path, generated)
                    save_result(state_path, dict(state=state, parameters_sha256=hashes[label],
                        subset='validation', seed=seed, batch_size=256, max_fixations=30))
                np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
                metrics.append(dict(model=label, dataset=dataset, contrast=contrast, seed=seed,
                    epochs=record['epochs'], best_epoch=record['best_epoch'],
                    **distribution_metrics(real, state.lengths, state.truncated)))
                repetitions.append(np.bincount(state.lengths, minlength=size) / len(real))
            repeated = np.stack(repetitions)
            axis.plot(x, repeated.mean(0), '--', color=color,
                      label=legend_label(record))
            axis.fill_between(x, repeated.min(0), repeated.max(0), color=color, alpha=.12)
            distribution.extend(dict(model=label, dataset=dataset, contrast=contrast, fixations=int(t),
                real=float(p), simulated=float(q), seed_min=float(lo), seed_max=float(hi))
                for t, p, q, lo, hi in zip(x, observed, repeated.mean(0), repeated.min(0), repeated.max(0)))
            assert parameter_hash(model) == hashes[label]
            print(json.dumps(dict(stage='validation_simulation', model=label, dataset=dataset,
                                 trials=len(frame), seeds=3)), flush=True)
        axis.set(title='Unmasked' if contrast == 'reference' else contrast,
                 xlabel='Fixation count', xlim=(0, size - 1))
    axes[0].set_ylabel('Proportion')
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    figures = output / 'figs' / 'summary'
    save(figure, figures / '3.1_validation_fixation_counts.png')
    pd.DataFrame(metrics).to_csv(output / 'simulation_counts.csv', index=False)
    pd.DataFrame(distribution).to_csv(output / 'simulation_distribution.csv', index=False)

    figure, axes = plt.subplots(1, 5, figsize=(18, 3.8), layout='constrained')
    for (_, _, record), color in zip(models, colors):
        for axis, key, title in zip(axes, (*METRICS, 'stopping_time_nll_mean'), (*TITLES, 'STOP NLL')):
            axis.plot(range(5), [record['validation']['conditions'][d][key] for d in datasets],
                      'o-', ms=4, color=color,
                      label=legend_label(record))
            axis.set(title=title, xlabel='Contrast')
            axis.set_xticks(range(5), ['Unmasked' if c == 'reference' else c for c in contrasts], rotation=30)
    style(axes[:4], probability=True)
    style(axes[4:])
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    save(figure, figures / '1.4_three_readouts_validation.png')
    parameter_rows, score_rows, budget_rows = [], [], []
    figure, axes = plt.subplots(1, len(models), figsize=(6*len(models), 4),
                                layout='constrained', squeeze=False)
    rewards = np.linspace(3, 18, 501)
    for (model, geometry, record), axis in zip(models, axes.flat):
        label = model_label(record)
        parameters = model.parameters_summary()
        delta = parameters['reward_smoothing']
        shared = np.ndim(parameters['reward_threshold']) == 0
        criteria = np.broadcast_to(parameters['reward_threshold'], len(datasets))
        for dataset, contrast, criterion, color in zip(datasets, contrasts, criteria, COLORS):
            parameter_rows.append(dict(model=label, dataset=dataset, contrast=contrast,
                threshold=float(criterion), delta=delta, **{key: value for key, value in parameters.items()
                    if key not in ('reward_threshold', 'reward_smoothing', 'gamma')}))
            score_rows.append(dict(model=label, dataset=dataset, contrast=contrast,
                parameters=record['parameter_count'], epochs=record['epochs'], best_epoch=record['best_epoch'],
                **{key: value for key, value in record['validation']['conditions'][dataset].items()
                   if np.isscalar(value)}))
            if not shared or contrast == contrasts[0]:
                curve_label = 'Unmasked' if contrast == 'reference' else f'c={contrast}'
                if shared:
                    curve_label = 'All conditions'
                axis.plot(rewards, expit((rewards-criterion)/delta), color=color, label=curve_label)
        axis.set(title=label, xlabel='Path reward', ylabel='Acceptance', xlim=(3, 18), ylim=(0, 1.05))
        axis.set_xticks([3, 6, 9, 12, 15, 18])
        axis.legend(frameon=False, fontsize=8, loc='lower right')
        budget_rows.append(dict(model=label, point='selected', epoch=record['best_epoch'],
                                **record['validation']['mean']))
        for row in record['history']:
            if row['epoch'] == 500 and 'validation' in row:
                budget_rows.append(dict(model=label, point='epoch_500', epoch=500, **row['validation']))
    style(axes)
    save(figure, figures / '2.1_reward_criteria.png')
    pd.DataFrame(parameter_rows).to_csv(output / 'fitted_parameters.csv', index=False)
    pd.DataFrame(score_rows).to_csv(output / 'validation_metrics.csv', index=False)
    pd.DataFrame(budget_rows).to_csv(output / 'budget_comparison.csv', index=False)
    (output / 'simulation_status.json').write_text(json.dumps(dict(stage='complete', subset='validation',
        test_evaluated=False, parameter_hashes=hashes, seed_repetitions=3, max_fixations=30,
        note='Seeds repeat the same tasks; shading is seed range, not independent-trial uncertainty.'), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True, help='Frozen candidates with distinct labels.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--labels', nargs='+', help='Optional comparison labels; checkpoints remain unchanged.')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.checkpoints, args.output, args.device, args.labels)


if __name__ == '__main__':
    main()
