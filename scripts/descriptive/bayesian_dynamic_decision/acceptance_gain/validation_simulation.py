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

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, save_result, select_trials
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import load_model, condition_snapshot
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.analyze import simulate_frame, distribution_metrics, parameter_hash
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import (
    plt, COLORS, METRICS, TITLES, save, style, model_label,
)


def run(checkpoints, output, device):
    torch.set_num_threads(1)
    models = [load_model(path, device) for path in checkpoints]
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
        for (model, geometry, record), color in zip(models, (COLORS[3], COLORS[2], COLORS[1])):
            label = model_label(record)
            hashes[label] = parameter_hash(model)
            snapshot = condition_snapshot(model, record['config'], geometry, condition)
            repetitions = []
            for seed in (1234, 1235, 1236):
                generated, state = simulate_frame(frame, snapshot, geometry, seed=seed, batch_size=256, max_fixations=30)
                np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
                destination = output / 'simulation' / label.lower() / dataset
                save_result(destination / f'stochastic_seed-{seed}.joblib', generated)
                save_result(destination / f'state_seed-{seed}.joblib', dict(state=state, parameters_sha256=hashes[label],
                    subset='validation', seed=seed, batch_size=256, max_fixations=30))
                metrics.append(dict(model=label, dataset=dataset, contrast=contrast, seed=seed,
                    epochs=record['epochs'], best_epoch=record['best_epoch'],
                    **distribution_metrics(real, state.lengths, state.truncated)))
                repetitions.append(np.bincount(state.lengths, minlength=size) / len(real))
            repeated = np.stack(repetitions)
            axis.plot(x, repeated.mean(0), '--', color=color,
                      label=f"{label} ({record['epochs']} epochs)")
            axis.fill_between(x, repeated.min(0), repeated.max(0), color=color, alpha=.12)
            distribution.extend(dict(model=label, dataset=dataset, contrast=contrast, fixations=int(t),
                real=float(p), simulated=float(q), seed_min=float(lo), seed_max=float(hi))
                for t, p, q, lo, hi in zip(x, observed, repeated.mean(0), repeated.min(0), repeated.max(0)))
            assert parameter_hash(model) == hashes[label]
            print(json.dumps(dict(stage='validation_simulation', model=label, dataset=dataset,
                                 trials=len(frame), seeds=3)), flush=True)
        axis.set(title=contrast, xlabel='Fixation count', xlim=(0, size - 1))
    axes[0].set_ylabel('Proportion')
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    figures = output / 'figs' / 'summary'
    save(figure, figures / '3.1_validation_fixation_counts.png')
    pd.DataFrame(metrics).to_csv(output / 'simulation_counts.csv', index=False)
    pd.DataFrame(distribution).to_csv(output / 'simulation_distribution.csv', index=False)

    figure, axes = plt.subplots(1, 5, figsize=(18, 3.8), layout='constrained')
    for (_, _, record), color in zip(models, (COLORS[3], COLORS[2], COLORS[1])):
        for axis, key, title in zip(axes, (*METRICS, 'stopping_time_nll_mean'), (*TITLES, 'STOP NLL')):
            axis.plot(range(5), [record['validation']['conditions'][d][key] for d in datasets],
                      'o-', ms=4, color=color,
                      label=f"{model_label(record)} ({record['epochs']} epochs)")
            axis.set(title=title, xlabel='Contrast')
            axis.set_xticks(range(5), contrasts, rotation=30)
    style(axes[:4], probability=True)
    style(axes[4:])
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    save(figure, figures / '1.4_three_readouts_validation.png')
    (output / 'simulation_status.json').write_text(json.dumps(dict(stage='complete', subset='validation',
        test_evaluated=False, parameter_hashes=hashes, seed_repetitions=3, max_fixations=30,
        note='Seeds repeat the same tasks; shading is seed range, not independent-trial uncertainty.'), indent=2) + '\n')
    status_path = output / 'status.json'
    if status_path.exists():
        status = json.loads(status_path.read_text())
        status.update(simulation_generated=True, simulation_subset='validation')
        status_path.write_text(json.dumps(status, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs=3, required=True, help='Original, progress, confirmation, in order.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.checkpoints, args.output, args.device)


if __name__ == '__main__':
    main()
