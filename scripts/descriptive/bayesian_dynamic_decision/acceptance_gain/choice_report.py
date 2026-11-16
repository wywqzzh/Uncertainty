"""Validation-only choice comparison against the retained acceptance model and GRU."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.common import (
    CHOICE_OUTPUT, CHOICE_LABELS, CONDITION_OUTPUT, checkpoint_path, prepare_conditions,
)
from scripts.descriptive.bayesian_dynamic_decision.acceptance_gain.plot import CHOICE_COLORS, save, style


def paired_interval(differences, rng, repetitions=2000):
    """Equal-condition paired trial bootstrap for a frozen validation comparison."""
    draws = np.zeros(repetitions)
    for difference in differences:
        for start in range(0, repetitions, 100):
            size = min(100, repetitions - start)
            indices = rng.integers(len(difference), size=(size, len(difference)))
            draws[start:start+size] += difference[indices].mean(1) / len(differences)
    return np.quantile(draws, [.025, .975])


def simulated_choice(candidates, prepared, tensors, destination, colors, contrasts):
    """Reward quality in closed loop; distinct from predicting observed choices."""
    rows = []
    for dataset, data in prepared.items():
        trials = data['subsets']['validation']['trials']
        rewards = trials.node_values[:, data['geometry'].paths - 1].sum(-1)
        chosen = rewards[np.arange(trials.trial_count), tensors[dataset]['validation'].choices.numpy()]
        rows.append(dict(model='Observed', dataset=dataset, seed=0,
            optimal_probability=float((chosen == rewards.max(-1)).mean()), mean_reward=float(chosen.mean())))
        for label, checkpoint in candidates.items():
            for seed in (1234, 1235, 1236):
                frame = joblib.load(checkpoint.parent/'validation/simulation'/dataset/f'stochastic_seed-{seed}.joblib')
                np.testing.assert_array_equal(frame.trial_uid, trials.trial_ids)
                rows.append(dict(model=label, dataset=dataset, seed=seed,
                    optimal_probability=float(frame.is_optimal.mean()), mean_reward=float(frame.chosen_path_value.mean())))
    table = pd.DataFrame(rows)
    table.to_csv(destination/'simulated_choice_quality.csv', index=False)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for label in ('Observed', *candidates):
        parts = table[table.model == label].groupby('dataset').mean(numeric_only=True).loc[list(prepared)]
        for axis, key, title in zip(axes, ('optimal_probability', 'mean_reward'),
                                    ('Optimal-path choice', 'Chosen path reward')):
            axis.plot(range(5), parts[key], 'o-' if label == 'Observed' else 'o--', ms=4,
                      color='#222222' if label == 'Observed' else colors[label], label=label)
            axis.set(title=title, xlabel='Contrast')
            axis.set_xticks(range(5), contrasts)
    axes[0].set_ylabel('Proportion')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_ylabel('Reward')
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    style(axes)
    save(figure, destination/'figs/summary/3.2_simulated_choice_quality.png')


def report(output):
    torch.set_num_threads(1)
    candidates = {'Original acceptance': checkpoint_path(CONDITION_OUTPUT, 'xixi_bhv', True)}
    candidates.update({label: checkpoint_path(output/mode, 'xixi_bhv', True)
                       for mode, label in CHOICE_LABELS.items()})
    records = {label: joblib.load(path) for label, path in candidates.items()}
    reference = records['Original acceptance']
    prepared, tensors = prepare_conditions(reference, ('validation',), 'cpu')
    datasets = list(prepared)
    contrasts = ['Unmasked', '1', '0.25', '0.125', '0.0625']
    gru_root = ROOT / 'exploration/gru_decision/xixi_bhv'
    selected = json.loads((gru_root/'summary/selection.json').read_text())['selected_seed']
    gru_folder = gru_root/f'seed-{selected}'/'validation'
    gru_metrics = pd.read_csv(gru_root/'summary/validation_model_comparison.csv')
    gru_metrics = gru_metrics[gru_metrics.model == 'GRU'].set_index('dataset')
    correctness, predictions, metric_rows = {}, {}, []
    for label, path in candidates.items():
        record = records[label]
        assert record['split'] == reference['split']
        assert record['epochs'] == 1000
        assert record['evaluation_stage'] == 'validation_only'
        correctness[label], predictions[label] = {}, {}
        for dataset in datasets:
            prediction = joblib.load(path.parent/'validation'/dataset/'prediction.joblib')
            truth = tensors[dataset]['validation'].choices.numpy()
            predictions[label][dataset] = prediction.choice_probabilities
            correct = prediction.choice_probabilities.argmax(-1) == truth
            correctness[label][dataset] = correct.astype(float)
            metrics = record['validation']['conditions'][dataset]
            assert abs(correct.mean() - metrics['choice_top1']) < 1e-12
            metric_rows.append(dict(model=label, dataset=dataset, parameters=record['parameter_count'],
                best_epoch=record['best_epoch'], epochs=record['epochs'], trials=len(truth),
                **{k: metrics[k] for k in ('fixation_top1', 'stop_top1', 'terminal_stop_top1',
                                          'choice_top1', 'choice_top2', 'selection_score')}))
    correctness['GRU'], predictions['GRU'] = {}, {}
    for dataset in datasets:
        saved = joblib.load(gru_folder/dataset/'prediction.joblib')
        trials = prepared[dataset]['subsets']['validation']['trials']
        index = {int(uid): i for i, uid in enumerate(saved['trial_ids'])}
        assert set(index) == set(trials.trial_ids)
        order = [index[int(uid)] for uid in trials.trial_ids]
        probability = saved['prediction'].choice_probabilities[order]
        predictions['GRU'][dataset] = probability
        truth = tensors[dataset]['validation'].choices.numpy()
        correctness['GRU'][dataset] = (probability.argmax(-1) == truth).astype(float)
        assert abs(correctness['GRU'][dataset].mean() - gru_metrics.loc[dataset, 'choice_top1']) < 1e-12
        metric_rows.append(dict(model='GRU', dataset=dataset, parameters=774552, trials=len(truth),
            best_epoch=20, epochs=np.nan, **{key: value for key, value in saved['metrics'].items()
                if key in ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1', 'choice_top2', 'selection_score')}))
    destination = output/'comparison'
    destination.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(destination/'choice_metrics.csv', index=False)
    metrics.groupby('model', sort=False).mean(numeric_only=True).to_csv(destination/'choice_means.csv')
    rng = np.random.default_rng(1234)
    gains = []
    for label in CHOICE_LABELS.values():
        for baseline in ('Original acceptance', 'GRU'):
            for group, names in [('All conditions', datasets), ('Masked conditions', datasets[1:])]:
                differences = [correctness[label][name] - correctness[baseline][name] for name in names]
                low, high = paired_interval(differences, rng)
                gains.append(dict(model=label, baseline=baseline, condition=group,
                    difference=np.mean([v.mean() for v in differences]), ci_low=low, ci_high=high))
            for name in datasets:
                difference = correctness[label][name] - correctness[baseline][name]
                low, high = paired_interval([difference], rng)
                gains.append(dict(model=label, baseline=baseline, condition=name,
                                  difference=difference.mean(), ci_low=low, ci_high=high))
    gains = pd.DataFrame(gains)
    gains.to_csv(destination/'paired_choice_gains.csv', index=False)
    colors = CHOICE_COLORS
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    length_rows = []
    for label, parts in correctness.items():
        values = [parts[name].mean() for name in datasets]
        axes[0, 0].plot(range(5), values, 'o-' if label != 'GRU' else 's--',
                         color=colors[label], ms=4, label=label)
        if label in CHOICE_LABELS.values():
            table = gains[(gains.model == label) & (gains.baseline == 'Original acceptance')].set_index('condition').loc[datasets]
            axes[0, 1].errorbar(range(5), 100*table.difference,
                yerr=100*np.stack((table.difference-table.ci_low, table.ci_high-table.difference)),
                fmt='o-', color=colors[label], ms=4, capsize=2, label=label)
        for axis, dataset in zip(axes[1], datasets[-2:]):
            lengths = prepared[dataset]['subsets']['validation']['trials'].lengths
            xs, ys = [], []
            for lower in range(0, int(lengths.max())+1, 2):
                select = (lengths >= lower) & (lengths < lower+2)
                count = int(select.sum())
                if count >= 20:
                    xs.append(float(lengths[select].mean()))
                    ys.append(float(parts[dataset][select].mean()))
                    length_rows.append(dict(model=label, dataset=dataset, low=lower, high=lower+1,
                        trials=count, mean_length=xs[-1], choice_top1=ys[-1]))
            axis.plot(xs, ys, 'o-' if label != 'GRU' else 's--', ms=3, color=colors[label], label=label)
    axes[0, 0].set(title='Choice prediction', xlabel='Contrast', ylabel='Accuracy', ylim=(.25, .95))
    axes[0, 1].set(title='Gain over original acceptance', xlabel='Contrast', ylabel='Percentage points')
    axes[0, 1].axhline(0, color='gray', ls=':', lw=1)
    for axis in axes[0]:
        axis.set_xticks(range(5), contrasts)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='lower left')
    for axis, contrast in zip(axes[1], contrasts[-2:]):
        axis.set(title=f'c={contrast}', xlabel='Observed fixation count', ylabel='Choice accuracy', ylim=(.15, .9))
    for axis in (axes[0, 0], *axes[1]):
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    style(axes)
    save(figure, destination/'figs/summary/1.5_choice_vs_gru.png')
    pd.DataFrame(length_rows).to_csv(destination/'choice_by_length.csv', index=False)
    simulated_choice(candidates, prepared, tensors, destination, colors, contrasts)
    save_json = dict(subset='validation', test_evaluated=False, selected_gru_seed=selected,
        uncertainty='paired trial bootstrap, 2000 repetitions; conditions equally weighted',
        interpretation='Exploratory validation comparison; checkpoint/parameter/seed selection uncertainty is not included.',
        gru_inputs='Full true reward configuration; information-rich benchmark, not perception matched.',
        probability_source='Teacher-forced true past; no future fixations, terminal length or choice given to readouts.')
    (destination/'choice_report_method.json').write_text(json.dumps(save_json, indent=2)+'\n')
    print(metrics.groupby('model', sort=False)[['choice_top1', 'terminal_stop_top1', 'selection_score']].mean().to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=CHOICE_OUTPUT)
    report(parser.parse_args().output)
