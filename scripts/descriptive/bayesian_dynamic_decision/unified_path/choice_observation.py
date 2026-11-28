"""Three normalized choice models with STOP: separate or joint conditions.

Each job starts fresh and selects an epoch using validation only. Joint jobs share
near/far parameters by default; --condition-observation makes them conditional.
Independent mask jobs share no learned parameters. --run-all uses at most three GPU processes.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]

import joblib
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.checkpoint import (
    build_model_from_config, choice_observation_schema, load_fitted_model,
)
from scripts.descriptive.bayesian_dynamic_decision.common import (
    predict as predict_stop, evaluate_prediction as evaluate_stop_prediction,
    select_trials, save_result, load_dataset, make_tensors,
)
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import prepare_conditions
from scripts.descriptive.bayesian_dynamic_decision.race.joint.fit import fit
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import baseline_record
OUTPUT = ROOT/'exploration/bayesian_dynamic_decision_choice_confirmation_standard'
JOINT_OUTPUT = ROOT/'exploration/bayesian_dynamic_decision_choice_confirmation_joint'
CONDITION_OUTPUT = ROOT/'exploration/bayesian_dynamic_decision_choice_confirmation_joint_condition_observation'
INDIVIDUAL_OUTPUT = ROOT/'exploration/bayesian_dynamic_decision_choice_confirmation_individual'
MASK_PARTITIONS = ('c1', 'c0.25', 'c0.125', 'c0.0625')
GROUPS = {'xixi': 'xixi_bhv', 'yaya': 'yaya_mvb'}
VARIANTS = ('path_entropy', 'depth_weights', 'node_weights')
LABELS = ('Path mean-entropy', 'Six depth weights', 'Node weights')
COLORS = ('#0072b2', '#d55e00', '#009e73')
METRICS = ('fixation_top1', 'fixation_top2', 'choice_top1', 'choice_top2',
                'fixation_nll_mean', 'choice_nll_mean', 'selection_score',
                'stop_top1', 'continue_top1', 'terminal_stop_top1',
                'balanced_stop_top1', 'stopping_time_nll_mean')


def model_prediction(model, tensors, batch_size, condition):
    return predict_stop(model, tensors, batch_size, condition=condition, save_beliefs=False)


def prediction_metrics(prediction, trials, geometry, sessions):
    return evaluate_stop_prediction(prediction, trials, geometry, sessions)


def evaluate_experiment(model, config, prepared, tensors, subset):
    metrics = {}
    for condition, (dataset, data) in enumerate(prepared.items()):
        prediction = model_prediction(model, tensors[dataset][subset], config['training']['batch_size'], condition)
        part = data['subsets'][subset]
        metrics[dataset] = prediction_metrics(prediction, part['trials'], data['geometry'], part['sessions'])
    return dict(mean={key: float(np.mean([m[key] for m in metrics.values()])) for key in METRICS},
                conditions=metrics)


def initial_record(group, forgetting=True, *, partition, variant, condition_observation=False):
    if partition not in ('mask', 'no_mask', 'all', *MASK_PARTITIONS) or variant not in VARIANTS or not forgetting:
        raise ValueError('Expected a retained choice variant and a valid condition partition, with forgetting.')
    # Read original full TRAIN indices, including all No mask TRAIN trials.
    record = baseline_record(group, forgetting)
    config = record['config']
    joint = config['model']['joint_contrast']
    pairs = [(dataset, c) for dataset, c in zip(joint['datasets'], joint['contrasts'])
             if (c != 'reference' and float(c) == float(partition[1:]) if partition in MASK_PARTITIONS else
                 partition == 'all' or (c == 'reference') == (partition == 'no_mask'))]
    joint.update(datasets=[name for name, _ in pairs], contrasts=[c for _, c in pairs])
    if condition_observation:
        joint['condition_observation'] = True
    record['split'] = {name: record['split'][name] for name, _ in pairs}
    config['model']['observation_mode'] = 'standard'
    if variant == 'path_entropy':
        config['model'].update(kind='path_entropy_choice',
                              path_entropy_choice=dict(entropy_weight=1./7.5, choice_temperature=1./7.5))
    else:
        count = 3 if variant == 'depth_weights' else 14
        config['model'].update(kind='node_path_choice', node_path_choice=dict(
            weight_scope='depth' if count == 3 else 'node',
            value_weights=[2.5]*count, entropy_weights=[1.]*count))
    options = config['model'][config['model']['kind']]
    options.update(normalize_values=True, stop_confirmation=dict(
        stop_bias=-1., policy_confirmation_weight=1., path_confirmation_weight=1.))
    config['training'].update(gamma_lambda=0., objective='fixation_ce_normalized + stopping_time_nll + choice_ce',
        selection='equal-condition fixation_nll_per_event + stopping_time_nll_per_trial + choice_nll_per_trial')
    record.update(schema_version=choice_observation_schema(config), variant=variant, partition=partition,
                  normalize_values=True, stop_enabled=True, stop_terms=['policy_node', 'path_max'],
                  experiment_label=LABELS[VARIANTS.index(variant)],
                  reference_train_subsample=False)
    sources = [Path(__file__), ROOT/'src/uncertainty/bayesian_dynamic_decision/belief.py',
               ROOT/'src/uncertainty/bayesian_dynamic_decision/joint_race.py',
               ROOT/'src/uncertainty/bayesian_dynamic_decision/checkpoint.py',
               ROOT/'src/uncertainty/bayesian_dynamic_decision/node_path_choice.py',
               ROOT/'src/uncertainty/bayesian_dynamic_decision/path_entropy_choice.py',
               ROOT/'src/uncertainty/bayesian_dynamic_decision/confirmation_stop.py',
               ROOT/'src/uncertainty/bayesian_dynamic_decision/model.py',
               ROOT/'scripts/descriptive/bayesian_dynamic_decision/race/joint/fit.py']
    record['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return record


def run_dir(args):
    return args.output/args.monkey/args.partition/args.variant


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(path)


def plot_training(record, folder):
    from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot import plt, save, style
    rows = [r for r in record['history'] if 'validation' in r]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), layout='constrained')
    epochs = [r['epoch'] for r in rows]
    accuracy_keys = ('fixation_top1', 'choice_top1', 'terminal_stop_top1')
    for ax, keys, title in zip(axes,
            [('selection_score',), accuracy_keys, ('q_near', 'memory_retention')],
            ['Validation NLL', 'Validation accuracy', 'Observation and memory']):
        for key in keys:
            values = [r['validation'][key] if key in r['validation'] else r[key] for r in rows]
            if np.asarray(values).ndim == 2:
                for c, label in enumerate(record['config']['model']['joint_contrast']['contrasts']):
                    ax.plot(epochs, np.asarray(values)[:, c], label=f'{key} {label}')
            else:
                ax.plot(epochs, values, label=key.replace('_', ' '))
        ax.axvline(record['best_epoch'], ls=':', color='gray')
        ax.set(title=title, xlabel='Epoch')
        ax.legend(frameon=False, fontsize=8)
    style(axes)
    save(fig, folder/'1_training.png')


def analyze(folder, device):
    from matplotlib.ticker import PercentFormatter
    from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot import plt, save, style
    from scripts.descriptive.bayesian_dynamic_decision.plot import matrix, row_normalized

    model, geometry, record = load_fitted_model(folder/'fit.joblib', device)
    prepared, tensors = prepare_conditions(record, ('validation',), device)
    figures = folder/'figs'
    parameters = model.parameters_summary()
    write_json(folder/'parameters.json', parameters)
    plot_training(record, figures)
    conditions = record['config']['model']['joint_contrast']['contrasts']
    rows = []
    for condition, (dataset, data) in enumerate(prepared.items()):
        part = data['subsets']['validation']
        prediction = model_prediction(model, tensors[dataset]['validation'], 128, condition)
        metrics = prediction_metrics(prediction, part['trials'], geometry, part['sessions'])
        for key in METRICS:
            np.testing.assert_allclose(metrics[key], record['validation']['conditions'][dataset][key], atol=1e-12, rtol=0.)
        cache = folder/'validation'/dataset
        cache.mkdir(parents=True, exist_ok=True)
        joblib.dump(prediction, cache/'prediction.joblib', compress=3)
        joblib.dump(metrics, cache/'metrics.joblib', compress=3)
        rows.append(dict(dataset=dataset, contrast=conditions[condition], trial_count=metrics['trial_count'],
                         fixation_count=metrics['fixation_prediction_count'], **{k: metrics[k] for k in METRICS}))
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
        count = min(10, len(metrics['fixation_step_count']))
        for key, label in (('fixation_step_top1', 'Top1'), ('fixation_step_top2', 'Top2')):
            axes[0].plot(np.arange(1, count+1), metrics[key][:count], 'o-', label=label, ms=3)
        axes[0].set(title='Fixation prediction', xlabel='Fixation number', ylabel='Accuracy', xticks=range(1,count+1))
        axes[0].legend(loc='lower left', frameon=False)
        keys = ('fixation_top1', 'fixation_top2', 'choice_top1', 'choice_top2')
        labels = ['Fix top1', 'Fix top2', 'Choice top1', 'Choice top2']
        colors = ['#0072b2']*2+['#d55e00']*2
        keys += ('stop_top1', 'terminal_stop_top1')
        labels += ['Stop all', 'Stop terminal']
        colors += ['#009e73']*2
        bars = axes[1].bar(range(len(keys)), [metrics[k] for k in keys], color=colors)
        axes[1].bar_label(bars, labels=[f'{metrics[k]*100:.1f}' for k in keys], padding=3, fontsize=9)
        axes[1].set(title='Validation accuracy', ylabel='Accuracy', xticks=range(len(keys)), xticklabels=labels)
        axes[1].tick_params(axis='x', labelrotation=30)
        style(axes, probability=True)
        save(fig, figures/dataset/'1_prediction.png')
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
        matrix(axes[0], row_normalized(metrics['fixation_confusion']), 'Fixation', 'Predicted', 'Observed')
        matrix(axes[1], row_normalized(metrics['choice_confusion']), 'Choice', 'Predicted', 'Observed')
        matrix(axes[2], row_normalized(metrics['stop_confusion']), 'Stop', 'Predicted', 'Observed')
        save(fig, figures/dataset/'2_confusion.png')
        analyze_stop_simulation(model, geometry, data, condition, folder, dataset, metrics, prediction, record)

    pd.DataFrame(rows).to_csv(folder/'validation_metrics.csv', index=False)
    fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
    distance = np.linspace(0, geometry.distances.max(), 250)
    from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot_choice_parameters import observation_accuracy
    for c, label in enumerate(conditions):
        ax.plot(distance, observation_accuracy(distance, geometry.distances.max(), parameters, c),
                label='No mask' if label=='reference' else f'c={label}')
    near = np.atleast_1d(parameters['q_near'])
    ax.plot(np.zeros(len(near)), near, 'ko', label='Fixated node', ms=5)
    ax.axhline(1/6, color='gray', ls=':', lw=1)
    ax.set(title='Observation function', xlabel='Distance', ylabel='Correct-category probability')
    ax.legend(frameon=False, fontsize=9)
    style(ax, probability=True)
    save(fig, figures/'2_observation.png')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    if record['variant'] == 'path_entropy':
        for ax, key, title in zip(axes, ('entropy_weight', 'choice_temperature'), ('Entropy penalty', 'Choice temperature')):
            value = -parameters[key] if key == 'entropy_weight' else parameters[key]
            ax.bar([0], [value], color='#0072b2')
            ax.set(title=title, xticks=[])
    else:
        for ax, key, title in zip(axes, ('value_weights', 'entropy_weights'), ('Value weights', 'Entropy penalties')):
            count = len(parameters[key])
            values = np.asarray(parameters[key]) * (-1. if key == 'entropy_weights' else 1.)
            ax.bar(np.arange(1,count+1), values, color='#0072b2')
            ax.set(title=title, xlabel='Depth' if count==3 else 'Node', xticks=range(1,count+1))
    for ax in axes:
        ax.axhline(0., color='#555555', lw=.8)
    style(axes)
    save(fig, figures/'3_choice_weights.png')
    weight = model.fixation_head.weight.detach().cpu().numpy()
    limit = float(np.abs(weight).max())
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), layout='constrained')
    for ax, (start, end), title in zip(axes, [(0,14),(14,28),(28,43)], ['Node value', 'Node entropy', 'Previous fixation']):
        image = ax.imshow(weight[:,start:end], cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        ax.set(title=title, ylabel='Predicted node', yticks=range(14), yticklabels=range(1,15),
               xticks=range(end-start), xticklabels=range(15) if start==28 else range(1,15))
        fig.colorbar(image, ax=ax, shrink=.8)
    save(fig, figures/'4_fixation_weights.png')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    axes[0].bar([0], [parameters['stop_bias']], color='#666666')
    axes[0].set(title='STOP bias', xticks=[])
    axes[1].bar([0,1], [parameters['policy_confirmation_weight'], parameters['path_confirmation_weight']],
                color=['#0072b2','#009e73'])
    axes[1].set(title='Confirmation weights', xticks=[0,1], xticklabels=['Policy-node', 'Max-path'])
    style(axes)
    save(fig, figures/'5_stop_weights.png')
    write_json(folder/'analysis.json', dict(epochs=record['epochs'], best_epoch=record['best_epoch'],
        parameters=record['parameter_count'], fit_seconds=record['fit_seconds'], subset='validation',
        test_evaluated=False, stop_enabled=True, mean_metrics=record['validation']['mean']))


def analyze_stop_simulation(model, geometry, data, condition, folder, dataset, metrics, prediction, record):
    from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot import plt, save, style, plot_counts
    from scripts.descriptive.bayesian_dynamic_decision.unified_path.simulation_analysis import (
        simulate_frame, distribution_metrics, parameter_hash,
    )
    trials = data['subsets']['validation']['trials']
    frame = select_trials(joblib.load(data['path']), dataset, record['config']['data']['yaya_reveal_radius'])
    frame = frame[frame.trial_uid.isin(trials.trial_ids)].copy()
    np.testing.assert_array_equal(frame.trial_uid, trials.trial_ids)
    original_hash = parameter_hash(model)
    repeated, simulations = {}, []
    for seed in (1234, 1235, 1236):
        generated, state = simulate_frame(frame, model, geometry, seed=seed, batch_size=256,
                                          max_fixations=30, condition=condition)
        cache = folder/'simulation'/dataset
        save_result(cache/f'stochastic_seed-{seed}.joblib', generated)
        save_result(cache/f'state_seed-{seed}.joblib', dict(state=state, parameters_sha256=original_hash,
            subset='validation', seed=seed, batch_size=256, max_fixations=30, condition=condition))
        repeated[seed] = state.lengths
        simulations.append(dict(seed=seed, **distribution_metrics(trials.lengths, state.lengths, state.truncated)))
    assert parameter_hash(model) == original_hash
    pd.DataFrame(simulations).to_csv(folder/'simulation'/dataset/'metrics.csv', index=False)
    figures = folder/'figs'/dataset
    table = plot_counts(trials.lengths, repeated, figures)
    table.to_csv(folder/'validation'/dataset/'fixation_count_distribution.csv', index=False)
    rows = []
    for step in range(len(metrics['stop_step_count'])):
        active = trials.lengths >= step
        if not active.any():
            continue
        rows.append(dict(step=step, trials=int(active.sum()),
            observed_stop=float((trials.lengths[active] == step).mean()),
            predicted_stop=float(prediction.stop_probabilities[active,step,1].mean()),
            stop_accuracy=metrics['stop_step_top1'][step]))
    table = pd.DataFrame(rows)
    table.to_csv(folder/'validation'/dataset/'stop_by_time.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    axes[0].plot(table.step, table.stop_accuracy, 'o-', ms=3)
    axes[0].set(title='Stop prediction', xlabel='Completed fixations', ylabel='Accuracy')
    axes[1].plot(table.step, table.observed_stop, 'o-', ms=3, label='Observed')
    axes[1].plot(table.step, table.predicted_stop, 'o--', ms=3, label='Predicted')
    axes[1].set(title='Conditional stop probability', xlabel='Completed fixations', ylabel='Probability')
    axes[1].legend(frameon=False)
    style(axes, probability=True)
    save(fig, figures/'3_stop.png')


def report(output):
    from scripts.descriptive.bayesian_dynamic_decision.unified_path.plot import plt, save, style
    rows, means = [], []
    for monkey in GROUPS:
        for partition in ('mask', 'no_mask', 'all', *MASK_PARTITIONS):
            splits = None
            for variant in VARIANTS:
                folder = output/monkey/partition/variant
                path = folder/'fit.joblib'
                if not path.exists():
                    continue
                record = joblib.load(path)
                if record['schema_version'] != choice_observation_schema(record['config']):
                    raise ValueError(f'Unexpected schema: {path}')
                if splits is None:
                    splits = record['split']
                assert splits == record['split'], 'Model comparisons must use identical trials.'
                base = dict(monkey=monkey, partition=partition, model=variant, epochs=record['epochs'],
                            best_epoch=record['best_epoch'], parameters=record['parameter_count'])
                means.append(dict(**base, fit_seconds=record['fit_seconds'], **record['validation']['mean']))
                for dataset, metrics in record['validation']['conditions'].items():
                    rows.append(dict(**base, dataset=dataset, contrast=dataset.split('-c')[1].split('_')[0]
                        if '-c' in dataset else 'No mask', **{k: metrics[k] for k in METRICS}))
    summary = output/'summary'
    summary.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(summary/'validation_conditions.csv', index=False)
    pd.DataFrame(means).to_csv(summary/'validation_means.csv', index=False)
    if table.empty:
        return
    for monkey in GROUPS:
        part = table[table.monkey==monkey]
        if part.empty:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
        axes = np.asarray(axes).ravel()
        conditions = [c for c in ('No mask', '1', '0.25', '0.125', '0.0625')
                      if c in set(part.contrast)]
        keys = ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'fixation_top2', 'choice_top1', 'choice_top2')
        for ax, metric in zip(axes, keys):
            for variant, label, color in zip(VARIANTS, LABELS, COLORS):
                current = part[part.model==variant].set_index('contrast')
                values = [float(current.loc[c, metric]) if c in current.index else np.nan for c in conditions]
                ax.plot(range(len(conditions)), values, 'o-', color=color, label=label, ms=4)
            ax.set(title=metric.replace('_', ' ').capitalize(), xlabel='Condition', ylabel='Validation accuracy', xticks=range(len(conditions)), xticklabels=conditions)
            ax.tick_params(axis='x', labelrotation=25)
        axes[0].legend(loc='lower left', frameon=False, fontsize=8)
        style(axes, probability=True)
        save(fig, summary/f'1_{monkey}_accuracy.png')
    simulation_rows = []
    for path in output.glob('*/*/*/simulation/*/metrics.csv'):
        monkey, partition, variant, _, dataset, _ = path.relative_to(output).parts
        current = pd.read_csv(path).assign(monkey=monkey, partition=partition, model=variant, dataset=dataset)
        simulation_rows.append(current)
    if simulation_rows:
        pd.concat(simulation_rows, ignore_index=True).to_csv(summary/'simulation_metrics.csv', index=False)


def compare_individual_test(destination, device):
    """Explicit, read-only TEST comparison of frozen Xixi mask checkpoints."""
    jobs, sources = [], {}
    # Freeze all 15 validation-selected checkpoints before reading any TEST trials.
    for variant in VARIANTS:
        joint_path = OUTPUT/'xixi/mask'/variant/'fit.joblib'
        joint = joblib.load(joint_path)
        jobs.append(('joint_mask', 'mask', variant, joint_path))
        for partition in MASK_PARTITIONS:
            path = INDIVIDUAL_OUTPUT/'xixi'/partition/variant/'fit.joblib'
            record = joblib.load(path)
            dataset, = record['split']
            assert record['split'][dataset] == joint['split'][dataset]
            jobs.append(('independent', partition, variant, path))
    for setting, partition, variant, path in jobs:
        record = joblib.load(path)
        assert record['epochs'] == 500
        assert record['schema_version'] == choice_observation_schema(record['config'])
        for split in record['split'].values():
            train, validation, test = (set(split[k]) for k in ('train', 'validation', 'test'))
            assert not (train & validation or train & test or validation & test)
        sources[str(path.resolve())] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            best_epoch=record['best_epoch'], epochs=record['epochs'], setting=setting,
            partition=partition, model=variant)
    write_json(destination/'sources.json', dict(subset='test', checkpoint_selection='validation only',
        sources=sources, same_splits=True, fitted_or_selected_on_test=False, completed=False))
    rows = []
    for setting, partition, variant, path in jobs:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sources[str(path.resolve())]['sha256']
        model, geometry, record = load_fitted_model(path, device)
        prepared, tensors = prepare_conditions(record, ('test',), device)
        for condition, (dataset, data) in enumerate(prepared.items()):
            part = data['subsets']['test']
            prediction = model_prediction(model, tensors[dataset]['test'], 128, condition)
            metrics = prediction_metrics(prediction, part['trials'], geometry, part['sessions'])
            folder = destination/setting/variant/dataset
            save_result(folder/'prediction.joblib', prediction)
            save_result(folder/'metrics.joblib', metrics)
            write_json(folder/'trial_ids.json', list(map(int, part['trials'].trial_ids)))
            rows.append(dict(setting=setting, model=variant, dataset=dataset,
                contrast=dataset.split('-c')[1].split('_')[0], best_epoch=record['best_epoch'],
                parameters=record['parameter_count'], trials=metrics['trial_count'],
                fixations=metrics['fixation_prediction_count'], **{k: metrics[k] for k in METRICS}))
        print(f'TEST evaluated: {setting}/{partition}/{variant}', flush=True)
    table = pd.DataFrame(rows)
    assert len(table) == 24
    table.to_csv(destination/'conditions.csv', index=False)
    table.groupby(['model', 'setting'])[list(METRICS)].mean().to_csv(destination/'means.csv')
    paired = table.set_index(['model', 'dataset', 'setting'])
    differences = paired.xs('independent', level='setting')[list(METRICS)] - paired.xs('joint_mask', level='setting')[list(METRICS)]
    differences.to_csv(destination/'differences.csv')
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == v['sha256'] for p, v in sources.items())
    write_json(destination/'sources.json', dict(subset='test', checkpoint_selection='validation only',
        sources=sources, same_splits=True, fitted_or_selected_on_test=False, completed=True,
        aggregation='Means give equal weight to four mask conditions; differences are independent minus joint.'))
    print(table[['model', 'contrast', 'setting', 'fixation_top1', 'stop_top1',
                 'terminal_stop_top1', 'choice_top1']].to_string(index=False))


def compare_no_mask_test(destination, device):
    """Evaluate only Xixi No mask TEST, at nine frozen validation checkpoints."""
    dataset = 'Xixi5_dedup'
    settings = (('separate', OUTPUT, 'no_mask'), ('joint_shared', JOINT_OUTPUT, 'all'),
                ('joint_condition_observation', CONDITION_OUTPUT, 'all'))
    jobs, sources, frozen_split = [], {}, None
    for variant in VARIANTS:
        for setting, root, partition in settings:
            path = root/'xixi'/partition/variant/'fit.joblib'
            record = joblib.load(path)
            assert record['epochs'] == 500
            assert record['schema_version'] == choice_observation_schema(record['config'])
            split = record['split'][dataset]
            if frozen_split is None:
                frozen_split = split
            assert split == frozen_split
            train, validation, test = (set(split[k]) for k in ('train', 'validation', 'test'))
            assert not (train & validation or train & test or validation & test)
            sources[str(path.resolve())] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                best_epoch=record['best_epoch'], epochs=record['epochs'], setting=setting, model=variant)
            jobs.append((setting, variant, path))
    metadata = dict(subset='test', dataset=dataset, checkpoint_selection='validation only', sources=sources,
                    same_splits=True, fitted_or_selected_on_test=False, mask_test_evaluated=False)
    write_json(destination/'sources.json', dict(**metadata, completed=False))
    rows, ids = [], None
    for setting, variant, path in jobs:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sources[str(path.resolve())]['sha256']
        model, geometry, record = load_fitted_model(path, device)
        condition = record['config']['model']['joint_contrast']['datasets'].index(dataset)
        data = load_dataset(dataset, record['config'], split={'test': frozen_split['test']})
        tensors = make_tensors(data, record['config'], device)
        part = data['subsets']['test']
        if ids is None:
            ids = part['trials'].trial_ids.copy()
        np.testing.assert_array_equal(ids, part['trials'].trial_ids)
        prediction = model_prediction(model, tensors['test'], 128, condition)
        metrics = prediction_metrics(prediction, part['trials'], geometry, part['sessions'])
        folder = destination/setting/variant
        save_result(folder/'prediction.joblib', prediction)
        save_result(folder/'metrics.joblib', metrics)
        rows.append(dict(setting=setting, model=variant, dataset=dataset, best_epoch=record['best_epoch'],
            parameters=record['parameter_count'], trials=metrics['trial_count'],
            fixations=metrics['fixation_prediction_count'], **{k: metrics[k] for k in METRICS}))
        print(f'TEST evaluated: {dataset}/{setting}/{variant}', flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(destination/'accuracies.csv', index=False)
    write_json(destination/'trial_ids.json', list(map(int, ids)))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == v['sha256'] for p, v in sources.items())
    write_json(destination/'sources.json', dict(**metadata, completed=True))
    print(table[['model', 'setting', 'fixation_top1', 'stop_top1', 'terminal_stop_top1',
                 'choice_top1', 'selection_score']].to_string(index=False))


def information_criteria(output, device):
    """Descriptive TRAIN criteria at validation-selected, non-MLE checkpoints.

    Sum unweighted fixation, stopping-time, and choice log likelihoods.
    Trials are the primary BIC sample unit; event-count BIC is a sensitivity
    calculation. Neither criterion changes model selection or opens TEST.
    """
    rows, condition_rows, hashes = [], [], {}
    for monkey in GROUPS:
        for partition in ('mask', 'no_mask'):
            splits = None
            for variant in VARIANTS:
                path = output/monkey/partition/variant/'fit.joblib'
                before = hashlib.sha256(path.read_bytes()).hexdigest()
                model, _, record = load_fitted_model(path, device)
                if record['schema_version'] != choice_observation_schema(record['config']):
                    raise ValueError(f'Unexpected schema: {path}')
                if splits is None:
                    splits = record['split']
                assert splits == record['split'], 'Comparisons require identical trial splits.'
                count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                assert count == record['parameter_count']
                prepared, tensors = prepare_conditions(record, ('train',), device)
                result = evaluate_experiment(model, record['config'], prepared, tensors, 'train')
                n_trials = n_fixations = 0
                fixation_nll = choice_nll = stopping_nll = 0.
                for dataset, metrics in result['conditions'].items():
                    fix = float(np.sum(metrics['trial_fixation_nll']))
                    choice = float(np.sum(metrics['trial_choice_nll']))
                    stop = float(np.sum(metrics['trial_stop_nll']))
                    np.testing.assert_allclose(fix, metrics['fixation_nll_mean']*metrics['fixation_prediction_count'])
                    np.testing.assert_allclose(choice, metrics['choice_nll_mean']*metrics['trial_count'])
                    n_trials += metrics['trial_count']
                    n_fixations += metrics['fixation_prediction_count']
                    fixation_nll += fix
                    choice_nll += choice
                    stopping_nll += stop
                    condition_rows.append(dict(monkey=monkey, partition=partition, model=variant,
                        dataset=dataset, n_trials=metrics['trial_count'], n_fixations=metrics['fixation_prediction_count'],
                        fixation_nll_sum=fix, stopping_nll_sum=stop, choice_nll_sum=choice, log_likelihood=-fix-stop-choice))
                nll = fixation_nll+stopping_nll+choice_nll
                n_events = 2*(n_trials+n_fixations)
                row = dict(monkey=monkey, partition=partition, model=variant,
                    best_epoch=record['best_epoch'], parameters=count, n_trials=n_trials,
                    n_fixations=n_fixations, fixation_nll_sum=fixation_nll, stopping_nll_sum=stopping_nll, choice_nll_sum=choice_nll,
                    log_likelihood=-nll, aic=2*nll+2*count,
                    bic_trials=2*nll+count*np.log(n_trials),
                    bic_events=2*nll+count*np.log(n_events))
                assert np.isfinite(list(row[k] for k in ('aic','bic_trials','bic_events'))).all()
                assert hashlib.sha256(path.read_bytes()).hexdigest() == before
                hashes[str(path.relative_to(output))] = before
                rows.append(row)
                print(json.dumps(row), flush=True)
    table = pd.DataFrame(rows)
    for key in ('aic', 'bic_trials', 'bic_events'):
        table['delta_'+key] = table[key]-table.groupby(['monkey','partition'])[key].transform('min')
    summary = output/'summary'
    summary.mkdir(parents=True, exist_ok=True)
    table.to_csv(summary/'information_criteria.csv', index=False)
    pd.DataFrame(condition_rows).to_csv(summary/'training_log_likelihood_conditions.csv', index=False)
    write_json(summary/'information_criteria_method.json', dict(
        subset='train', checkpoint='validation_selected_best', descriptive_only=True,
        likelihood='Sum log P(fixation_t | observed history, rewards) + log P(choice | terminal belief) + stopping-time log likelihood.',
        weighting='Raw sums, no event normalization, no condition reweighting, no regularization.',
        parameter_count='All trained scalar parameters, not an identifiable/effective degrees-of-freedom estimate.',
        bic_sample_unit='Independent trial sequences; bic_events is an alternative counting convention.',
        caveat='Not standard MLE AIC/BIC: training used a weighted objective and validation-selected epochs; use validation prediction as primary evidence.',
        reference='https://stat.ethz.ch/R-manual/R-devel/library/stats/html/AIC.html',
        test_evaluated=False, checkpoint_sha256=hashes))


def experiment_jobs(monkey, partition):
    if partition == 'individual':
        return [(monkey, p, v) for p in MASK_PARTITIONS for v in VARIANTS]
    if partition in ('all', *MASK_PARTITIONS):
        return [(monkey, partition, v) for v in VARIANTS]
    return [(m, p, v) for p in ('mask', 'no_mask') for m in GROUPS for v in VARIANTS]


def run_all(args):
    jobs = experiment_jobs(args.monkey, args.partition)
    status = dict(stage='running', pid=os.getpid(), max_epochs=args.max_epochs, parallel=args.parallel,
                  stop_enabled=True, normalize_values=True, observation='standard',
                  jobs={ '/'.join(j):dict(stage='queued') for j in jobs})
    lock = threading.Lock()
    def update(job, **values):
        with lock:
            status['jobs']['/'.join(job)].update(values)
            status['updated_unix'] = time.time()
            write_json(args.output/'status.json', status)
    def execute(job):
        monkey, partition, variant = job
        folder = args.output/monkey/partition/variant
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--monkey', monkey,
                   '--partition', partition, '--variant', variant, '--output', str(args.output),
                   '--device', args.device, '--max-epochs', str(args.max_epochs)]
        if args.condition_observation:
            command += ['--condition-observation']
        saved = next((folder/name for name in ('fit.progress.joblib', 'fit.joblib') if (folder/name).exists()), None)
        if saved is not None:
            record = joblib.load(saved)
            if record['schema_version'] != choice_observation_schema(record['config']):
                raise ValueError(f'Existing model settings differ: {saved}')
            if record['config']['model']['joint_contrast'].get('condition_observation', False) != args.condition_observation:
                raise ValueError(f'Existing observation sharing differs: {saved}')
        if (folder/'fit.joblib').exists() and joblib.load(folder/'fit.joblib')['epochs'] >= args.max_epochs:
            if (folder/'analysis.json').exists():
                update(job, stage='complete', reused=True)
                return 0
            command += ['--analyze-only']
        elif (folder/'training_state.pt').exists():
            command += ['--resume']
        with (folder/'run.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            update(job, stage='running', pid=process.pid, started_unix=time.time())
            code = process.wait()
        update(job, stage='complete' if code==0 else 'failed', exit_code=code, ended_unix=time.time())
        return code
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        codes = list(pool.map(execute, jobs))
    status['stage'] = 'reporting' if not any(codes) else 'failed'
    write_json(args.output/'status.json', status)
    report(args.output)
    if any(codes):
        raise RuntimeError('Some fits failed; inspect status.json and the corresponding run.log.')
    if args.partition in ('mask', 'no_mask'):
        subprocess.run([sys.executable, str(Path(__file__).with_name('plot_choice_parameters.py')),
                        '--root', str(args.output)], cwd=ROOT, check=True)
    status['stage'] = 'complete'
    write_json(args.output/'status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monkey', choices=GROUPS, default='xixi')
    parser.add_argument('--partition', choices=('mask','no_mask','all','individual',*MASK_PARTITIONS), default='mask',
                        help='individual schedules independent fits of the four mask conditions with --run-all.')
    parser.add_argument('--variant', choices=VARIANTS, default='path_entropy')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--max-epochs', type=int, default=500)
    parser.add_argument('--parallel', type=int, choices=(1,2,3), default=3)
    parser.add_argument('--condition-observation', action='store_true',
                        help='Learn q_near and a_far per condition, as well as gamma; requires --partition all.')
    parser.add_argument('--run-all', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--analyze-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--test-compare-individual', action='store_true',
                        help='Explicitly evaluate frozen Xixi independent and four-mask joint checkpoints on TEST; no training.')
    parser.add_argument('--test-compare-no-mask', action='store_true',
                        help='Explicitly evaluate only Xixi No mask TEST: separate and both five-condition joint settings.')
    parser.add_argument('--information-criteria-only', action='store_true',
                        help='Replay TRAIN at saved best checkpoints; descriptive AIC/BIC only, no fitting or TEST.')
    args = parser.parse_args()
    if args.test_compare_individual or args.test_compare_no_mask:
        if args.monkey != 'xixi' or any((args.run_all, args.resume, args.smoke_test, args.analyze_only,
                                      args.report_only, args.information_criteria_only, args.condition_observation)) or (
                args.test_compare_individual and args.test_compare_no_mask):
            parser.error('Select one standalone Xixi TEST comparison operation')
        torch.set_num_threads(1)
        if args.test_compare_no_mask:
            compare_no_mask_test((args.output or CONDITION_OUTPUT)/'no_mask_test_comparison', args.device)
        else:
            compare_individual_test((args.output or INDIVIDUAL_OUTPUT)/'test_comparison', args.device)
        return
    individual = args.partition in ('individual', *MASK_PARTITIONS)
    if args.partition == 'individual' and not (args.run_all or args.report_only):
        parser.error('--partition individual requires --run-all or --report-only; select c1/c0.25/c0.125/c0.0625 for one condition')
    if args.condition_observation and args.partition != 'all':
        parser.error('--condition-observation requires --partition all')
    if args.output is None:
        args.output = (INDIVIDUAL_OUTPUT if individual else CONDITION_OUTPUT if args.condition_observation
                       else JOINT_OUTPUT if args.partition == 'all' else OUTPUT)
    if individual and any(args.output.resolve().is_relative_to(p.resolve()) for p in (OUTPUT, JOINT_OUTPUT, CONDITION_OUTPUT)):
        parser.error('Independent mask fits require a separate output directory.')
    if args.condition_observation and args.output.resolve().is_relative_to(JOINT_OUTPUT.resolve()):
        parser.error('Condition-specific observations require a separate output directory.')
    if args.partition == 'all' and args.output.resolve().is_relative_to(OUTPUT.resolve()):
        parser.error('Joint five-condition fits require a separate output directory.')
    if (args.partition == 'all' or individual) and args.information_criteria_only:
        parser.error('The existing information-criteria report requires separate mask/no_mask fits.')
    torch.set_num_threads(1)
    if args.max_epochs < 1:
        parser.error('--max-epochs must be positive')
    if args.information_criteria_only:
        if args.run_all or args.resume or args.smoke_test or args.analyze_only or args.report_only:
            parser.error('--information-criteria-only cannot be combined with other operation flags')
        information_criteria(args.output, args.device)
    elif args.report_only:
        report(args.output)
    elif args.run_all:
        if args.smoke_test or args.resume or args.analyze_only:
            parser.error('--run-all manages continuation itself; do not combine operation flags')
        run_all(args)
    else:
        folder = run_dir(args)
        args.group, args.forgetting = GROUPS[args.monkey], True
        args.patience, args.validation_interval = args.max_epochs+1, 5
        if args.resume:
            resumed = torch.load(folder/'training_state.pt', map_location='cpu', weights_only=False)['result']
            if resumed['schema_version'] != choice_observation_schema(resumed['config']):
                parser.error('Resume settings differ from the saved model.')
            if resumed['partition'] != args.partition or resumed['variant'] != args.variant:
                parser.error('Resume partition or choice structure differs from the saved model.')
            if resumed['config']['model']['joint_contrast'].get('condition_observation', False) != args.condition_observation:
                parser.error('Resume observation sharing differs from the saved model.')
        if not args.analyze_only:
            fit(args, create_record=partial(initial_record, partition=args.partition, variant=args.variant,
                                           condition_observation=args.condition_observation),
                model_factory=build_model_from_config, evaluator=evaluate_experiment, destination=folder/'fit.joblib')
        if not args.smoke_test:
            analyze(folder, args.device)


if __name__ == '__main__':
    main()
