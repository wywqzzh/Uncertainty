"""Complete joint-model diagnostics using finalized checkpoints and saved simulations."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import joblib
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import PercentFormatter

from analysis.behavior import observable, plot_observable
from analysis.evidence import evidence as contrast_evidence
from analysis.evidence import trajectories as individual
from analysis.evidence.figures import (
    OBSERVABLE_NAMES,
    SUMMARY_NAMES,
    TRAINING_NAMES,
    figure_workspace,
    publish_figures,
)
from analysis.prediction.baseline import (
    matrix,
    observation_accuracy,
    row_normalized,
    save,
    subplots,
)
from uncertainty.data.datasets import (
    DATASET_PATHS,
    GROUPS,
    group_datasets,
    load_dataset,
    make_tensors,
)
from uncertainty.data.splits import select_trials
from uncertainty.models.diffusion import condition_snapshot
from uncertainty.paths import DIFFUSION_DIR, diffusion_path, simulation_path
from uncertainty.simulation.diffusion import load_state, state_path
from uncertainty.training.checkpoint import save_result, state_copy
from uncertainty.training.diffusion import load_model

VARIANTS = {'forgetting': 'Forgetting'}
SEEDS = (1234, 1235, 1236)
COLORS = dict(
    zip(
        ('reference', '1', '0.25', '0.125', '0.0625'),
        ('#333333', '#0072B2', '#D55E00', '#009E73', '#CC79A7'),
    )
)


def condition_record(record, snapshot, dataset):
    """An in-memory plotting view; it is never saved as an independent fit."""
    view = dict(record, dataset=dataset, split=record['split'][dataset], state_dict=state_copy(snapshot))
    for subset in ('train', 'validation', 'test'):
        view[subset] = record[subset]['conditions'][dataset]
    return view


def plot_training(record, root, *, figure=None):
    history = pd.DataFrame(record['history'])
    valid = history[history.validation.notna()]
    fig, axes = subplots(2, 3, figsize=(15, 8), layout='constrained', figure=figure)
    for ax, key, title in zip(
        axes[0],
        ('selection_score', 'terminal_stop_top1', 'choice_top1'),
        ('Validation predictive NLL', 'Terminal STOP top1', 'Choice top1'),
    ):
        ax.plot(valid.epoch, [row[key] for row in valid.validation], color='#315b8a')
        ax.set_title(title)
        if key != 'selection_score':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax, key, title in zip(
        axes[1],
        ('q_near', 'boundary', 'history_weight'),
        ('Foveal accuracy', 'Shared boundary', 'History correction'),
    ):
        ax.plot(history.epoch, history[key], color='#315b8a')
        ax.set_title(title)
    for ax in axes.flat:
        ax.axvline(record['best_epoch'], color='gray', ls=':')
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.15)
    save(
        fig,
        root / '1.6_training_history.png',
        'Validation metrics are equal-weight means across five conditions; dotted line: selected epoch.',
    )


def analyze_condition(task):
    output, group, variant, dataset = task
    torch.set_num_threads(1)
    path = diffusion_path(output, group, variant == 'forgetting')
    model, geometry, record = load_model(path, 'cpu')
    if record['evaluation_stage'] != 'test_finalized':
        raise ValueError('Complete numerical auditing and TEST finalization before reporting.')
    datasets = record['config']['model']['joint_contrast']['datasets']
    snapshot = condition_snapshot(model, record['config'], geometry, datasets.index(dataset))
    root, data = path.parent, path.parent / 'data' / dataset
    with figure_workspace(output / 'figs' / dataset, variant) as figs:
        view = condition_record(record, snapshot, dataset)
        individual.plot_weights(view, figs)
        figure, ax = plt.subplots(figsize=(6, 5), layout='constrained')
        matrix(
            ax,
            row_normalized(view['test']['choice_confusion']),
            'Choice prediction',
            'Predicted',
            'Observed',
        )
        save(figure, figs / '1.4_choice_confusion.png')
        records = {VARIANTS[variant]: view}
        comparison = individual.plot_prediction_comparison(
            records,
            figs,
            note='Joint DDM only; parameters shared across five conditions; validation-selected checkpoint.',
        )
        comparison.to_csv(data / 'prediction_comparison.csv', index=False)
        (data / 'paired_terminal_comparison.json').unlink(missing_ok=True)
        individual.plot_stop_by_length(records, figs, data)
        if variant == 'forgetting':
            individual.plot_memory(record, snapshot, figs)
        frame = select_trials(
            joblib.load(DATASET_PATHS[dataset]), dataset, record['config']['data']['yaya_reveal_radius']
        )
        simulations = []
        for seed in SEEDS:
            source = simulation_path(root / 'data', dataset, seed=seed)
            generated = joblib.load(source)
            np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
            simulations.append(load_state(state_path(source, seed)))
        individual.plot_revisits(frame, {'Joint DDM': root / 'data'}, SEEDS, figs, data, dataset)
        # These observable statistics do not depend on latent belief or diffusion evidence.
        metrics_path = data / 'observable/observable_metrics.joblib'
        if not metrics_path.exists():
            metrics_path = observable.compute_dataset(dataset, root / 'data', root / 'data', 1234, 1000)
        plot_observable.plot_dataset(joblib.load(metrics_path), dataset, figs / 'observable')
        publish_figures(figs / 'observable' / dataset, figs, names=OBSERVABLE_NAMES)
    status = dict(
        dataset=dataset,
        variant=variant,
        stage='complete',
        best_epoch=record['best_epoch'],
        tasks=len(frame),
        seeds=SEEDS,
    )
    (data / 'analysis_status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status), flush=True)
    return status


def update_length_cache(output, group, datasets):
    from analysis.evidence import distributions as contrast
    from analysis.evidence import distributions as length

    for dataset in datasets:
        tables, counts = [], []
        for variant, name in VARIANTS.items():
            path = diffusion_path(output, group, variant == 'forgetting')
            model, geometry, record = load_model(path, 'cpu')
            index = record['config']['model']['joint_contrast']['datasets'].index(dataset)
            snapshot = condition_snapshot(model, record['config'], geometry, index)
            data = path.parent / 'data' / dataset
            cache = data / 'evidence_trajectories.joblib'
            if cache.exists():
                observed = joblib.load(cache)['trajectories']
            else:
                frame = select_trials(
                    joblib.load(DATASET_PATHS[dataset]),
                    dataset,
                    record['config']['data']['yaya_reveal_radius'],
                )
                prepared = load_dataset(
                    dataset, record['config'], split={'analysis': frame.trial_uid.to_list()}
                )
                batch = make_tensors(prepared, record['config'], 'cpu')['analysis']
                parts = [
                    contrast.inferred_paths(snapshot, batch.select(slice(i, i + 32)))
                    for i in range(0, len(frame), 32)
                ]
                observed = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
                save_result(
                    cache,
                    dict(
                        trajectories=observed,
                        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    ),
                )
            runs = [('Observed', observed, -1)]
            for seed in SEEDS:
                source = simulation_path(path.parent / 'data', dataset, seed=seed)
                sim = load_state(state_path(source, seed))
                runs.append(('Simulated', contrast.simulation_paths(sim), seed))
            labels = length.group_labels(max(int(part['lengths'].max()) for _, part, _ in runs))
            for source, part, seed in runs:
                chosen = dict(
                    part, evidence=contrast.path_signals(part['evidence'], part['choices'])[..., 0]
                )
                groups = length.length_groups(part['lengths'])
                for i, label in enumerate(labels):
                    counts.append(
                        dict(
                            model=name,
                            source=source,
                            seed=seed,
                            group=label,
                            trials=int(((groups == i) & ~part['truncated']).sum()),
                        )
                    )
                tables.append(
                    length.trajectory_means(chosen, labels, progress=False, seed=seed).assign(
                        model=name, source=source, alignment='time'
                    )
                )
        folder = output / group / 'comparison/evidence_by_length' / dataset
        folder.mkdir(parents=True, exist_ok=True)
        pd.concat(tables).to_csv(folder / 'trajectory_means.csv', index=False)
        pd.DataFrame(counts).to_csv(folder / 'length_groups.csv', index=False)


def saved_trajectories(root, dataset):
    data = root / "data"
    observed = joblib.load(data / dataset / "evidence_trajectories.joblib")
    simulations = []
    for seed in SEEDS:
        path = simulation_path(data, dataset, seed=seed)
        state = load_state(state_path(path, seed))
        simulations.append({"lengths": state.lengths})
    return observed, simulations


def plot_summary(root, datasets, contrasts):
    destination = root / 'comparison'
    destination.mkdir(parents=True, exist_ok=True)
    rows, simulations, parameters = [], [], []
    for variant, name in VARIANTS.items():
        model, geometry, record = load_model(root / variant / 'joint_seed-1234.joblib', 'cpu')
        with figure_workspace(
            root.parent / 'figs/summary', f'{root.name}_{variant}', TRAINING_NAMES
        ) as figures:
            plot_training(record, figures)
        metrics = pd.read_csv(root / variant / 'test_metrics.csv').assign(model=name)
        rows.append(metrics)
        simulations.append(pd.read_csv(root / variant / 'simulation_counts.csv').assign(model=name))
        parameters.append(
            dict(
                model=name,
                best_epoch=record['best_epoch'],
                parameters=record['parameter_count'],
                **model.parameters_summary(),
            )
        )
    table, samples = pd.concat(rows, ignore_index=True), pd.concat(simulations, ignore_index=True)
    table.to_csv(destination / 'test_metrics.csv', index=False)
    samples.to_csv(destination / 'simulation_counts.csv', index=False)
    (destination / 'parameters.json').write_text(json.dumps(parameters, indent=2) + '\n')
    with figure_workspace(root.parent / 'figs/summary', root.name, SUMMARY_NAMES) as figures:
        labels = ['Reference' if c == 'reference' else f'c={c}' for c in contrasts]
        fig, axes = plt.subplots(1, 4, figsize=(17, 5), layout='constrained')
        for ax, key, title in zip(
            axes,
            ('fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1'),
            ('Fixation top1', 'Overall STOP/continue top1', 'Terminal STOP top1', 'Choice top1'),
        ):
            for i, (variant, name) in enumerate(VARIANTS.items()):
                part = table[table.model == name].set_index('dataset').loc[datasets]
                ax.plot(np.arange(5), part[key], 'o-' if i == 0 else 's--', label=name)
            ax.set(title=title, xticks=np.arange(5), xticklabels=labels, ylim=(0, 1))
            ax.tick_params(axis='x', rotation=35)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=0.15)
        axes[0].legend(frameon=False)
        save(
            fig,
            figures / '1_prediction_accuracy.png',
            'TEST; five conditions shown separately, not weighted by sample size.',
        )
        fig, axes = plt.subplots(
            len(VARIANTS),
            5,
            squeeze=False,
            figsize=(19, 4 * len(VARIANTS)),
            sharex=True,
            sharey=True,
            layout='constrained',
        )
        distribution_rows = []
        for row, (variant, name) in enumerate(VARIANTS.items()):
            for col, dataset in enumerate(datasets):
                saved, simulations = saved_trajectories(root / variant, dataset)
                real = saved['trajectories']['lengths']
                maximum = max(int(x['lengths'].max()) for x in simulations + [saved['trajectories']])
                x = np.arange(maximum + 1)
                empirical = np.bincount(real, minlength=len(x)) / len(real)
                probability = np.stack(
                    [np.bincount(part['lengths'], minlength=len(x)) / len(real) for part in simulations]
                )
                ax = axes[row, col]
                ax.plot(x, empirical, 'o-', color='#333333', ms=3, label='Real')
                ax.plot(x, probability.mean(0), 'o--', color='#0072B2', ms=3, label='Simulated')
                ax.fill_between(x, probability.min(0), probability.max(0), color='#0072B2', alpha=0.15)
                ax.set(title=f'{name} · {labels[col]}', xlabel='Fixation count')
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                if col == 0:
                    ax.set_ylabel('Proportion')
                distribution_rows.extend(
                    dict(
                        model=name,
                        dataset=dataset,
                        count=int(t),
                        real=float(p),
                        simulated=float(q),
                        minimum=float(lo),
                        maximum=float(hi),
                    )
                    for t, p, q, lo, hi in zip(
                        x, empirical, probability.mean(0), probability.min(0), probability.max(0)
                    )
                )
        axes[0, 0].legend(frameon=False)
        save(
            fig,
            figures / '2_fixation_count_distributions.png',
            'Same legal tasks; mean and range across three simulation seeds; max_fixations=30. Range is not a confidence interval.',
        )
        pd.DataFrame(distribution_rows).to_csv(
            destination / 'fixation_count_probabilities.csv', index=False
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout='constrained')
        observation_rows = []
        for ax, (variant, name) in zip(axes, VARIANTS.items()):
            model, geometry, record = load_model(root / variant / 'joint_seed-1234.joblib', 'cpu')
            distance = np.linspace(0, geometry.distances.max(), 200)
            for condition, contrast in enumerate(contrasts):
                snapshot = condition_snapshot(model, record['config'], geometry, condition)
                q = float(snapshot.belief.q_near)
                gamma, far = float(snapshot.belief.gamma), float(snapshot.belief.a_far)
                probability = observation_accuracy(
                    distance, geometry.distances.max(), q_near=q, a_far=far, gamma=gamma
                )
                ax.plot(
                    distance,
                    probability,
                    color=COLORS[contrast],
                    label='Reference' if contrast == 'reference' else f'c={contrast}',
                )
                observation_rows.extend(
                    dict(model=name, contrast=contrast, distance=float(d), q=float(p))
                    for d, p in zip(distance, probability)
                )
            ax.set(title=name, xlabel='Distance', ylim=(0, 1.1))
            ax.legend(frameon=False)
        axes[0].set_ylabel('Observation accuracy q(d)')
        save(fig, figures / '3_observation_function.png')
        pd.DataFrame(observation_rows).to_csv(destination / 'observation_function.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--group',
        choices=GROUPS,
        help='Complete one group’s analysis. Omit to redraw combined figures from saved analyses.',
    )
    parser.add_argument('--output', type=Path, default=DIFFUSION_DIR)
    parser.add_argument('--max-workers', type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.group is None:
        from analysis.evidence.combined import run

        run(args.output, args.max_workers)
        return
    datasets = group_datasets(args.group)
    root = args.output / args.group
    tasks = [(args.output, args.group, variant, dataset) for variant in VARIANTS for dataset in datasets]
    with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context('spawn')) as pool:
        results = list(pool.map(analyze_condition, tasks))
    record = joblib.load(root / 'forgetting/joint_seed-1234.joblib')
    contrasts = record['config']['model']['joint_contrast']['contrasts']
    plot_summary(root, datasets, contrasts)
    update_length_cache(args.output, args.group, datasets)
    contrast_evidence.run(args.output, args.group, workers=args.max_workers)
    dataset_figures = [
        path for dataset in datasets for path in (args.output / 'figs' / dataset).glob('*.png')
    ]
    summary_figures = list((args.output / 'figs/summary').glob(f'*_{args.group}_*.png'))
    status = dict(
        stage='complete',
        group=args.group,
        datasets=results,
        figures=len(dataset_figures) + len(summary_figures),
        seeds=SEEDS,
        figure_root=str(args.output / 'figs'),
        observed_evidence='Posterior conditional on observed T and choice; not measured neural evidence.',
        alignment='Decision intervals, not seconds. Terminal boundary is imposed by conditioning.',
    )
    (root / 'comparison/status.json').write_text(json.dumps(status, indent=2) + '\n')
    for variant in VARIANTS:
        count = sum(path.name.split('_', 1)[1].startswith(variant + '_') for path in dataset_figures)
        count += sum(
            path.name.split('_', 1)[1].startswith(f'{args.group}_{variant}_') for path in summary_figures
        )
        complete = dict(
            stage='complete',
            group=args.group,
            variant=variant,
            seeds=SEEDS,
            checkpoint_sha256=hashlib.sha256(
                (root / variant / 'joint_seed-1234.joblib').read_bytes()
            ).hexdigest(),
            figures=count,
            figure_root=str(args.output / 'figs'),
        )
        (root / variant / 'analysis_status.json').write_text(json.dumps(complete, indent=2) + '\n')
    print(json.dumps(status), flush=True)
    complete = [args.output / group / 'comparison/status.json' for group in GROUPS]
    if all(path.exists() and json.loads(path.read_text())['stage'] == 'complete' for path in complete):
        from analysis.evidence.combined import run

        run(args.output, args.max_workers)


if __name__ == '__main__':
    main()
