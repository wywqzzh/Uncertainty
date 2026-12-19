"""Exact fixation-count cohorts with stopped-process bridge means; separate new figure."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.evidence.evidence import (
    SEEDS,
    VARIANTS,
    aligned_terms,
    posterior_paths,
    simulation_paths,
    summarize,
)
from uncertainty.data.datasets import (
    DATASET_PATHS,
    group_datasets,
    load_dataset,
    make_tensors,
)
from uncertainty.data.splits import select_trials
from uncertainty.models.diffusion import condition_snapshot
from uncertainty.paths import DIFFUSION_DIR, diffusion_path, simulation_path
from uncertainty.simulation.diffusion import load_state, state_path
from uncertainty.training.diffusion import load_model


def initialize_posterior(path, condition):
    global posterior_model
    torch.set_num_threads(1)
    model, geometry, record = load_model(path, 'cpu')
    posterior_model = condition_snapshot(model, record['config'], geometry, condition)


def posterior_chunk(task):
    part, start, boundary, grid = task
    torch.set_num_threads(1)
    part.fixations = part.fixations[:, : int(part.lengths.max())]
    paths = posterior_paths(posterior_model, part, 64, 2026 + start)
    return aligned_terms(paths, boundary, grid, 'stopped')


def add_quantiles(table, trajectories, tasks):
    """Pointwise distribution of trial conditional means, not mean uncertainty."""
    table = table[table.signal == 'Chosen'].copy()
    if tasks > 1:
        table['q10'], table['q90'] = np.quantile(trajectories, [0.1, 0.9], axis=0)
    else:
        table['q10'], table['q90'] = np.nan, np.nan
    return table


def calculate(task):
    output, group, variant, condition = task
    torch.set_num_threads(2)
    path = diffusion_path(output, group, variant == 'forgetting')
    model, geometry, record = load_model(path, 'cpu')
    dataset = group_datasets(group)[condition]
    folder = path.parent / 'data' / dataset
    cache = folder / 'exact_length_stopped.joblib'
    metadata = dict(
        checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),
        draws=64,
        seed=2026,
        method='exact-length-stopped-quantiles-v2',
    )
    if cache.exists():
        saved = joblib.load(cache)
        if saved['metadata'] == metadata:
            return saved
    model = condition_snapshot(model, record['config'], geometry, condition)
    frame = select_trials(
        joblib.load(DATASET_PATHS[dataset]), dataset, record['config']['data']['yaya_reveal_radius']
    )
    prepared = load_dataset(dataset, record['config'], split={'analysis': frame.trial_uid.to_list()})
    batch = make_tensors(prepared, record['config'], 'cpu')['analysis']
    boundary = float(model.boundary)
    grid = np.arange(10 * max(int(batch.lengths.max()) + 1, 31) + 1) / 10
    tasks = [
        (batch.select(slice(start, start + 16)), start, boundary, grid)
        for start in range(0, len(frame), 16)
    ]
    moments = []
    with ProcessPoolExecutor(
        max_workers=4,
        mp_context=get_context('spawn'),
        initializer=initialize_posterior,
        initargs=(path, condition),
    ) as pool:
        for index, moment in enumerate(pool.map(posterior_chunk, tasks)):
            moments.append(moment)
            if index % 25 == 0:
                print(group, variant, index * 16, '/', len(frame), flush=True)
    num = np.concatenate([x[0] for x in moments])
    weight = np.concatenate([x[1] for x in moments])
    tables = []
    for length in np.unique(batch.lengths.numpy()):
        use = batch.lengths.numpy() == length
        table = summarize(num[use], weight[use], grid, 'stopped', 'Observed')
        table = add_quantiles(table, num[use, :, 0] / weight[use], int(use.sum()))
        tables.append(table.assign(length=int(length), runs=int(use.sum())))
    trial_values = dict(observed=num[:, :, 0] / weight, observed_lengths=batch.lengths.numpy(), grid=grid)
    del num, weight, moments
    sims = []
    truncated = {}
    for seed in SEEDS:
        source = simulation_path(path.parent / 'data', dataset, seed=seed)
        np.testing.assert_array_equal(joblib.load(source).trial_uid, frame.trial_uid)
        simulation = load_state(state_path(source, seed))
        paths = simulation_paths(simulation, boundary)
        parts = []
        for start in range(0, len(frame), 128):
            subset = {k: v[start : start + 128] for k, v in paths.items()}
            parts.append(aligned_terms(subset, boundary, grid, 'stopped'))
        sims.append(
            (
                paths['lengths'],
                paths['truncated'],
                np.concatenate([x[0] for x in parts]),
                np.concatenate([x[1] for x in parts]),
            )
        )
        truncated[seed] = int(paths['truncated'].sum())
    for length in sorted(set(np.concatenate([s[0] for s in sims]))):
        num = np.zeros_like(sims[0][2])
        weight = np.zeros_like(sims[0][3])
        runs = 0
        trajectories = []
        for lengths, trunc, values, weights in sims:
            use = (lengths == length) & ~trunc
            num[use] += values[use] / len(SEEDS)
            weight[use] += weights[use] / len(SEEDS)
            runs += int(use.sum())
            trajectories.append(values[use, :, 0] / weights[use])
        keep = weight[:, 0] > 0
        if keep.any():
            table = summarize(num[keep], weight[keep], grid, 'stopped', 'Simulated')
            table = add_quantiles(table, np.concatenate(trajectories), int(keep.sum()))
            tables.append(table.assign(length=int(length), runs=runs))
    table = pd.concat(tables).assign(group=group, variant=variant, dataset=dataset)
    trial_values['simulations'] = [
        (lengths, trunc, values[:, :, 0], weights) for lengths, trunc, values, weights in sims
    ]
    saved = dict(metadata=metadata, table=table, truncated=truncated, trial_values=trial_values)
    joblib.dump(saved, cache)
    return saved


def run(output, condition, workers, destination=None):
    tasks = [
        (output, group, variant, condition) for group in ('xixi_bhv', 'yaya_mvb') for variant in VARIANTS
    ]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        saved = list(pool.map(calculate, tasks))
    table = pd.concat([s['table'] for s in saved], ignore_index=True)
    # Fixed cohort support, including the post-STOP plateau, must not change over time.
    for _, part in table.groupby(['group', 'variant', 'source', 'length']):
        assert part.tasks.nunique() == 1
        assert abs(part['mean'].iloc[-1] - 1) < 1e-6
    lengths = sorted(table.length.unique())
    colors = dict(zip(lengths, plt.colormaps['turbo'](np.linspace(0.05, 0.95, len(lengths)))))
    fig, axes = plt.subplots(
        len(VARIANTS),
        4,
        squeeze=False,
        figsize=(26, 6.5 * len(VARIANTS)),
        layout='constrained',
        sharey=True,
    )
    for row, (variant, memory) in enumerate(VARIANTS.items()):
        for gi, (group, monkey) in enumerate([('xixi_bhv', 'Xixi'), ('yaya_mvb', 'Yaya')]):
            for col, source in enumerate(('Observed', 'Simulated')):
                ax = axes[row, gi * 2 + col]
                part = table[(table.group == group) & (table.variant == variant) & (table.source == source)]
                for length in lengths:
                    curve = part[part.length == length].sort_values('x')
                    if curve.empty:
                        continue
                    # One plateau point after every member of this exact-length group has stopped.
                    curve = curve[curve.x <= length + 1.5]
                    ax.plot(
                        curve.x,
                        curve['mean'],
                        color=colors[length],
                        lw=1.4,
                        label=f'T={length}, n={int(curve.tasks.iloc[0])}',
                    )
                    ax.fill_between(
                        curve.x, curve['q10'], curve['q90'], color=colors[length], alpha=0.18, lw=0
                    )
                ax.axhline(1, color='#555555', ls=':', lw=1)
                ax.set(
                    title=f'{monkey} · {memory} · {source}',
                    xlabel='Decision intervals from onset',
                    ylabel='Chosen evidence / boundary' if gi == col == 0 else '',
                )
                ax.legend(fontsize=6, ncol=3, frameon=False)
                ax.grid(alpha=0.12)
    fig.suptitle('Exact fixation count · fixed-cohort stopped evidence')
    fig.supxlabel(
        'Same trials at all times within each count group; hold at boundary after STOP. Bands: 10–90% trial quantiles; omitted for n=1. Lines: means. n: distinct tasks.\nObserved histories: conditional posterior, not neural measurements. Simulated: pooled runs from three seeds; truncated runs excluded. Time is not seconds.',
        fontsize=10,
    )
    contrast = ('reference', 'c1', 'c0.25', 'c0.125', 'c0.0625')[condition]
    folder = Path(destination) / contrast if destination else output / 'figs' / contrast
    from analysis.evidence.combined import save

    save(fig, folder / '4.2_chosen_evidence_by_time_exact_stopped', pdf=True)
    table.to_csv(output / 'batch' / f'{contrast}_exact_length_stopped.csv', index=False)
    print('Truncated:', [s['truncated'] for s in saved], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DIFFUSION_DIR)
    parser.add_argument('--condition', type=int, default=4, choices=range(5))
    parser.add_argument('--max-workers', type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.condition, args.max_workers)
