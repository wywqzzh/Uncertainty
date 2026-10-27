"""Compare contrast conditions with onset- and STOP-aligned path evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, fit_path, load_dataset, make_tensors, select_trials, simulation_path,
)
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.evidence_by_length import (
    GROUP_WIDTH, SOURCES, backward_step,
)
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import OUTPUT, load_model

DESTINATION = OUTPUT / 'batch/evidence_by_contrast'
CONTRASTS = ('1', '0.25', '0.125', '0.0625')
COLORS = dict(zip(CONTRASTS, ['#0072B2', '#D55E00', '#009E73', '#CC79A7']))
GROUPS = {'Xixi BHV': 'Xixi_mask_bhv', 'Yaya MVB': 'Yaya_mask_mvb'}
DATASETS = [f'{prefix}-c{contrast}_dedup' for prefix in GROUPS.values() for contrast in CONTRASTS]
SEEDS = (1234, 1235, 1236)


def terminal_statistics(solver, mass, drift, distance, choices):
    """Backward messages and end evidence conditional on the winner and interval.

    For an unchosen path, its terminal message is its survival to the winner's
    hit time, integrated over that time. Its endpoint uses the first moment of
    the same absorbing Brownian kernel, rather than an unconstrained Gaussian.
    """
    a = distance[None, None, None, :]
    v = drift[:, :, None, None]
    u = solver.times[None, None, :, None]
    root = u.sqrt()
    first = torch.special.ndtr((a - v * u) / root)
    image = (2. * v * a + torch.special.log_ndtr(-(a + v * u) / root)).exp()
    survival = (first - image).clamp_min(1e-300)
    log_survival = survival.log()
    log_mass = mass.clamp_min(1e-300).log()[:, :, None, :]
    log_q = torch.logsumexp(log_mass + log_survival, -1)
    log_f = a.clamp_min(1e-300).log() - .5 * math.log(2. * math.pi)
    log_f = log_f - 1.5 * u.log() - .5 * (a - v * u).square() / u
    rows = torch.arange(len(choices))
    log_winner = torch.logsumexp(log_mass[rows, choices] + log_f[rows, choices], -1)
    log_others = log_q.sum(1) - log_q[rows, choices]
    log_hit = log_winner + log_others + solver.weights.log()
    hit_probability = log_hit.softmax(-1)

    log_message = torch.logsumexp(log_survival + log_hit[:, None, :, None]
                                 - log_q[:, :, :, None], 2)
    log_message[rows, choices] = torch.logsumexp(
        log_f[rows, choices] + log_others[:, :, None] + solver.weights.log()[None, :, None], 1)
    message = (log_message - log_message.max(-1, keepdim=True).values).exp()

    # Integrating b*K(a,b,u) over b>0 cancels the two Gaussian-density terms.
    distance_moment = ((a - v * u) * first + (a + v * u) * image).clamp_min(0.)
    mean_distance = (mass[:, :, None, :] * distance_moment).sum(-1) / log_q.exp()
    endpoint = -(mean_distance * hit_probability[:, None]).sum(-1)
    endpoint[rows, choices] = 0.
    return message, (hit_probability * solver.times).sum(-1), endpoint


@torch.no_grad()
def inferred_paths(model, batch):
    """Posterior endpoint means of all eight diffusions given real T and choice."""
    belief = model.belief(batch.value_indices, batch.fixations, batch.lengths)
    drift = model.race_drifts(belief)
    n, steps = batch.fixations.shape
    rows = torch.arange(n)
    solver, boundary = model.race, model.boundary
    evidence = drift.new_full((n, steps + 2, 8), torch.nan)
    times = drift.new_full((n, steps + 2), torch.nan)
    evidence[:, 0], times[:, 0] = 0., 0.
    forward = drift.new_zeros((n, steps, 8, len(solver.grid)))
    mass, _, _ = solver.start(drift[:, 0], boundary)
    if steps:
        forward[:, 0] = mass
    for step in range(1, steps):
        index = (batch.lengths > step).nonzero().flatten()
        if len(index):
            mass[index] = solver.propagate(mass[index], drift[index, step])
            forward[index, step] = mass[index]
    terminal_drift = drift[rows, batch.lengths]
    message, duration, endpoint = terminal_statistics(solver, mass, terminal_drift, solver.grid, batch.choices)
    zero = batch.lengths == 0
    if zero.any():
        _, duration[zero], endpoint[zero] = terminal_statistics(solver,
            mass.new_ones((int(zero.sum()), 8, 1)), terminal_drift[zero], boundary.reshape(1), batch.choices[zero])
    for step in range(steps, 0, -1):
        index = (batch.lengths >= step).nonzero().flatten()
        if not len(index):
            continue
        posterior = forward[index, step - 1] * message[index]
        posterior = posterior / posterior.sum(-1, keepdim=True)
        evidence[index, step] = boundary - (posterior * solver.grid).sum(-1)
        times[index, step] = step
        if step > 1:
            previous = backward_step(solver, drift[index, step - 1].reshape(-1),
                                     message[index].reshape(-1, len(solver.grid))).reshape_as(message[index])
            message[index] = previous / previous.max(-1, keepdim=True).values.clamp_min(1e-300)
    evidence[rows, batch.lengths + 1] = boundary + endpoint
    times[rows, batch.lengths + 1] = batch.lengths + duration
    return dict(evidence=evidence.numpy(), times=times.numpy(), lengths=batch.lengths.numpy(),
                choices=batch.choices.numpy(), truncated=np.zeros(n, dtype=bool))


def simulation_paths(simulation):
    return dict(evidence=np.concatenate((np.zeros((len(simulation.lengths), 1, 8)), simulation.evidence), 1),
        times=np.column_stack((np.zeros(len(simulation.lengths)), simulation.decision_times)),
        lengths=simulation.lengths, choices=simulation.choices, truncated=simulation.truncated)


def path_signals(evidence, choices):
    chosen = evidence[np.arange(len(choices))[:, None], np.arange(evidence.shape[1])[None], choices[:, None]]
    unchosen = (evidence.sum(-1) - chosen) / (evidence.shape[-1] - 1)
    return np.stack((chosen, unchosen), -1)


def aligned_summary(runs, boundary, grid, alignment, group=None):
    """Pool seed replicates, clustering the descriptive SEM by paired task."""
    totals = np.zeros((len(runs[0]['lengths']), len(grid), 2))
    counts = np.zeros(totals.shape[:2], dtype=int)
    for part in runs:
        valid = ~part['truncated']
        if group is not None:
            valid &= part['lengths'] // GROUP_WIDTH == group
        signals = path_signals(part['evidence'], part['choices']) / boundary
        for index in np.flatnonzero(valid):
            size = part['lengths'][index] + 2
            time = part['times'][index, :size].copy()
            if alignment == 'stop':
                time -= time[-1]
            values = np.column_stack([np.interp(grid, time, signals[index, :size, column],
                                               left=np.nan, right=np.nan) for column in range(2)])
            use = np.isfinite(values[:, 0])
            totals[index, use] += values[use]
            counts[index, use] += 1
    count = counts.sum(0)
    tasks = (counts > 0).sum(0)
    mean = np.divide(totals.sum(0), count[:, None], out=np.full((len(grid), 2), np.nan), where=count[:, None] > 0)
    residual = totals - counts[:, :, None] * np.nan_to_num(mean)
    correction = np.divide(tasks, tasks - 1, out=np.zeros(len(grid)), where=tasks > 1)
    sem = np.divide(np.sqrt((residual ** 2).sum(0) * correction[:, None]), count[:, None],
                    out=np.full_like(mean, np.nan), where=(tasks[:, None] > 1) & (count[:, None] > 0))
    rows = []
    for column, signal in enumerate(['Chosen', 'Unchosen']):
        rows.extend(dict(x=float(x), signal=signal, mean=float(m), sem=float(s),
                         samples=int(n), tasks=int(k))
                    for x, m, s, n, k in zip(grid, mean[:, column], sem[:, column], count, tasks))
    return pd.DataFrame(rows)


def available_datasets():
    rows = []
    for dataset in DATASETS:
        ready = True
        for root in SOURCES.values():
            path = fit_path(root / 'history/data', dataset)
            ready &= path.exists() and joblib.load(path).get('evaluation_stage') == 'test_finalized'
            for seed in SEEDS:
                sample = simulation_path(root / 'history/data', dataset, seed=seed)
                ready &= sample.exists() and sample.with_name(f'adaptive_state_seed-{seed}.joblib').exists()
        rows.append(dict(dataset=dataset, ready=bool(ready)))
    return pd.DataFrame(rows)


def analyze_dataset(dataset, destination=DESTINATION):
    torch.set_num_threads(1)
    frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, 2.4)
    folder = destination / 'trajectories' / dataset
    folder.mkdir(parents=True, exist_ok=True)
    for name, root in SOURCES.items():
        path = fit_path(root / 'history/data', dataset)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cache = folder / f"{name.lower().replace(' ', '_')}.joblib"
        if cache.exists() and joblib.load(cache)['checkpoint_sha256'] == digest:
            continue
        model, geometry, record = load_model(path, 'cpu')
        if record['evaluation_stage'] != 'test_finalized':
            raise ValueError('Contrast analysis requires completed TEST evaluation and simulation.')
        prepared = load_dataset(dataset, record['config'], split={'analysis': frame.trial_uid.to_list()})
        batch = make_tensors(prepared, record['config'], 'cpu')['analysis']
        parts = [inferred_paths(model, batch.select(slice(start, start + 16))) for start in range(0, len(frame), 16)]
        trajectories = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        joblib.dump(dict(checkpoint_sha256=digest, checkpoint=str(path), trial_uid=frame.trial_uid.to_numpy(),
            boundary=float(model.boundary), best_epoch=record['best_epoch'], trajectories=trajectories), cache, compress=3)
        print(json.dumps(dict(dataset=dataset, model=name, posterior_trials=len(frame))), flush=True)
    return dataset


def plot_comparison(table, conditions, group_name, model, folder, group, *, colors=None):
    colors = COLORS if colors is None else colors
    fig = plt.figure(figsize=(15, 11))
    layout = fig.add_gridspec(4, 2, height_ratios=[3., .65, 3., .65], left=.09, right=.98,
                             bottom=.18, top=.82, hspace=.32, wspace=.15)
    axes = [[fig.add_subplot(layout[2 * row, col]) for col in range(2)] for row in range(2)]
    count_axes = [[fig.add_subplot(layout[2 * row + 1, col], sharex=axes[row][col])
                   for col in range(2)] for row in range(2)]
    limits = []
    for row, source in enumerate(['Observed', 'Simulated']):
        for col, alignment in enumerate(['onset', 'stop']):
            ax, count_ax = axes[row][col], count_axes[row][col]
            for contrast in conditions:
                part = table[(table.source == source) & (table.alignment == alignment) & (table.contrast == contrast)]
                for signal, style in [('Chosen', '-'), ('Unchosen', '--')]:
                    curve = part[part.signal == signal].copy()
                    minimum = max(10, math.ceil(.05 * curve.tasks.max()))
                    curve = curve[curve.tasks >= minimum]
                    if curve.empty:
                        continue
                    ax.plot(curve.x, curve['mean'], style, color=colors[contrast], lw=2)
                    if signal == 'Chosen':
                        ax.fill_between(curve.x, curve['mean'] - curve['sem'], curve['mean'] + curve['sem'],
                                        color=colors[contrast], alpha=.10, linewidth=0)
                        count_ax.plot(curve.x, curve.tasks, color=colors[contrast], lw=1.2)
                    limits.extend([float((curve['mean'] - curve['sem']).min()), float((curve['mean'] + curve['sem']).max())])
            ax.axhline(1., color='#555555', ls=':', lw=1.3)
            ax.axhline(0., color='#999999', lw=.6)
            if alignment == 'stop':
                ax.axvline(0., color='#777777', lw=.8)
            if row == 0:
                ax.set_title('Exploration onset aligned' if col == 0 else 'STOP aligned', fontsize=12)
            if col == 0:
                ax.set_ylabel(('Observed sequences: posterior mean' if row == 0 else 'Simulated sequences: sampled evidence')
                              + '\nEvidence / boundary')
                count_ax.set_ylabel('N tasks', fontsize=9)
            count_ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
            count_ax.tick_params(labelsize=9)
            count_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            count_ax.set_ylim(bottom=0)
            if row == 1:
                count_ax.set_xlabel('Decision intervals from exploration onset' if col == 0 else 'Decision intervals relative to STOP')
            for axis in [ax, count_ax]:
                axis.spines[['top', 'right']].set_visible(False)
                axis.grid(alpha=.12)
            ax.tick_params(labelbottom=False)
    for row in range(2):
        for col in range(2):
            axes[row][col].set_ylim(min(-.2, min(limits) - .1), max(1.15, max(limits) + .1))
    for col in range(2):
        left = min(axes[row][col].get_xlim()[0] for row in range(2)) if col == 1 else 0.
        right = max(axes[row][col].get_xlim()[1] for row in range(2)) if col == 0 else 0.
        for row in range(2):
            axes[row][col].set_xlim(left, right)
    suffix = 'All fixation counts' if group is None else f'Fixation count {2 * group}–{2 * group + 1}'
    fig.suptitle(f'Evidence accumulation · {group_name} · {model}', fontsize=15, y=.98)
    fig.text(.5, .942, suffix, ha='center', fontsize=11)
    labels = [Line2D([], [], color=colors[c], lw=2,
                     label=f"{'Reference' if c == 'reference' else f'c={c}'}  (B={conditions[c]['boundary']:.2f})")
              for c in conditions]
    fig.legend(handles=labels, loc='upper center', bbox_to_anchor=(.5, .923), ncol=len(conditions), frameon=False, fontsize=10)
    fig.legend(handles=[Line2D([], [], color='#333333', lw=2, label='Final chosen path'),
                        Line2D([], [], color='#333333', lw=2, ls='--', label='Mean of seven unchosen paths')],
               loc='upper center', bbox_to_anchor=(.5, .886), ncol=2, frameon=False, fontsize=10)
    fig.text(.09, .105, 'Shading: ±1 task-clustered SEM of the chosen-path mean, conditional on fitted parameters; three simulation seeds.\n'
             'Counts show contributing tasks; samples change along both time axes. Curves require ≥10 tasks and ≥5% of peak support.\n'
             'Observed evidence is inferred using real stopping interval and choice; terminal boundary hits are imposed, not independent validation.\n'
             'Time is in decision intervals, not seconds. Lines interpolate endpoints; observed terminal time uses its conditional mean.',
             fontsize=8, va='top')
    folder.mkdir(parents=True, exist_ok=True)
    stem = '1_contrast_evidence_alignment' if group is None else f'fixations_{2 * group:02d}-{2 * group + 1:02d}'
    fig.savefig(folder / f'{stem}.png', dpi=180)
    fig.savefig(folder / f'{stem}.pdf')
    plt.close(fig)


def refresh(destination=DESTINATION):
    """Refresh figures from available finalized caches, without rerunning inference."""
    destination.mkdir(parents=True, exist_ok=True)
    ready = available_datasets()
    ready.to_csv(destination / 'dataset_status.csv', index=False)
    report = []
    for group_name, prefix in GROUPS.items():
        for model, root in SOURCES.items():
            conditions, rows, summaries = {}, [], []
            for contrast in CONTRASTS:
                dataset = f'{prefix}-c{contrast}_dedup'
                cache = destination / 'trajectories' / dataset / f"{model.lower().replace(' ', '_')}.joblib"
                if not cache.exists() or not bool(ready.set_index('dataset').loc[dataset, 'ready']):
                    continue
                saved = joblib.load(cache)
                observed = saved['trajectories']
                simulations = []
                for seed in SEEDS:
                    path = simulation_path(root / 'history/data', dataset, seed=seed)
                    frame = joblib.load(path)
                    np.testing.assert_array_equal(saved['trial_uid'], frame.trial_uid)
                    simulations.append(simulation_paths(joblib.load(path.with_name(f'adaptive_state_seed-{seed}.joblib'))))
                conditions[contrast] = dict(boundary=saved['boundary'], checkpoint=saved['checkpoint'],
                    sha256=saved['checkpoint_sha256'], best_epoch=saved['best_epoch'])
                end = max(float(part['times'][np.arange(len(part['lengths'])), part['lengths'] + 1].max())
                          for part in [observed, *simulations])
                grid = np.arange(0., math.ceil(end * 4) / 4 + .01, .25)
                maximum = max(int(part['lengths'].max()) for part in [observed, *simulations])
                for group in [None, *range(maximum // GROUP_WIDTH + 1)]:
                    for source, runs in [('Observed', [observed]), ('Simulated', simulations)]:
                        included = [~part['truncated'] & ((part['lengths'] // GROUP_WIDTH == group) if group is not None else True)
                                    for part in runs]
                        tasks = np.stack(included).any(0).sum()
                        summaries.append(dict(contrast=contrast, source=source, group=-1 if group is None else group,
                            samples=sum(int(use.sum()) for use in included), tasks=int(tasks),
                            truncated=sum(int((part['truncated'] & ((part['lengths'] // GROUP_WIDTH == group)
                                          if group is not None else True)).sum()) for part in runs)))
                        for alignment, axis in [('onset', grid), ('stop', -grid[::-1])]:
                            table = aligned_summary(runs, saved['boundary'], axis, alignment, group)
                            rows.append(table.assign(contrast=contrast, source=source, alignment=alignment,
                                                     group=-1 if group is None else group))
            if len(conditions) < 2:
                continue
            table, counts = pd.concat(rows, ignore_index=True), pd.DataFrame(summaries)
            folder = destination / group_name.lower().replace(' ', '_') / model.lower().replace(' ', '_')
            folder.mkdir(parents=True, exist_ok=True)
            table.to_csv(folder / 'aligned_evidence.csv', index=False)
            counts.to_csv(folder / 'sample_counts.csv', index=False)
            pd.DataFrame([dict(contrast=c, **values) for c, values in conditions.items()]).to_csv(folder / 'conditions.csv', index=False)
            plotted = []
            for group in sorted(table.group.unique()):
                use = conditions
                if group >= 0:
                    supported = counts[(counts.group == group) & (counts.source == 'Observed') & (counts.tasks >= 20)]
                    use = {c: values for c, values in conditions.items() if c in supported.contrast.to_list()}
                    if len(use) < 2:
                        continue
                plot_comparison(table[table.group == group], use, group_name, model,
                                folder if group == -1 else folder / 'by_length', None if group == -1 else group)
                plotted.append(int(group))
            info = dict(group=group_name, model=model, contrasts=list(conditions), seeds=list(SEEDS),
                groups_plotted=plotted, group_width=GROUP_WIDTH, sources=conditions,
                evidence='Chosen path versus mean of seven unchosen paths, divided by fitted boundary.',
                alignment='Onset and STOP alignment; no duration warping or extrapolation.',
                uncertainty='±1 task-clustered SEM; no latent- or parameter-uncertainty interval.',
                interpretation='Observed trajectories condition on real T and choice. Boundary convergence is imposed.',
                references=['https://doi.org/10.1038/nn.2123', 'https://doi.org/10.1523/JNEUROSCI.5752-11.2012'])
            (folder / 'analysis.json').write_text(json.dumps(info, indent=2) + '\n')
            report.append(dict(group=group_name, model=model, contrasts=list(conditions), figures=len(plotted)))
    (destination / 'status.json').write_text(json.dumps(dict(figures=report,
        pending=ready.loc[~ready.ready, 'dataset'].to_list()), indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DESTINATION)
    parser.add_argument('--max-workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ready = available_datasets()
    datasets = ready.loc[ready.ready, 'dataset'].to_list()
    print(json.dumps(dict(ready=datasets, pending=ready.loc[~ready.ready, 'dataset'].to_list())), flush=True)
    with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context('spawn')) as pool:
        for result in pool.map(analyze_dataset, datasets, [args.output] * len(datasets)):
            print(json.dumps(dict(completed=result)), flush=True)
    print(json.dumps(refresh(args.output)), flush=True)


if __name__ == '__main__':
    main()
