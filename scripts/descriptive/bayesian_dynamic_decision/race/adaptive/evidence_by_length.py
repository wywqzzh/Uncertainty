"""Compare chosen-path evidence in fixed two-fixation bins: 0–1, 2–3, ..."""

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
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.adaptive_race import simulate_adaptive_race
from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASETS, DATASET_PATHS, fit_path, load_dataset, make_tensors, select_trials, simulation_path,
)
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import OUTPUT, load_model

SOURCES = {'No forgetting': OUTPUT,
           'Forgetting': OUTPUT.with_name('bayesian_dynamic_decision_race_forgetting')}
DESTINATION = OUTPUT / 'batch/evidence_by_length'
GROUP_WIDTH = 2
STYLES = ['-', '--', '-.', ':']


def length_groups(lengths):
    return np.asarray(lengths) // GROUP_WIDTH


def group_labels(maximum):
    return [f'{start}-{start + GROUP_WIDTH - 1}' for start in range(0, int(maximum) + 1, GROUP_WIDTH)]


def terminal_message(solver, mass, drift, distance, choices):
    """Winner likelihood conditional on its starting distance, integrating hit time."""
    time = solver.times[None, None, :, None]
    a = distance[None, None, None, :]
    v = drift[:, :, None, None]
    survival = (mass[:, :, None, :] * solver.survival(a, v, time)).sum(-1)
    log_survival = survival.clamp_min(1e-300).log()
    rows = torch.arange(len(choices), device=choices.device)
    other = log_survival.sum(1) - log_survival[rows, choices]
    a = distance[None, None, :]
    time = solver.times[None, :, None]
    v = drift[rows, choices, None, None]
    log_density = a.clamp_min(1e-300).log() - .5 * math.log(2 * math.pi)
    log_density = log_density - 1.5 * time.log() - .5 * (a - v * time).square() / time
    log_joint = log_density + other[:, :, None] + solver.weights.log()[None, :, None]
    log_message = torch.logsumexp(log_joint, 1)
    message = (log_message - log_message.max(-1, keepdim=True).values).exp()
    chosen_mass = mass[rows, choices]
    log_time_mass = torch.logsumexp(log_joint + chosen_mass.clamp_min(1e-300).log()[:, None, :], -1)
    mean_time = (log_time_mass.softmax(-1) * solver.times).sum(-1)
    return message, mean_time


def backward_step(solver, drift, message):
    """Adjoint killed transition, using the filter's shared Gaussian kernel."""
    survival = solver.survival(solver.grid, drift[:, None], drift.new_tensor(1.))
    if float(drift.abs().max()) * solver.max_distance > 600.:
        kernel = solver.transition(drift)
        kernel *= (survival / kernel.sum(-1).clamp_min(1e-300))[:, :, None]
        return (kernel @ message[:, :, None]).squeeze(-1)
    tilt = (-drift[:, None] * (solver.grid - solver.max_distance / 2.)).exp()
    row_sum = tilt @ solver.zero_drift_kernel.T
    return ((tilt * message) @ solver.zero_drift_kernel.T) * survival / row_sum.clamp_min(1e-300)


@torch.no_grad()
def inferred_evidence(model, batch):
    """Smooth the chosen diffusion at interval endpoints given observed T and winner.

    Forward masses condition on survival. The backward message conditions on
    the observed winner in the terminal interval. These are latent posterior
    means, not measured evidence. A terminal hit equals B by construction.
    """
    beliefs = model.belief(batch.value_indices, batch.fixations, batch.lengths)
    drift = model.race_drifts(beliefs)
    n, steps = len(batch.lengths), batch.fixations.shape[1]
    rows = torch.arange(n)
    solver, boundary = model.race, model.boundary
    selected = drift.new_full((n, steps + 2), torch.nan)
    times = torch.full_like(selected, torch.nan)
    selected[:, 0], times[:, 0] = 0., 0.
    forward = drift.new_zeros((n, steps, len(solver.grid)))
    mass, _, _ = solver.start(drift[:, 0], boundary)
    if steps:
        forward[:, 0] = mass[rows, batch.choices]
    for step in range(1, steps):
        index = (batch.lengths > step).nonzero().flatten()
        if len(index):
            mass[index] = solver.propagate(mass[index], drift[index, step])
            forward[index, step] = mass[index, batch.choices[index]]
    terminal_drift = drift[rows, batch.lengths]
    message, duration = terminal_message(solver, mass, terminal_drift, solver.grid, batch.choices)
    zero = batch.lengths == 0
    if zero.any():
        _, duration[zero] = terminal_message(solver, mass.new_ones((int(zero.sum()), 8, 1)),
            terminal_drift[zero], boundary.reshape(1), batch.choices[zero])
    for step in range(steps, 0, -1):
        index = (batch.lengths >= step).nonzero().flatten()
        if not len(index):
            continue
        posterior = forward[index, step - 1] * message[index]
        posterior = posterior / posterior.sum(-1, keepdim=True)
        selected[index, step] = boundary - (posterior * solver.grid).sum(-1)
        times[index, step] = step
        if step > 1:
            v = drift[index, step - 1, batch.choices[index]]
            previous = backward_step(solver, v, message[index])
            message[index] = previous / previous.max(-1, keepdim=True).values.clamp_min(1e-300)
    selected[rows, batch.lengths + 1] = boundary
    times[rows, batch.lengths + 1] = batch.lengths + duration
    return dict(evidence=selected.numpy(), times=times.numpy(), lengths=batch.lengths.numpy(),
                choices=batch.choices.numpy(), truncated=np.zeros(n, dtype=bool))


def chosen_simulation(simulation):
    n, steps = simulation.evidence.shape[:2]
    evidence = simulation.evidence[np.arange(n)[:, None], np.arange(steps)[None], simulation.choices[:, None]]
    evidence = np.column_stack((np.zeros(n), evidence))
    times = np.column_stack((np.zeros(n), simulation.decision_times))
    return dict(evidence=evidence, times=times, lengths=simulation.lengths,
                choices=simulation.choices, truncated=simulation.truncated)


def sampled_evidence(model, values, seed):
    parts = [chosen_simulation(simulate_adaptive_race(model, values[start:start + 256],
             max_fixations=30, seed=seed + start)) for start in range(0, len(values), 256)]
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def trajectory_means(trajectories, labels, *, progress, seed):
    groups = length_groups(trajectories['lengths'])
    valid = ~trajectories['truncated']
    end = np.array([t[n + 1] for t, n in zip(trajectories['times'], trajectories['lengths'])])
    grid = np.linspace(0., 1., 101) if progress else np.arange(0., math.ceil(end.max() * 4) / 4 + .01, .25)
    values = np.full((len(groups), len(grid)), np.nan)
    for i in np.flatnonzero(valid):
        size = trajectories['lengths'][i] + 2
        time = trajectories['times'][i, :size]
        if progress:
            time = time / time[-1]
        values[i] = np.interp(grid, time, trajectories['evidence'][i, :size], right=np.nan)
    rows = []
    for group, name in enumerate(labels):
        part = values[(groups == group) & valid]
        count = np.isfinite(part).sum(0)
        total = np.nansum(part, 0)
        mean = np.divide(total, count, out=np.full(len(grid), np.nan), where=count > 0)
        rows.extend(dict(group=name, seed=seed, x=float(x), n=int(n), total=float(s), mean=float(m),
                         group_trials=len(part)) for x, n, s, m in zip(grid, count, total, mean))
    return pd.DataFrame(rows)


def plot_groups(table, summary, labels, boundaries, dataset, subset, destination, *, progress):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.18, top=.86, hspace=.28, wspace=.14)
    colors = plt.colormaps['viridis'](np.linspace(.05, .85, len(labels)))
    for row, model in enumerate(SOURCES):
        for col, source in enumerate(['Observed', 'Simulated']):
            ax = axes[row, col]
            part = table[(table.model == model) & (table.source == source)]
            counts = summary[(summary.model == model) & (summary.source == source)]
            for group, (label, color) in enumerate(zip(labels, colors)):
                curve = part[part.group == label].groupby('x')[['total', 'n']].sum()
                mean = curve.total / curve.n.replace(0, np.nan)
                n = int(counts.loc[counts.group == label, 'trials'].sum())
                if not progress:
                    mean = mean.where(curve.n >= max(10, math.ceil(.05 * n)))
                if n and mean.notna().any():
                    ax.plot(curve.index, mean, STYLES[group % len(STYLES)], color=color, lw=2,
                            label=f'T={label}, n={n}')
            ax.axhline(boundaries[model], color='#555555', ls=':', lw=1.3,
                       label=f'Boundary B={boundaries[model]:.2f}')
            title = 'Observed sequences: posterior mean' if source == 'Observed' else 'Simulated sequences: sampled evidence'
            ax.set_title(f'{model} · {title}', fontsize=10)
            ax.grid(alpha=.12)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=7, loc='lower right', ncol=2)
            if col == 0:
                ax.set_ylabel('Mean evidence of chosen path')
            if row == 1:
                ax.set_xlabel('Progress from onset to STOP' if progress else 'Decision interval time')
            if progress:
                ax.xaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(f'Chosen-path evidence by fixation count · {dataset}', fontsize=14, y=.97)
    fig.text(.5, .91, f'{subset.upper()} tasks; fixation-count bins: 0–1, 2–3, 4–5, ...; '
             'simulation pooled over 3 seeds; truncated simulations excluded.', ha='center', fontsize=9)
    note = ('Every included trial contributes at each progress point; small-n groups can be noisy (see legend).' if progress else
            'At each time, only trials still running contribute; curves need ≥10 trials and ≥5% of their group.')
    fig.text(.08, .09, note + '\nLinear interpolation joins interval endpoints; time is not seconds. '
             'Observed terminal time uses its conditional mean.\n'
             'Observed evidence is model-inferred, not measured. Terminal boundary hits are imposed by conditioning, '
             'not independent evidence for a DDM.', fontsize=8, va='top')
    name = '2_chosen_evidence_by_progress' if progress else '1_chosen_evidence_by_time'
    fig.savefig(destination / f'{name}.png', dpi=180)
    fig.savefig(destination / f'{name}.pdf')
    plt.close(fig)


def analyze_dataset(dataset, subset, destination):
    torch.set_num_threads(1)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    first = joblib.load(fit_path(OUTPUT / 'history/data', dataset))
    frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, 2.4)
    if subset != 'all':
        frame = frame.loc[frame.trial_uid.isin(first['split'][subset])].copy()
    real_lengths = frame.fixation_seq.map(len).to_numpy()
    output = destination / subset / dataset
    output.mkdir(parents=True, exist_ok=True)
    tables, summaries, boundaries, provenance = [], [], {}, {}
    saved_models = {}
    for name, root in SOURCES.items():
        path = fit_path(root / 'history/data', dataset)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cache_path = output / f"{name.lower().replace(' ', '_')}_trajectories.joblib"
        if cache_path.exists() and joblib.load(cache_path)['checkpoint_sha256'] == digest:
            saved = joblib.load(cache_path)
            record = joblib.load(path)
        else:
            model, geometry, record = load_model(path, 'cpu')
            if subset == 'all' and record.get('evaluation_stage') != 'test_finalized':
                raise ValueError('All-trial analysis must wait for TEST finalization.')
            if record['split'] != first['split']:
                raise ValueError('Models must use identical trial splits.')
            members = frame.trial_uid.to_list()
            prepared = load_dataset(dataset, record['config'], split={'analysis': members})
            batch = make_tensors(prepared, record['config'], 'cpu')['analysis']
            parts = [inferred_evidence(model, batch.select(slice(i, i + 32))) for i in range(0, len(members), 32)]
            observed = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            simulated = []
            for seed in [1234, 1235, 1236]:
                if subset == 'all':
                    source_path = simulation_path(root / 'history/data', dataset, seed=seed)
                    generated = joblib.load(source_path)
                    np.testing.assert_array_equal(frame.trial_uid, generated.trial_uid)
                    simulation = joblib.load(source_path.with_name(f'adaptive_state_seed-{seed}.joblib'))
                    simulated.append(chosen_simulation(simulation))
                else:
                    simulated.append(sampled_evidence(model, batch.value_indices, seed))
            saved = dict(checkpoint_sha256=digest, trial_uid=np.asarray(members), observed=observed,
                         simulated=simulated, boundary=float(model.boundary.detach()), seeds=[1234, 1235, 1236])
            joblib.dump(saved, cache_path, compress=3)
        boundaries[name] = saved['boundary']
        provenance[name] = dict(checkpoint=str(path), sha256=digest, best_epoch=record['best_epoch'],
                                evaluation_stage=record['evaluation_stage'], solver=record['config']['model']['adaptive_race'])
        saved_models[name] = saved
    maximum = int(real_lengths.max())
    for saved in saved_models.values():
        for part in [saved['observed'], *saved['simulated']]:
            maximum = max(maximum, int(part['lengths'].max()))
    labels = group_labels(maximum)
    for name, saved in saved_models.items():
        for source, trajectories, seed in [('Observed', saved['observed'], -1),
                *[('Simulated', part, seed) for part, seed in zip(saved['simulated'], saved['seeds'])]]:
            groups = length_groups(trajectories['lengths'])
            for group, group_name in enumerate(labels):
                use = (groups == group) & ~trajectories['truncated']
                summaries.append(dict(model=name, source=source, seed=seed, group=group_name,
                    trials=int(use.sum()), truncated=int(((groups == group) & trajectories['truncated']).sum()),
                    mean_fixations=float(trajectories['lengths'][use].mean()) if use.any() else np.nan))
            for progress in [False, True]:
                table = trajectory_means(trajectories, labels, progress=progress, seed=seed)
                tables.append(table.assign(model=name, source=source, alignment='progress' if progress else 'time'))
    table, summary = pd.concat(tables, ignore_index=True), pd.DataFrame(summaries)
    table.to_csv(output / 'trajectory_means.csv', index=False)
    summary.to_csv(output / 'length_groups.csv', index=False)
    for progress in [False, True]:
        plot_groups(table[table.alignment == ('progress' if progress else 'time')], summary,
                    labels, boundaries, dataset, subset, output, progress=progress)
    status = dict(dataset=dataset, subset=subset, trial_count=len(frame), group_width=GROUP_WIDTH,
        group_labels=labels,
        simulation_seeds=[1234, 1235, 1236], source=provenance,
        simulation_source='Saved full-task simulations' if subset == 'all' else 'Fresh CPU simulations on the same validation tasks',
        interpretation='Observed curves condition on real T and chosen path, not measured neural evidence; '
            'terminal boundary convergence is imposed, not independent confirmation.',
        absolute_time='At-risk means, changing cohort; interpolation of endpoints, not continuous Brownian trajectories',
        normalized_time='Fixed cohort, normalized using each trajectory endpoint time',
        output=str(output))
    (output / 'analysis.json').write_text(json.dumps(status, indent=2) + '\n')
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--subset', choices=['validation', 'all'], default='validation')
    parser.add_argument('--output', type=Path, default=DESTINATION)
    parser.add_argument('--max-workers', type=int, default=4)
    args = parser.parse_args()
    ready = []
    for dataset in args.datasets:
        paths = [fit_path(root / 'history/data', dataset) for root in SOURCES.values()]
        if all(path.exists() for path in paths):
            if args.subset == 'validation' or all(joblib.load(path).get('evaluation_stage') == 'test_finalized' for path in paths):
                ready.append(dataset)
    print(json.dumps(dict(ready=ready, pending=[name for name in args.datasets if name not in ready])), flush=True)
    with ProcessPoolExecutor(max_workers=args.max_workers, mp_context=get_context('spawn')) as pool:
        futures = [pool.submit(analyze_dataset, name, args.subset, args.output) for name in ready]
        for future in futures:
            print(json.dumps(future.result()), flush=True)


if __name__ == '__main__':
    main()
