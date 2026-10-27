"""Plot, audit and simulate the retained F8-8 fixed-boundary diffusion race."""

import argparse
from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.spatial.distance import jensenshannon
import torch

from uncertainty.bayesian_dynamic_decision.adaptive_race import BoundarySimulation, simulate_adaptive_race
from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASETS, DATA_DIR, DATASET_PATHS, evaluate_prediction, fit_path, load_dataset,
    make_tensors, predict, save_result, select_trials, simulation_path,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import (
    GLOBAL_BLOCKS, heatmap_weights, matrix, plot_observation, plot_predictions,
    plot_stop_probabilities, row_normalized, save, subplots,
)
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import (
    DATASET, OUTPUT, build_model, load_model, state_copy,
)
COLORS = ['#315b8a', '#a66e29', '#397c5b']


def plot_training(record, root):
    history = pd.DataFrame(record['history'])
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    panels = [('validation_selection_score', 'Validation predictive NLL'),
              ('validation_terminal_stop_top1', 'Terminal STOP top1'),
              ('validation_choice_top1', 'Choice top1'), ('q_near', 'Foveal accuracy'),
              ('boundary', 'Initial boundary'), ('history_weight', 'History correction')]
    for ax, (key, title) in zip(axes.flat, panels):
        measured = history.dropna(subset=[key])
        ax.plot(measured.epoch, measured[key], color=COLORS[1])
        ax.axvline(record['best_epoch'], color='gray', ls=':', lw=1)
        ax.set(title=title, xlabel='Epoch')
        ax.grid(alpha=.15)
    for ax in axes[0, 1:]:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, root / 'figs' / record['dataset'] / '1.6_training_history.png',
         f"Candidate {record['experiment']}; dotted line marks validation-selected epoch.")


def plot_drift_weights(model, output, note=None):
    hidden = model.drift_encoder[0]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout='constrained')
    arrays = [hidden.weight.detach().cpu().numpy()[:, :14],
              hidden.weight.detach().cpu().numpy()[:, 14:],
              model.drift_head.weight.detach().cpu().numpy()]
    for ax, values, title in zip([axes[0, 0], axes[0, 1], axes[1, 0]], arrays,
                                 ['Node value to hidden', 'Node entropy to hidden', 'Hidden to path score']):
        limit = max(float(abs(values).max()), 1e-12)
        handle = ax.imshow(values, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        ax.set(title=title, xlabel='Input unit', ylabel='Output unit')
        figure.colorbar(handle, ax=ax, shrink=.8)
    axes[1, 1].bar(np.arange(1, 9), model.drift_head.bias.detach().cpu().numpy())
    axes[1, 1].set(title='Path score bias', xlabel='Path', ylabel='Bias')
    save(figure, output / '2.3_drift_readout_weights.png', note)
    figure, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    weights = model.drift_encoder[2].weight.detach().cpu().numpy()
    limit = max(float(abs(weights).max()), 1e-12)
    handle = ax.imshow(weights, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
    ax.set(title='Hidden layer transition', xlabel='First hidden unit', ylabel='Second hidden unit')
    figure.colorbar(handle, ax=ax, shrink=.8)
    save(figure, output / '2.6_hidden_layer_transition.png')


def plot_prediction_comparison(records, output, note='Identical TEST trials; validation-selected checkpoint; first-passage STOP and choice.'):
    rows = []
    for name, record in records.items():
        for subset in ('train', 'validation', 'test'):
            rows.append(dict(model=name, subset=subset, parameters=record['parameter_count'],
                epochs=record['epochs'], best_epoch=record['best_epoch'],
                **{key: record[subset][key] for key in ('fixation_top1', 'stop_top1', 'terminal_stop_top1',
                                                      'choice_top1', 'selection_score', 'stopping_time_nll_mean')}))
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout='constrained')
    test = table[table.subset == 'test']
    for ax, key, title in zip(axes, ['fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1'],
                             ['Fixation top1', 'Overall STOP/continue top1', 'Terminal STOP top1', 'Choice top1']):
        bars = ax.bar(np.arange(len(test)), test[key], color=COLORS[:len(test)])
        ax.bar_label(bars, labels=[f'{v * 100:.1f}' for v in test[key]], padding=4, fontsize=9)
        ax.set(xticks=np.arange(len(test)), xticklabels=[name.replace(' ', '\n') for name in test.model],
               ylim=(0, 1), title=title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, output / '1.3_prediction_comparison.png', note)
    return table

def plot_counts(counts, output, note='All paired legal tasks; stochastic simulation; max_fixations=30.', *, figure=None):
    x = np.arange(max(int(v.max()) for v in counts.values()) + 1)
    fig, axes = subplots(1, 3, figsize=(15, 4.5), layout='constrained', figure=figure)
    rows = []
    for (name, values), color in zip(counts.items(), ['#333333'] + COLORS):
        probability = np.bincount(values, minlength=len(x)) / len(values)
        for ax, y in zip(axes, [probability, [(values >= t).mean() for t in x], np.cumsum(probability)]):
            ax.plot(x, y, 'o-' if name == 'Real' else 'o--', color=color, ms=3, label=name)
        rows.append(dict(model=name, mean=float(values.mean()), sd=float(values.std()),
            short_le_4=float((values <= 4).mean()), tail_ge_10=float((values >= 10).mean()),
            **distribution_distances(counts['Real'], values), trials=len(values)))
    for ax, title in zip(axes, ['Fixation count distribution', 'Survival', 'Cumulative distribution']):
        ax.set(title=title, xlabel='Fixation count', ylabel='Proportion')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(frameon=False, fontsize=9)
    save(fig, output / '3.1_fixation_count_comparison.png', note)
    return pd.DataFrame(rows)

def distribution_distances(real, simulated):
    size = max(int(real.max()), int(simulated.max())) + 1
    p = np.bincount(real, minlength=size) / len(real)
    q = np.bincount(simulated, minlength=size) / len(simulated)
    return dict(wasserstein=float(wasserstein_distance(real, simulated)),
                total_variation=float(abs(p - q).sum() / 2),
                jensen_shannon=float(jensenshannon(p, q) ** 2))


@torch.no_grad()
def numerical_audit(model, record, prepared, device):
    batch = make_tensors(prepared, record['config'], device)['validation']
    coarse = predict(model, batch, 64)
    config = deepcopy(record['config'])
    config['model']['adaptive_race'].update(grid_size=769, max_distance=80., quadrature_order=96)
    fine = build_model(config, prepared['geometry']).to(device).eval()
    state = fine.state_dict()
    state.update({k: v for k, v in model.state_dict().items() if not k.startswith('race.')})
    fine.load_state_dict(state)
    reference = predict(fine, batch, 16)
    active = np.arange(coarse.stop_probabilities.shape[1])[None] <= batch.lengths.cpu().numpy()[:, None]
    stop_error = float(abs(coarse.stop_probabilities - reference.stop_probabilities)[active].max())
    choice_error = float(abs(coarse.choice_probabilities - reference.choice_probabilities).max())
    solver, tail = model.race, 0.
    for start in range(0, len(batch.lengths), 64):
        part = batch.select(slice(start, start + 64))
        belief = model.belief(part.value_indices, part.fixations, part.lengths)
        drift = model.race_drifts(belief)
        a, v = model.boundary, drift[:, 0]
        omitted = torch.special.ndtr(a - v - solver.max_distance)
        omitted = omitted - (2 * v * a + torch.special.log_ndtr(-solver.max_distance - a - v)).exp()
        conditional = omitted.clamp_min(0.) / solver.survival(a, v, v.new_tensor(1.))
        tail = max(tail, float(conditional.max()))
        mass, _, _ = solver.start(v, model.boundary)
        lengths = part.lengths.cpu()
        for step in range(1, drift.shape[1]):
            index = (lengths >= step).nonzero().flatten().to(device)
            if len(index):
                tail = max(tail, float(solver.tail_mass(mass[index], drift[index, step]).max()))
                mass = mass.index_copy(0, index, solver.propagate(mass[index], drift[index, step]))
    return dict(validation_trials=len(batch.lengths), max_stop_error=stop_error, max_choice_error=choice_error,
        max_tail_fraction=tail, reference=config['model']['adaptive_race'],
        passed=bool(stop_error < .005 and choice_error < .005 and tail < 1e-6))


def plot_weights(record, output):
    weights = record['state_dict']['fixation_head.weight'].T
    fig, axes = plt.subplots(3, 1, figsize=(7, 11), layout='constrained')
    for ax, (name, block, labels) in zip(axes, GLOBAL_BLOCKS):
        handle = heatmap_weights(ax, weights[block], name, np.arange(1, 15), labels,
                                 float(abs(weights).max()))
        fig.colorbar(handle, ax=ax, shrink=.8)
    save(fig, output / '2.4_fixation_weights.png')


def plot_memory(record, model, output, *, figure=None):
    history = pd.DataFrame(record['history'])
    retention = float(model.belief.memory_retention.detach())
    fig, axes = subplots(1, 2, figsize=(11, 4.5), layout='constrained', figure=figure)
    axes[0].plot(history.epoch, history.memory_retention, color=COLORS[1])
    axes[0].axvline(record['best_epoch'], color='gray', ls=':')
    axes[0].set(title='Learned memory retention', xlabel='Epoch', ylabel='Retention per fixation')
    age = np.arange(31)
    axes[1].plot(age, np.ones_like(age), '--', color=COLORS[0], label='No forgetting')
    axes[1].plot(age, retention ** age, color=COLORS[1], label=f'Fitted retention: {retention:.6f}')
    axes[1].set(title='Memory decay without new observations', xlabel='Fixations elapsed',
                ylabel='Remaining deviation from prior', ylim=(0, 1.05))
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=.15)
    save(fig, output / '2.7_memory_retention.png',
         'Forgetting precedes each observation; this curve excludes refresh from central or peripheral vision.')


def revisit_opportunities(sequences):
    """Among continue states, count each previously visited node as an opportunity."""
    size = max(map(len, sequences), default=0) + 1
    hits, opportunities = np.zeros(size), np.zeros(size)
    for sequence in sequences:
        last_seen = {}
        for step, target in enumerate(sequence):
            for node, previous in last_seen.items():
                lag = step - previous
                opportunities[lag] += 1
                hits[lag] += target == node
            last_seen[target] = step
    probability = np.divide(hits, opportunities, out=np.full(size, np.nan), where=opportunities > 0)
    return pd.DataFrame(dict(lag=np.arange(size), returns=hits,
                             opportunities=opportunities, probability=probability)).iloc[1:]


def plot_revisits(frame, sources, seeds, output, destination, dataset=DATASET):
    tables = [revisit_opportunities(frame.fixation_seq).assign(model='Real', seed=-1)]
    for name, source in sources.items():
        for seed in seeds:
            generated = joblib.load(simulation_path(source, dataset, seed=seed))
            np.testing.assert_array_equal(frame.trial_uid, generated.trial_uid)
            tables.append(revisit_opportunities(generated.fixation_seq).assign(model=name, seed=seed))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(destination / 'revisit_by_lag.csv', index=False)
    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    for name, color in zip(['Real', *sources], ['#333333', *COLORS]):
        part = table[(table.model == name) & (table.opportunities >= 50)]
        curve = part.groupby('lag').probability.agg(['mean', 'min', 'max'])
        ax.plot(curve.index, curve['mean'], 'o-', color=color, ms=4, label=name)
        if name != 'Real':
            ax.fill_between(curve.index, curve['min'], curve['max'], color=color, alpha=.12)
    ax.set(title='Return probability by memory age', xlabel='Fixations since last visit',
           ylabel='P(next fixation returns to node)')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.15)
    ax.legend(frameon=False)
    save(fig, output / '3.2_revisit_by_lag.png',
         'Continue states; denominator: previously visited node opportunities; bins need 50 opportunities.\n'
         'Shading: simulation-seed range. Lag also covaries with search history.')


def simulate_frame(frame, model, geometry, seed):
    device = next(model.parameters()).device
    values = torch.tensor(np.stack(frame.node_values), dtype=torch.long, device=device) - 1
    parts = [simulate_adaptive_race(model, values[start:start + 256], max_fixations=30, seed=seed + start)
             for start in range(0, len(frame), 256)]
    simulation = BoundarySimulation(**{f.name: np.concatenate([getattr(part, f.name) for part in parts])
                                      for f in fields(BoundarySimulation)})
    rows = frame.copy(deep=True)
    rows['fixation_seq'] = [tuple(seq[:n]) for seq, n in zip(simulation.fixations, simulation.lengths)]
    rows['chosen_path'] = [tuple(geometry.paths[index]) for index in simulation.choices]
    rewards = np.stack(frame.node_values)[:, geometry.paths - 1].sum(-1)
    rows['chosen_path_value'] = rewards[np.arange(len(rows)), simulation.choices]
    rows['optimal_path_value'] = rewards.max(-1)
    rows['optimal_path'] = [tuple(geometry.paths[index]) for index in rewards.argmax(-1)]
    rows['is_optimal'] = rows.chosen_path_value == rows.optimal_path_value
    rows['choice_valid'], rows['trial_error'] = True, 0
    return rows, simulation


def plot_evidence(frame, model, simulation, output, *, figure=None):
    fig, axes = subplots(2, 3, figsize=(15, 8), layout='constrained', figure=figure)
    for ax, count in zip(axes.flat, [3, 4, 6, 8, 10, 12]):
        indices = np.flatnonzero((simulation.lengths == count) & ~simulation.truncated)
        if not len(indices):
            ax.set_axis_off()
            continue
        index = indices[len(indices) // 2]
        times = np.r_[0., simulation.decision_times[index, :count + 1]]
        evidence = np.vstack((np.zeros(8), simulation.evidence[index, :count + 1]))
        boundary = np.r_[float(model.boundary.detach()), simulation.boundaries[index, :count + 1]]
        for path in range(8):
            winner = path == simulation.choices[index]
            ax.plot(times, evidence[:, path], color=plt.cm.tab10(path), alpha=1 if winner else .35,
                    lw=2.5 if winner else 1., label=f'Path {path + 1}')
        ax.plot(times, boundary, 'k--', lw=2, label='Boundary')
        ax.set(title=f'Trial {int(frame.iloc[index].trial_uid)}: {count} fixations',
               xlabel='Decision interval time', ylabel='Evidence')
    axes[0, 0].legend(ncol=3, fontsize=7, frameon=False)
    save(fig, output / '4.1_evidence_trajectories.png',
         'Sampled latent endpoints; first crossings are continuous; evidence lines join snapshots.')


def paired_comparison(reference, record):
    old = np.asarray(reference['test']['trial_terminal_stop_hits1'], dtype=float)
    new = np.asarray(record['test']['trial_terminal_stop_hits1'], dtype=float)
    np.testing.assert_array_equal(reference['test']['trial_ids'], record['test']['trial_ids'])
    rng = np.random.default_rng(1234)
    differences = []
    for _ in range(100):
        index = rng.integers(0, len(old), size=(100, len(old)))
        differences.extend((new[index] - old[index]).mean(1))
    return dict(terminal_accuracy_difference=float((new - old).mean()),
        paired_trial_bootstrap_95=np.quantile(differences, [.025, .975]).tolist(),
        note='Conditional on fitted models; excludes training-seed uncertainty and repeated exploratory model selection')


def plot_stop_by_length(records, output, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    rows = []
    for name, record in records.items():
        metrics = record['test']
        lengths = np.asarray(metrics['trial_fixation_count'])
        hits = np.asarray(metrics['trial_terminal_stop_hits1'])
        probability = np.exp(-np.asarray(metrics['trial_terminal_stop_nll']))
        x, accuracy, mean_probability = [], [], []
        for count in np.unique(lengths):
            select = lengths == count
            row = dict(model=name, fixations=int(count), trials=int(select.sum()),
                terminal_top1=float(hits[select].mean()), mean_stop_probability=float(probability[select].mean()))
            rows.append(row)
            if row['trials'] >= 10:
                x.append(count)
                accuracy.append(row['terminal_top1'])
                mean_probability.append(row['mean_stop_probability'])
        axes[0].plot(x, accuracy, 'o-', ms=4, label=name)
        axes[1].plot(x, mean_probability, 'o-', ms=4, label=name)
    for ax, title in zip(axes, ['Terminal STOP top1', 'Mean terminal STOP probability']):
        ax.set(title=title, xlabel='Observed fixation count', ylabel='Proportion', ylim=(0, 1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False)
    axes[1].axhline(.5, color='gray', ls=':', lw=1)
    save(fig, output / '1.5_terminal_stop_by_length.png',
         'Post-hoc grouping by observed length; bins with fewer than 10 TEST trials omitted from curves, retained in CSV.')
    pd.DataFrame(rows).to_csv(destination / 'terminal_stop_by_length.csv', index=False)


def refine_for_evaluation(model, record, prepared, path, device, previous_audit):
    """Refine the solver once before TEST, without refitting or reselecting epochs."""
    if 'test' in record:
        raise ValueError('Numerical refinement must precede TEST evaluation.')
    config = deepcopy(record['config'])
    settings = config['model']['adaptive_race']
    settings.update(grid_size=2 * settings['grid_size'] - 1,
                    quadrature_order=2 * settings['quadrature_order'])
    refined = build_model(config, prepared['geometry']).to(device).eval()
    state = refined.state_dict()
    state.update({k: v for k, v in model.state_dict().items() if not k.startswith('race.')})
    refined.load_state_dict(state)
    view = dict(record, config=config)
    audit = numerical_audit(refined, view, prepared, device)
    if not audit['passed']:
        raise RuntimeError(f'Numerical refinement still failed before TEST: {audit}')
    batch = make_tensors(prepared, config, device)['validation']
    prediction = predict(refined, batch, config['training']['batch_size'])
    part = prepared['subsets']['validation']
    validation = evaluate_prediction(prediction, part['trials'], prepared['geometry'], part['sessions'])
    previous = deepcopy(record['config'])
    backup = path.with_name(f"checkpoint_grid{previous['model']['adaptive_race']['grid_size']}.joblib")
    save_result(backup, record)
    change = dict(previous=previous['model']['adaptive_race'], current=settings.copy(),
        parameters_unchanged=True, optimizer_steps_added=0, epoch_selection_repeated=False,
        selection_grid_size=previous['model']['adaptive_race']['grid_size'],
        original_validation_audit=previous_audit, refined_validation_audit=audit,
        reason='Pre-TEST numerical audit failed; one spatial and time-quadrature refinement')
    record.update(fitting_config=previous, config=config, state_dict=state_copy(refined),
                  validation=validation, numerical_refinement_after_fit=change)
    save_result(path, record)
    (path.parent / 'numerical_refinement.json').write_text(json.dumps(change, indent=2) + '\n')
    print(json.dumps(dict(stage='numerical_refinement', parameters_unchanged=True, audit=audit)), flush=True)
    return refined, record, audit


def finalize(root, device, seeds, dataset=DATASET):
    path = fit_path(root / 'history' / 'data', dataset, 1234)
    if path.with_suffix('.progress.joblib').exists():
        raise ValueError('Fit is still running; do not open TEST during checkpoint selection.')
    model, geometry, record = load_model(path, device)
    if record['stop_reason'] == 'running':
        raise ValueError('Complete the fitting phase before finalizing TEST.')
    prepared = load_dataset(dataset, record['config'], split={'validation': record['split']['validation']})
    audit = record['numerical_audit'] if 'test' in record else numerical_audit(model, record, prepared, device)
    if not audit['passed']:
        model, record, audit = refine_for_evaluation(model, record, prepared, path, device, audit)
    (path.parent / 'numerical_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    if 'test' not in record:
        for subset in ('train', 'test'):
            prepared = load_dataset(dataset, record['config'], split={subset: record['split'][subset]})
            values = make_tensors(prepared, record['config'], device)
            prediction = predict(model, values[subset], 128)
            part = prepared['subsets'][subset]
            record[subset] = evaluate_prediction(prediction, part['trials'], geometry, part['sessions'])
        record.update(numerical_audit=audit, evaluation_stage='test_finalized', parameters=model.parameters_summary())
        save_result(path, record)
        joblib.dump(prediction, path.parent / 'test_prediction.joblib', compress=3)
    else:
        prediction = joblib.load(path.parent / 'test_prediction.joblib')
    output = root / 'figs' / dataset
    output.mkdir(parents=True, exist_ok=True)
    prepared = load_dataset(dataset, record['config'], split={'test': record['split']['test']})
    plot_predictions(record['test'], dataset, output)
    plot_stop_probabilities(prediction, prepared['subsets']['test']['trials'], output)
    # Existing plot helper consumes probabilities, not their optimizer coordinates.
    observation = record.copy()
    observation['state_dict'] = record['state_dict'].copy()
    observation['state_dict']['belief.q_near'] = float(model.belief.q_near.detach())
    plot_observation(observation, output)
    note = f'Weights define current path scores; drift subtracts {float(model.history_weight):.3f} × previous score.'
    plot_drift_weights(model, output, note=note)
    plot_weights(record, output)
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    matrix(ax, row_normalized(record['test']['choice_confusion']), 'Choice prediction', 'Predicted', 'Observed')
    save(fig, output / '1.4_choice_confusion.png')
    name = f"DDM {record['experiment']}"
    forgetting = record['experiment'] == 'F8-8-forgetting'
    sources = {'Baseline': DATA_DIR}
    if forgetting:
        sources['DDM F8-8'] = OUTPUT / 'history/data'
    records = {label: joblib.load(fit_path(source, dataset, 1234)) for label, source in sources.items()}
    records[name] = record
    if forgetting:
        plot_memory(record, model, output)
    for old in records.values():
        assert old['split'] == record['split']
    table = plot_prediction_comparison(records, output,
        note='Same TEST trials; validation-selected F8-8 network; STOP and choice remain first-passage outcomes.')
    table.to_csv(path.parent / 'prediction_comparison.csv', index=False)
    plot_stop_by_length(records, output, path.parent)
    criteria = []
    for label, old in records.items():
        metrics = old['train']
        nll = sum(metrics[key] for key in ['fixation_nll', 'stop_nll', 'choice_nll'])
        k, n = old['parameter_count'], metrics['trial_count']
        criteria.append(dict(model=label, parameters=k, independent_trials=n, raw_train_nll=nll,
            aic=2 * k + 2 * nll, bic=k * np.log(n) + 2 * nll,
            interpretation='Descriptive only: validation-selected, regularized, fixation-normalized checkpoint is not an MLE'))
    pd.DataFrame(criteria).to_csv(path.parent / 'information_criteria.csv', index=False)
    comparison = {label: paired_comparison(old, record) for label, old in records.items() if label != name}
    (path.parent / 'paired_terminal_comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, 2.4)
    real = frame.fixation_seq.map(len).to_numpy()
    counts = {'Real': real}
    for label, source in sources.items():
        old = joblib.load(simulation_path(source, dataset, seed=1234))
        assert old.trial_uid.tolist() == frame.trial_uid.tolist()
        counts[label] = old.fixation_seq.map(len).to_numpy()
    seed_rows = []
    for seed in seeds:
        destination = simulation_path(root / 'history' / 'data', dataset, seed=seed)
        state_path = destination.with_name(f'adaptive_state_seed-{seed}.joblib')
        if destination.exists() and state_path.exists():
            simulation = joblib.load(state_path)
        else:
            generated, simulation = simulate_frame(frame, model, geometry, seed)
            destination.parent.mkdir(exist_ok=True)
            joblib.dump(generated, destination, compress=3)
            joblib.dump(simulation, state_path, compress=3)
        seed_rows.append(dict(seed=seed, mean=float(simulation.lengths.mean()), sd=float(simulation.lengths.std()),
            tail_ge10=float((simulation.lengths >= 10).mean()), truncation_fraction=float(simulation.truncated.mean()),
            **distribution_distances(real, simulation.lengths)))
        if seed == 1234:
            counts[name] = simulation.lengths
            plot_evidence(frame, model, simulation, output)
    distribution = plot_counts(counts, output,
        note='Same legal tasks, stochastic simulation, max30; continuous first passages determine STOP/path.')
    distribution.to_csv(path.parent / 'count_comparison.csv', index=False)
    pd.DataFrame(seed_rows).to_csv(path.parent / 'simulation_seed_check.csv', index=False)
    if forgetting:
        plot_revisits(frame, {'DDM F8-8': OUTPUT / 'history/data', name: root / 'history/data'},
                      seeds, output, path.parent, dataset)
        if root.resolve() == OUTPUT.with_name('bayesian_dynamic_decision_race_forgetting').resolve():
            from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.evidence_by_length import (
                DESTINATION, analyze_dataset,
            )
            analyze_dataset(dataset, 'all', DESTINATION)
            from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.evidence_by_contrast import (
                DATASETS as CONTRAST_DATASETS, analyze_dataset as analyze_contrast_dataset,
                refresh as refresh_contrast,
            )
            if dataset in CONTRAST_DATASETS:
                analyze_contrast_dataset(dataset)
                refresh_contrast()
    status = dict(stage='complete', dataset=dataset, experiment=record['experiment'], parameters=record['parameter_count'], epochs=record['epochs'],
        best_epoch=record['best_epoch'], test={k:record['test'][k] for k in
            ['selection_score', 'fixation_top1', 'stop_top1', 'terminal_stop_top1', 'choice_top1']},
        numerical_audit=audit, simulation_seeds=seed_rows, figures=len(list(output.glob('*.png'))))
    (path.parent / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(table[table.subset == 'test'].to_string(index=False))
    print(distribution.to_string(index=False))
    print(json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, default=DATASET)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--finalize', action='store_true', help='After model selection: audit, TEST, then simulation/plots.')
    parser.add_argument('--simulation-seeds', type=int, nargs='+', default=[1234, 1235, 1236])
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = fit_path(args.output / 'history/data', args.dataset, 1234)
    record = joblib.load(path)
    plot_training(record, args.output)
    if args.finalize:
        finalize(args.output, args.device, args.simulation_seeds, args.dataset)


if __name__ == '__main__':
    main()
