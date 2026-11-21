"""Paired validation behavior and state analysis for a fitted unified-path model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import numpy as np
import pandas as pd
import torch

from scripts.descriptive.bayesian_dynamic_decision.common import DATASET_PATHS, select_trials
from scripts.descriptive.bayesian_dynamic_decision.mechanism.compute import (
    choice_rows, padded_fixations, summarize_stop_diagnostics, value_indices,
)
from scripts.descriptive.bayesian_dynamic_decision.mechanism.observable import (
    aggregate_curves, bootstrap_weights, event_tables, raw_curve,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.common import (
    OUTPUT, condition_snapshot, load_fitted_model,
)
from scripts.descriptive.bayesian_dynamic_decision.unified_path.mechanism_plot import (
    plot_condition, plot_parameters, plot_summary,
    stop_components,
)

CHECKPOINT = OUTPUT / 'two_term/xixi_bhv/forgetting/joint_seed-1234.joblib'
STATE_METRICS = ('node_entropy', 'path_entropy', 'information', 'policy_certainty', 'path_certainty',
                 'policy_confirmation_contribution', 'path_confirmation_contribution',
                 'stop_log_odds', 'chosen_probability')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def paired_frames(record, dataset, validation, seed):
    real = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset,
                         record['config']['data']['yaya_reveal_radius'])
    # The frozen split stores shuffled IDs; saved replay follows dataset order.
    ids = record['validation']['conditions'][dataset]['trial_ids']
    assert set(ids) == set(record['split'][dataset]['validation'])
    real = real.set_index('trial_uid').loc[ids].reset_index()
    simulated = joblib.load(validation / 'simulation' / dataset / f'stochastic_seed-{seed}.joblib')
    simulated = simulated.set_index('trial_uid').loc[ids].reset_index()
    assert real.trial_uid.is_unique and simulated.trial_uid.is_unique
    assert real.choice_valid.all() and simulated.choice_valid.all()
    np.testing.assert_array_equal(real.trial_uid, simulated.trial_uid)
    np.testing.assert_array_equal(np.stack(real.node_values), np.stack(simulated.node_values))
    return real, simulated


@torch.no_grad()
def state_table(frame, source, model, geometry, prediction=None):
    """Replay histories, retaining only states 0..T and the model's actual terms."""
    fixations, lengths = padded_fixations(frame)
    values = value_indices(frame, model.belief.value_levels.numpy())
    if prediction is None:
        beliefs = []
        for start in range(0, len(frame), 128):
            section = slice(start, start + 128)
            beliefs.append(model.belief(torch.as_tensor(values[section]),
                                       torch.as_tensor(fixations[section]),
                                       torch.as_tensor(lengths[section])).numpy())
        beliefs = np.concatenate(beliefs)
    else:
        beliefs = prediction.beliefs
    trial, step = np.nonzero(np.arange(beliefs.shape[1])[None] <= lengths[:, None])
    previous = np.column_stack((np.zeros(len(frame), dtype=int), fixations))[trial, step]
    chosen, _ = choice_rows(frame, geometry)
    rows = pd.DataFrame(dict(source=source, trial_uid=frame.trial_uid.to_numpy()[trial],
        session_id=frame.session_id.astype(str).to_numpy()[trial], length=lengths[trial],
        step=step, relative_step=step-lengths[trial], terminal=step == lengths[trial]))
    details = []
    for start in range(0, len(trial), 256):
        section = slice(start, start + 256)
        states = torch.as_tensor(beliefs[trial[section], step[section]])
        fixation = model.fixation_head(model.state_features(states, torch.as_tensor(previous[section])))
        decision = model.decision_values(states, fixation)
        rewards = decision['reward_distribution']
        _, node_entropy = model.belief.statistics(states)
        path_entropy = -(rewards * rewards.clamp_min(torch.finfo(rewards.dtype).tiny).log()).sum(-1) / np.log(16.)
        path_mean = rewards @ model.reward_levels
        index = torch.arange(len(states))
        selected = torch.as_tensor(chosen[trial[section]])
        mean = path_mean[index, selected]
        entropy_term = -model.entropy_weight * path_entropy[index, selected]
        score = decision['path_score'][index, selected]
        detail = dict(
            node_entropy=node_entropy.mean(-1).numpy(), path_entropy=path_entropy.mean(-1).numpy(),
            policy_certainty=decision['policy_certainty'].numpy(), path_certainty=decision['path_certainty'].numpy(),
            bias_contribution=np.full(len(states), float(model.stop_bias)),
            stop_log_odds=decision['stop_score'].numpy(),
            chosen_mean=mean.numpy(), chosen_entropy_term=entropy_term.numpy(),
            chosen_acceptance_term=((score-mean-entropy_term).numpy() if model.use_acceptance else np.zeros(len(states))),
            chosen_score=score.numpy(),
            chosen_probability=decision['choice_probability'][index, selected].numpy())
        for key, value in decision.items():
            if key.endswith('_term'):
                detail[key.removesuffix('_term')+'_contribution'] = value.numpy()
        if 'policy_certainty' in decision:
            detail['policy_certainty'] = decision['policy_certainty'].numpy()
        if 'path_certainty' in decision:
            detail['path_certainty'] = decision['path_certainty'].numpy()
        details.append(pd.DataFrame(detail))
        if prediction is not None:
            expected = (prediction.stop_log_probabilities[..., 1]-prediction.stop_log_probabilities[..., 0])
            np.testing.assert_allclose(decision['stop_score'].numpy(), expected[trial[section], step[section]],
                                       atol=3e-12, rtol=0)
            terminal = step[section] == lengths[trial[section]]
            np.testing.assert_allclose(decision['choice_probability'].numpy()[terminal],
                                       prediction.choice_probabilities[trial[section][terminal]], atol=3e-12, rtol=0)
    rows = pd.concat((rows, pd.concat(details, ignore_index=True)), axis=1)
    initial_entropy = rows.loc[rows.step == 0].set_index('trial_uid').node_entropy
    rows['information'] = rows.trial_uid.map(initial_entropy) - rows.node_entropy
    contributions = [key for key in rows if key.endswith('_contribution')]
    np.testing.assert_allclose(rows.stop_log_odds, rows[contributions].sum(axis=1), atol=3e-12, rtol=0)
    assert len(rows) == int((lengths+1).sum())
    assert rows.terminal.sum() == len(frame)
    return rows


def state_summary(rows, samples, seed):
    """Pointwise session bootstrap; stopped trials never reenter later averages."""
    sessions = sorted(rows.session_id.unique())
    metrics = list(STATE_METRICS)
    weights = bootstrap_weights(sessions, samples, seed)
    result = []
    for source in ('real', 'model'):
        part = rows.loc[rows.source == source]
        for alignment in ('step', 'relative_step'):
            positions = sorted(part[alignment].unique())
            index = pd.MultiIndex.from_product((sessions, positions), names=['session_id', alignment])
            grouped = part.groupby(['session_id', alignment])[metrics]
            sums = grouped.sum().reindex(index, fill_value=0).to_numpy().reshape(len(sessions), -1)
            counts = grouped.count().reindex(index, fill_value=0).to_numpy().reshape(len(sessions), -1)
            totals = counts.sum(0)
            means = sums.sum(0) / totals
            denominator = weights @ counts
            bootstrap = np.divide(weights @ sums, denominator, out=np.full(denominator.shape, np.nan),
                                  where=denominator > 0)
            for column, mean in enumerate(means):
                position, metric = divmod(column, len(metrics))
                n_sessions = int((counts[:, column] > 0).sum())
                lower, upper = np.nanquantile(bootstrap[:, column], [.025, .975]) if n_sessions >= 2 else (np.nan, np.nan)
                result.append(dict(source=source, alignment=alignment, position=positions[position],
                    metric=metrics[metric], mean=mean, lower=lower, upper=upper,
                    n=int(totals[column]), n_sessions=n_sessions))
    return pd.DataFrame(result)


def observable_tables(real, simulated, geometry, samples, seed):
    states, trials = [], []
    for source, frame in (('real', real), ('model', simulated)):
        state, trial = event_tables(frame, source)
        rewards = np.stack(frame.node_values)[:, geometry.paths-1].sum(-1)
        selected = np.array([np.asarray(v)[np.asarray(p)-1].sum() for v, p in zip(frame.node_values, frame.chosen_path)])
        trial['top2'] = selected >= np.sort(rewards, axis=1)[:, -2]
        states.append(state)
        trials.append(trial)
    states, trials = pd.concat(states, ignore_index=True), pd.concat(trials, ignore_index=True)
    curves, support = aggregate_curves(states, trials, samples, seed)
    sessions = sorted(trials.session_id.unique())
    weights = bootstrap_weights(sessions, samples, seed)
    trials['all_trials'] = 'all'
    extra = []
    for metric in ('optimal', 'top2', 'regret', 'length'):
        extra.extend(raw_curve(trials, 'overall', metric, 'all_trials', ['all'], sessions, weights))
    return dict(states=states, trials=trials, curves=pd.concat((curves, pd.DataFrame(extra)), ignore_index=True),
                support=support)


def analyze(args):
    torch.set_num_threads(1)
    model, geometry, record = load_fitted_model(args.checkpoint, 'cpu')
    assert record['config']['model']['kind'] == 'unified_path'
    assert record['evaluation_stage'] == 'validation_only'
    validation = args.checkpoint.parent / 'validation'
    figures = validation / 'figs'
    destination = validation / 'mechanism'
    destination.mkdir(exist_ok=True)
    protected = [args.checkpoint, args.checkpoint.parent / 'training_state.pt']
    protected += list((validation / 'simulation').rglob('*.joblib'))
    protected += list(validation.glob('*/prediction.joblib'))
    original_hashes = {str(path): file_hash(path) for path in protected}
    datasets = record['config']['model']['joint_contrast']['datasets']
    labels = record['config']['model']['joint_contrast']['contrasts']
    bundles, checks = {}, []
    for condition, dataset in enumerate(datasets):
        real, simulated = paired_frames(record, dataset, validation, args.seed)
        metrics = record['validation']['conditions'][dataset]
        np.testing.assert_array_equal(real.trial_uid, metrics['trial_ids'])
        simulation = joblib.load(validation / 'simulation' / dataset / f'state_seed-{args.seed}.joblib')['state']
        # Never relabel a forced cap as an autonomous STOP.
        assert not simulation.truncated.any()
        folder = destination / dataset
        folder.mkdir(exist_ok=True)
        cache = folder / 'mechanism.joblib'
        if args.recompute or not cache.exists():
            snapshot = condition_snapshot(model, record['config'], geometry, condition)
            prediction = joblib.load(validation / dataset / 'prediction.joblib')
            rows = pd.concat((state_table(real, 'real', snapshot, geometry, prediction),
                              state_table(simulated, 'model', snapshot, geometry)), ignore_index=True)
            tables = observable_tables(real, simulated, geometry, args.bootstrap, args.seed)
            tables.update(trajectories=rows, trajectory_summary=state_summary(rows, args.bootstrap, args.seed),
                          stop_diagnostics=summarize_stop_diagnostics(rows, 30, args.bootstrap, args.seed))
            joblib.dump(dict(tables=tables, checkpoint_sha256=original_hashes[str(args.checkpoint)],
                             seed=args.seed, bootstrap=args.bootstrap), cache, compress=3)
            for name, table in tables.items():
                table.to_csv(folder / f'{name}.csv', index=False)
        else:
            cached = joblib.load(cache)
            assert cached['checkpoint_sha256'] == original_hashes[str(args.checkpoint)]
            assert cached['seed'] == args.seed and cached['bootstrap'] == args.bootstrap
            tables = cached['tables']
        plot_condition(tables, dataset, figures / dataset, args.min_count, args.seed, model)
        bundles[dataset] = tables
        checks.append(dict(dataset=dataset, real_trials=len(real), simulated_trials=len(simulated),
                           real_states=int(real.fixation_seq.map(len).sum()+len(real)),
                           simulated_states=int(simulated.fixation_seq.map(len).sum()+len(simulated)),
                           truncated=0))
        print(json.dumps(dict(dataset=dataset, stage='mechanism_complete', trials=len(real))), flush=True)
    plot_parameters(model, record, figures / 'summary')
    plot_summary(bundles, record, figures / 'summary', args.min_count)
    for path, digest in original_hashes.items():
        assert file_hash(Path(path)) == digest, path
    manifest = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=original_hashes[str(args.checkpoint)],
                    variant=record['variant'], group=record['group'], stop_terms=record.get('stop_terms'),
                    subset='validation', best_epoch=record['best_epoch'], test_evaluated=False,
                    simulation_seed=args.seed, bootstrap_samples=args.bootstrap, bootstrap_unit='session',
                    figures=len(list(figures.rglob('*.png'))), protected_files=len(protected), checks=checks)
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    pd.DataFrame(checks).to_csv(destination / 'paired_counts.csv', index=False)
    parameter_rows = []
    for name, value in model.parameters_summary().items():
        if isinstance(value, list):
            parameter_rows.extend(dict(parameter=name, contrast=label, value=number) for label, number in zip(labels, value))
        else:
            parameter_rows.append(dict(parameter=name, contrast='shared', value=value))
    pd.DataFrame(parameter_rows).to_csv(destination / 'parameters.csv', index=False)
    components = [item[0] for item in stop_components(model) if item[0] != 'stop_log_odds']
    checks = []
    for dataset, tables in bundles.items():
        rows = tables['trajectories']
        difference = np.abs(rows.stop_log_odds-rows[components].sum(axis=1))
        np.testing.assert_allclose(difference, 0., atol=3e-12, rtol=0.)
        checks.append(dict(dataset=dataset, mask_counts_pmf_auc_and_replay='passed',
                           maximum_component_error=float(difference.max())))
    (destination / 'analysis_checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps(manifest), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--seed', type=int, default=1234, choices=(1234, 1235, 1236))
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--min-count', type=int, default=20)
    parser.add_argument('--recompute', action='store_true')
    analyze(parser.parse_args())


if __name__ == '__main__':
    main()
