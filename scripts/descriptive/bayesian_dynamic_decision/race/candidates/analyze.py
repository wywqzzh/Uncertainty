"""Audit candidates on VALIDATION before TEST, then replay, simulate and plot."""
import argparse
from copy import deepcopy
from dataclasses import fields
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from uncertainty.bayesian_dynamic_decision.race_candidates import CandidateSimulation, simulate_candidate
from scripts.descriptive.bayesian_dynamic_decision.common import (
    DATASET_PATHS, evaluate_prediction, make_tensors, save_result, select_trials, simulation_path,
)
from scripts.descriptive.bayesian_dynamic_decision.plot import (
    matrix, plot_observation, plot_predictions, plot_stop_probabilities, row_normalized, save,
)
from scripts.descriptive.bayesian_dynamic_decision.mechanism import observable, plot_observable
from scripts.descriptive.bayesian_dynamic_decision.race.joint.report import plot_training
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.fit import restore_best, state_copy
from scripts.descriptive.bayesian_dynamic_decision.race.adaptive.analyze import distribution_distances, plot_counts
from scripts.descriptive.bayesian_dynamic_decision.race.joint.common import GROUPS, METRICS, prepare_conditions
from scripts.descriptive.bayesian_dynamic_decision.race.candidates.common import (
    CANDIDATES, OUTPUT, build_model, checkpoint_path, condition_snapshot, load_model, observation_noise, predict,
)


@torch.no_grad()
def tail_fraction(model, batch, trial_ids, condition):
    """Omitted distance-tail mass, including every sampled sensory history."""
    tail = 0.
    solver = model.race
    size = 2 if model.belief.sampled else 16
    for start in range(0, len(batch.lengths), size):
        part = batch.select(slice(start, start + size))
        lengths = part.lengths
        if model.belief.sampled:
            k = model.evaluation_particles
            noise = observation_noise(trial_ids[start:start + size], batch.fixations.shape[1], k,
                                      batch.lengths.device, condition=condition)
            beliefs, _, lengths = model.particle_beliefs(part.value_indices, part.fixations, lengths, 0, k, noise)
        else:
            beliefs = model.belief(part.value_indices, part.fixations, lengths)
        drift = model.race_drifts(beliefs)
        a, v = model.boundary, drift[:, 0]
        omitted = torch.special.ndtr(a - v - solver.max_distance)
        omitted -= (2*v*a + torch.special.log_ndtr(-solver.max_distance - a - v)).exp()
        tail = max(tail, float((omitted.clamp_min(0.) / solver.survival(a, v, v.new_tensor(1.))).max()))
        mass, _, _ = solver.start(v, a)
        for time in range(1, drift.shape[1]):
            index = (lengths >= time).nonzero().flatten()
            if len(index):
                tail = max(tail, float(solver.tail_mass(mass[index], drift[index, time]).max()))
                mass = mass.index_copy(0, index, solver.propagate(mass[index], drift[index, time]))
    return tail


@torch.no_grad()
def audit(model, config, prepared, tensors):
    """Common per-trial sensory draws isolate quadrature error from MC error."""
    fine_config = deepcopy(config)
    fine_config['model']['adaptive_race'].update(grid_size=769, max_distance=80., quadrature_order=96)
    geometry = next(iter(prepared.values()))['geometry']
    fine = build_model(fine_config, geometry).to(next(model.parameters()).device).eval()
    restore_best(fine, dict(state_dict=state_copy(model)))
    audits = {}
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        coarse = condition_snapshot(model, config, geometry, condition)
        reference = condition_snapshot(fine, fine_config, geometry, condition)
        part = prepared[dataset]['subsets']['validation']
        batch = tensors[dataset]['validation']
        ids = part['trials'].trial_ids
        count = 64 if model.belief.sampled else None
        p = predict(coarse, batch, ids, 16, particles=count, condition=condition)
        q = predict(reference, batch, ids, 16, particles=count, condition=condition)
        if model.belief.sampled:
            coarse.evaluation_particles = count
        active = np.arange(p.stop_probabilities.shape[1])[None] <= batch.lengths.cpu().numpy()[:, None]
        stop_error = float(np.abs(p.stop_probabilities - q.stop_probabilities)[active].max())
        choice_error = float(np.abs(p.choice_probabilities - q.choice_probabilities).max())
        tail = tail_fraction(coarse, batch, ids, condition)
        audits[dataset] = dict(max_stop_error=stop_error, max_choice_error=choice_error, max_tail_fraction=tail,
            passed=stop_error < .005 and choice_error < .005 and tail < 1e-6,
            reference=fine_config['model']['adaptive_race'])
    return audits


@torch.no_grad()
def sampling_audit(model, config, prepared, tensors):
    """K=32 vs 64 on held-out validation tasks; TEST stays closed on failure."""
    results = {}
    geometry = next(iter(prepared.values()))['geometry']
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        snapshot = condition_snapshot(model, config, geometry, condition)
        part = prepared[dataset]['subsets']['validation']
        batch = tensors[dataset]['validation']
        ids = part['trials'].trial_ids
        low = predict(snapshot, batch, ids, 16, particles=32, condition=condition)
        high = predict(snapshot, batch, ids, 16, particles=64, condition=condition)
        scores = [evaluate_prediction(p, part['trials'], geometry, part['sessions'])['selection_score'] for p in (low, high)]
        lengths = batch.lengths.cpu().numpy()
        active = np.arange(low.stop_probabilities.shape[1])[None] <= lengths[:, None]
        fixation_active = np.arange(low.fixation_probabilities.shape[1])[None] < lengths[:, None]
        stop_mae = float(np.abs(low.stop_probabilities - high.stop_probabilities)[active].mean())
        choice_mae = float(np.abs(low.choice_probabilities - high.choice_probabilities).mean())
        fixation_difference = np.abs(low.fixation_probabilities - high.fixation_probabilities)[fixation_active]
        fixation_mae = float(fixation_difference.mean()) if len(fixation_difference) else 0.
        error = abs(scores[1] - scores[0])
        results[dataset] = dict(particles=[32, 64], scores=scores, score_error=error,
            fixation_mae=fixation_mae, stop_mae=stop_mae, choice_mae=choice_mae,
            passed=error < .02 and max(fixation_mae, stop_mae, choice_mae) < .01)
    return results


def simulate_frame(frame, model, geometry, seed):
    device = next(model.parameters()).device
    values = torch.tensor(np.stack(frame.node_values), dtype=torch.long, device=device) - 1
    parts = [simulate_candidate(model, values[start:start+256], seed=seed+start, max_fixations=30)
             for start in range(0, len(frame), 256)]
    simulation = CandidateSimulation(**{field.name: np.concatenate([getattr(p, field.name) for p in parts])
                                       for field in fields(CandidateSimulation)})
    generated = frame.copy(deep=True)
    generated['fixation_seq'] = [tuple(seq[:n]) for seq, n in zip(simulation.fixations, simulation.lengths)]
    generated['chosen_path'] = [tuple(geometry.paths[c]) for c in simulation.choices]
    rewards = np.stack(frame.node_values)[:, geometry.paths-1].sum(-1)
    generated['chosen_path_value'] = rewards[np.arange(len(frame)), simulation.choices]
    generated['optimal_path_value'] = rewards.max(-1)
    generated['optimal_path'] = [tuple(geometry.paths[c]) for c in rewards.argmax(-1)]
    generated['is_optimal'] = generated.chosen_path_value == generated.optimal_path_value
    generated['choice_valid'], generated['trial_error'] = True, 0
    return generated, simulation


def plot_networks(model, folder):
    """Every actual linear layer, including B's additional hidden layers."""
    layers = [(name, layer) for name, layer in model.named_modules()
              if isinstance(layer, torch.nn.Linear)]
    fig, axes = plt.subplots(len(layers), 1, figsize=(12, 3*len(layers)), layout='constrained', squeeze=False)
    for ax, (name, layer) in zip(axes[:, 0], layers):
        weights = layer.weight.detach().cpu().numpy()
        limit = max(float(np.abs(weights).max()), 1e-12)
        handle = ax.imshow(weights, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        ax.set(title=name, xlabel='Input feature / hidden unit', ylabel='Output unit')
        fig.colorbar(handle, ax=ax, shrink=.8)
    save(fig, folder/'2.2_network_weights.png')


def finalize(path, device, seeds):
    if path.with_suffix('.progress.joblib').exists():
        raise ValueError('Training is still active.')
    model, geometry, record = load_model(path, device)
    if record['stop_reason'] == 'running':
        raise ValueError('Finish TRAIN/VALIDATION fitting before finalizing.')
    config, root = record['config'], path.parent
    if record['evaluation_stage'] != 'test_finalized':
        print(f"{record['candidate']}: checking VALIDATION numerical accuracy", flush=True)
        prepared, tensors = prepare_conditions(record, ('validation',), device)
        if model.belief.sampled:
            mc = sampling_audit(model, config, prepared, tensors)
            save_result(root/'sampling_audit.joblib', mc)
            if not all(x['passed'] for x in mc.values()):
                raise RuntimeError('VALIDATION sampling check failed; TEST remains closed. Review particle budget first.')
        checks = audit(model, config, prepared, tensors)
        save_result(root/'numerical_audit_initial.joblib', checks)
        if not all(x['passed'] for x in checks.values()):
            refined_config = deepcopy(config)
            settings = refined_config['model']['adaptive_race']
            settings.update(grid_size=2*settings['grid_size']-1, quadrature_order=2*settings['quadrature_order'])
            refined = build_model(refined_config, geometry).to(device).eval()
            restore_best(refined, record)
            checks = audit(refined, refined_config, prepared, tensors)
            if not all(x['passed'] for x in checks.values()):
                save_result(root/'numerical_audit_failed.joblib', checks)
                raise RuntimeError('Numerical check failed after one refinement; TEST remains closed.')
            record.update(fitting_config=config, config=refined_config, state_dict=state_copy(refined))
            model, config = refined, refined_config
        record['numerical_audit'] = checks
        print(f"{record['candidate']}: all five numerical checks passed", flush=True)
        if model.belief.sampled:
            mc = sampling_audit(model, config, prepared, tensors)
            save_result(root/'sampling_audit.joblib', mc)
            if not all(x['passed'] for x in mc.values()):
                raise RuntimeError('Final-grid sampling check failed; TEST remains closed.')
            record['sampling_audit'] = mc
            record['evaluation_particles'] = 64
        save_result(path, record)
        # No TEST tensors or outcomes are accessed before all five checks pass.
        prepared, tensors = prepare_conditions(record, ('train', 'test'), device)
        for subset in ('train', 'test'):
            print(f"{record['candidate']}: evaluating {subset.upper()}", flush=True)
            metrics = {}
            for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
                snapshot = condition_snapshot(model, config, geometry, condition)
                part = prepared[dataset]['subsets'][subset]
                prediction = predict(snapshot, tensors[dataset][subset], part['trials'].trial_ids, 16,
                    particles=record.get('evaluation_particles'), condition=condition)
                metrics[dataset] = evaluate_prediction(prediction, part['trials'], geometry, part['sessions'])
                if subset == 'test':
                    save_result(root/'data'/dataset/'test_prediction.joblib', prediction)
            record[subset] = dict(conditions=metrics,
                mean={key: float(np.mean([x[key] for x in metrics.values()])) for key in METRICS})
        record.update(evaluation_stage='test_finalized', parameters=model.parameters_summary())
        save_result(path, record)
    rows, simulated = [], []
    test_prepared, _ = prepare_conditions(record, ('test',), 'cpu')
    figure_root = root.parent.parent/'figs'
    shared = figure_root/'summary'/record['group']
    shared.mkdir(parents=True, exist_ok=True)
    plot_training(record, shared)
    plot_networks(model, shared)
    for condition, dataset in enumerate(config['model']['joint_contrast']['datasets']):
        print(f"{record['candidate']}: plotting and simulating {dataset}", flush=True)
        snapshot = condition_snapshot(model, config, geometry, condition)
        folder = figure_root/dataset
        data = root/'data'/dataset
        prediction = joblib.load(data/'test_prediction.joblib')
        metrics = record['test']['conditions'][dataset]
        plot_predictions(metrics, dataset, folder)
        frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, config['data']['yaya_reveal_radius'])
        # Plot STOP with the TEST trials in precisely the saved split order.
        plot_stop_probabilities(prediction, test_prepared[dataset]['subsets']['test']['trials'], folder)
        view = dict(config=config, dataset=dataset, fit_seed=1234, state_dict=state_copy(snapshot))
        view['state_dict']['belief.q_near'] = float(snapshot.belief.q_near)
        view['state_dict']['belief.log_gamma'] = view['state_dict']['belief.log_gamma'][0]
        plot_observation(view, folder)
        fig, ax = plt.subplots(figsize=(6,5), layout='constrained')
        matrix(ax, row_normalized(metrics['choice_confusion']), 'Choice prediction', 'Predicted', 'Observed')
        save(fig, folder/'1.4_choice_confusion.png')
        rows.append(dict(dataset=dataset, **{key: metrics[key] for key in METRICS}))
        counts = {'Real': frame.fixation_seq.map(len).to_numpy()}
        for seed in seeds:
            destination = simulation_path(root/'data', dataset, seed=seed)
            state_path = destination.with_name(f'candidate_state_seed-{seed}.joblib')
            if destination.exists() and state_path.exists():
                generated, simulation = joblib.load(destination), joblib.load(state_path)
                np.testing.assert_array_equal(generated.trial_uid, frame.trial_uid)
            else:
                generated, simulation = simulate_frame(frame, snapshot, geometry, seed)
                save_result(destination, generated)
                save_result(state_path, simulation)
            counts[f'Simulation {seed}'] = simulation.lengths
            simulated.append(dict(dataset=dataset, seed=seed, mean=float(simulation.lengths.mean()),
                sd=float(simulation.lengths.std()), tail_ge10=float((simulation.lengths>=10).mean()),
                truncation_fraction=float(simulation.truncated.mean()), **distribution_distances(counts['Real'], simulation.lengths)))
        plot_counts(counts, folder)
        observable_path = data/'observable/observable_metrics.joblib'
        if not observable_path.exists():
            observable_path = observable.compute_dataset(dataset, root/'data', root/'data', 1234, 1000,
                                                          simulation_seed=seeds[0])
        plot_observable.plot_dataset(joblib.load(observable_path), dataset, figure_root)
    pd.DataFrame(rows).to_csv(root/'test_metrics.csv', index=False)
    pd.DataFrame(simulated).to_csv(root/'simulation_counts.csv', index=False)
    nll = sum(x['fixation_nll']+x['stop_nll']+x['choice_nll'] for x in record['train']['conditions'].values())
    n = sum(x['trial_count'] for x in record['train']['conditions'].values())
    k = record['parameter_count']
    pd.DataFrame([dict(parameters=k, trials=n, raw_train_nll=nll, aic=2*k+2*nll,
        bic=k*np.log(n)+2*nll, interpretation='Descriptive, regularized non-MLE; sampled model also uses finite-K approximation')]
        ).to_csv(root/'information_criteria.csv', index=False)
    status = dict(stage='complete', candidate=record['candidate'], seeds=seeds,
                  checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root/'analysis_status.json').write_text(json.dumps(status, indent=2)+'\n')
    print(f"{record['candidate']}: analysis complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=CANDIDATES, required=True)
    parser.add_argument('--group', choices=GROUPS, default='xixi_bhv')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234,1235,1236])
    parser.add_argument('--finalize', action='store_true')
    args = parser.parse_args()
    if not args.finalize:
        parser.error('Use --finalize only after validation-based settings are fixed.')
    torch.set_num_threads(1)
    path = checkpoint_path(args.output/args.candidate, args.group, False)
    with (path.parent/'analysis.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status_path = path.parent/'analysis_status.json'
        if status_path.exists():
            status = json.loads(status_path.read_text())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if status['stage'] == 'complete' and status['seeds'] == args.seeds and status['checkpoint_sha256'] == digest:
                print(f'{args.candidate}: existing analysis is complete; skipped', flush=True)
                return
        finalize(path, args.device, args.seeds)


if __name__ == '__main__':
    main()
