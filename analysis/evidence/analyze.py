"""Audit all joint conditions before TEST; plot and simulate in the new run folder."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.evidence.figures import figure_workspace
from analysis.evidence.trajectories import (
    distribution_distances,
    numerical_audit,
    plot_counts,
    plot_drift_weights,
    simulate_frame,
)
from analysis.prediction.baseline import (
    plot_observation,
    plot_predictions,
    plot_stop_probabilities,
)
from uncertainty.data.datasets import (
    DATASET_PATHS,
    GROUPS,
    SUBJECTS,
    prepare_conditions,
)
from uncertainty.data.splits import select_trials
from uncertainty.evaluation.metrics import METRICS, evaluate_prediction
from uncertainty.evaluation.prediction import predict
from uncertainty.experiments.jobs import jobs, output_root
from uncertainty.experiments.records import validate_record
from uncertainty.models.diffusion import build_model, condition_snapshot, restore_best
from uncertainty.paths import (
    diffusion_path,
    ensure_writable_destination,
    simulation_path,
)
from uncertainty.simulation.diffusion import load_state, save_state, state_path
from uncertainty.training.checkpoint import save_result, state_copy
from uncertainty.training.diffusion import load_model
from uncertainty.training.integrity import state_digest


def audit_condition(config, state, data, condition):
    torch.set_num_threads(1)
    model = build_model(config, data['geometry']).eval()
    model.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()})
    snapshot = condition_snapshot(model, config, data['geometry'], condition)
    return numerical_audit(snapshot, dict(config=config), data, 'cpu')


def audit_conditions(model, record, prepared, device, workers=1):
    audits = {}
    if device == 'cpu' and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            state = state_copy(model)
            jobs = {
                pool.submit(
                    audit_condition, record['config'], state, prepared[dataset], condition
                ): dataset
                for condition, dataset in enumerate(
                    record['config']['model']['joint_contrast']['datasets']
                )
            }
            for job in as_completed(jobs):
                dataset = jobs[job]
                audits[dataset] = job.result()
                print(
                    json.dumps(dict(stage='numerical_audit', dataset=dataset, **audits[dataset])),
                    flush=True,
                )
        return audits
    for condition, dataset in enumerate(record['config']['model']['joint_contrast']['datasets']):
        data = prepared[dataset]
        snapshot = condition_snapshot(model, record['config'], data['geometry'], condition)
        audits[dataset] = numerical_audit(snapshot, record, data, device)
        print(json.dumps(dict(stage='numerical_audit', dataset=dataset, **audits[dataset])), flush=True)
    return audits


def check_numerics(model, geometry, record, path, device, workers=1):
    """Every condition must pass before any TEST outcome is evaluated."""
    prepared, _ = prepare_conditions(record, ('validation',), device)
    audits = audit_conditions(model, record, prepared, device, workers)
    (path.parent / 'numerical_audit_initial.json').write_text(json.dumps(audits, indent=2) + '\n')
    if not all(item['passed'] for item in audits.values()):
        config = deepcopy(record['config'])
        solver = config['model']['adaptive_race']
        solver.update(
            grid_size=2 * solver['grid_size'] - 1, quadrature_order=2 * solver['quadrature_order']
        )
        refined = build_model(config, geometry).to(device).eval()
        restore_best(refined, record)
        refined_record = dict(record, config=config)
        second = audit_conditions(refined, refined_record, prepared, device, workers)
        if not all(item['passed'] for item in second.values()):
            (path.parent / 'numerical_audit_failed.json').write_text(json.dumps(second, indent=2) + '\n')
            raise RuntimeError('Joint numerical audit failed after one refinement; TEST remains closed.')
        save_result(path.with_name('checkpoint_selection_grid.joblib'), record)
        record.update(
            fitting_config=record['config'],
            config=config,
            state_dict=state_copy(refined),
            numerical_refinement=dict(previous_audit=audits, parameters_unchanged=True),
        )
        record['state_sha256'] = state_digest(record['state_dict'])
        model, audits = refined, second
    record['numerical_audit'] = audits
    (path.parent / 'numerical_audit.json').write_text(json.dumps(audits, indent=2) + '\n')
    return model


def evaluate_condition(config, state, prepared, condition, root):
    torch.set_num_threads(4)
    geometry = prepared['geometry']
    model = build_model(config, geometry).eval()
    model.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()})
    snapshot = condition_snapshot(model, config, geometry, condition)
    from uncertainty.data.datasets import make_tensors

    tensors = make_tensors(prepared, config, 'cpu')
    dataset = config['model']['joint_contrast']['datasets'][condition]
    metrics = {}
    for subset in ('train', 'test'):
        prediction = predict(snapshot, tensors[subset], 32)
        part = prepared['subsets'][subset]
        metrics[subset] = evaluate_prediction(prediction, part['trials'], geometry, part['sessions'])
        if subset == 'test':
            save_result(root / 'data' / dataset / 'test_prediction.joblib', prediction)
    return metrics


def evaluate_and_save(model, geometry, record, root, device, workers=1):
    if record.get('stop_reason') not in ('max_epochs', 'patience'):
        raise ValueError('Joint training is not complete.')
    if record.get('evaluation_stage') != 'validation_only' or 'test' in record:
        raise ValueError('Expected an unfinalized validation checkpoint.')
    audits = record.get('numerical_audit', {})
    expected = record['config']['model']['joint_contrast']['datasets']
    if (
        not expected
        or set(audits) != set(expected)
        or not all(item.get('passed') for item in audits.values())
    ):
        raise ValueError('Every condition must pass numerical auditing before TEST.')
    prepared, tensors = prepare_conditions(record, ('train', 'test'), device)
    if device == 'cpu' and workers > 1:
        by_condition = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            state = state_copy(model)
            jobs = {
                pool.submit(
                    evaluate_condition, record['config'], state, prepared[dataset], condition, root
                ): dataset
                for condition, dataset in enumerate(
                    record['config']['model']['joint_contrast']['datasets']
                )
            }
            for job in as_completed(jobs):
                dataset = jobs[job]
                by_condition[dataset] = job.result()
                print(
                    json.dumps(
                        dict(
                            stage='evaluation',
                            dataset=dataset,
                            test_score=by_condition[dataset]['test']['selection_score'],
                        )
                    ),
                    flush=True,
                )
        for subset in ('train', 'test'):
            metrics = {dataset: result[subset] for dataset, result in by_condition.items()}
            record[subset] = dict(
                conditions=metrics,
                mean={key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS},
            )
        record.update(evaluation_stage='test_finalized', parameters=model.parameters_summary())
        return
    for subset in ('train', 'test'):
        metrics = {}
        for condition, dataset in enumerate(record['config']['model']['joint_contrast']['datasets']):
            snapshot = condition_snapshot(model, record['config'], geometry, condition)
            prediction = predict(
                snapshot, tensors[dataset][subset], record['config']['training']['batch_size']
            )
            part = prepared[dataset]['subsets'][subset]
            metrics[dataset] = evaluate_prediction(
                prediction, part['trials'], geometry, part['sessions']
            )
            print(
                json.dumps(
                    dict(
                        stage='evaluation',
                        subset=subset,
                        dataset=dataset,
                        selection_score=metrics[dataset]['selection_score'],
                    )
                ),
                flush=True,
            )
            if subset == 'test':
                path = root / 'data' / dataset / 'test_prediction.joblib'
                save_result(path, prediction)
        record[subset] = dict(
            conditions=metrics,
            mean={key: float(np.mean([row[key] for row in metrics.values()])) for key in METRICS},
        )
    record.update(evaluation_stage='test_finalized', parameters=model.parameters_summary())


def plot_and_simulate(model, geometry, record, root, device, seeds):
    prepared, _ = prepare_conditions(record, ('test',), device)
    metrics_rows, simulation_rows = [], []
    for condition, dataset in enumerate(record['config']['model']['joint_contrast']['datasets']):
        snapshot = condition_snapshot(model, record['config'], geometry, condition)
        data = root / 'data' / dataset
        with figure_workspace(root.parent.parent / 'figs' / dataset, root.name) as output:
            prediction = joblib.load(data / 'test_prediction.joblib')
            metrics = record['test']['conditions'][dataset]
            plot_predictions(metrics, dataset, output, subset='test')
            plot_stop_probabilities(
                prediction, prepared[dataset]['subsets']['test']['trials'], output, subset='test'
            )
            view = dict(
                config=record['config'],
                state_dict=state_copy(snapshot),
                dataset=dataset,
                fit_seed=record['fit_seed'],
            )
            view['state_dict']['belief.q_near'] = float(snapshot.belief.q_near)
            plot_observation(view, output)
            plot_drift_weights(
                snapshot, output, note='Shared across all conditions; only gamma differs.'
            )
            metrics_rows.append(
                dict(
                    dataset=dataset,
                    contrast=record['config']['model']['joint_contrast']['contrasts'][condition],
                    gamma=float(snapshot.belief.gamma),
                    **{key: metrics[key] for key in METRICS},
                )
            )
            radius = record['config']['data']['yaya_reveal_radius']
            frame = select_trials(joblib.load(DATASET_PATHS[dataset]), dataset, radius)
            real = frame.fixation_seq.map(len).to_numpy()
            counts = {'Real': real}
            for seed in seeds:
                destination = simulation_path(root / 'data', dataset, seed=seed)
                state_file = state_path(destination, seed)
                if destination.exists() and state_file.exists():
                    simulation = load_state(state_file)
                else:
                    generated, simulation = simulate_frame(frame, snapshot, geometry, seed)
                    save_result(destination, generated)
                    save_state(state_file, simulation)
                counts[f'Simulation {seed}'] = simulation.lengths
                simulation_rows.append(
                    dict(
                        dataset=dataset,
                        seed=seed,
                        mean=float(simulation.lengths.mean()),
                        sd=float(simulation.lengths.std()),
                        tail_ge10=float((simulation.lengths >= 10).mean()),
                        truncation_fraction=float(simulation.truncated.mean()),
                        **distribution_distances(real, simulation.lengths),
                    )
                )
            plot_counts(counts, output)
    pd.DataFrame(metrics_rows).to_csv(root / 'test_metrics.csv', index=False)
    pd.DataFrame(simulation_rows).to_csv(root / 'simulation_counts.csv', index=False)
    # Count shared parameters once, not once per condition. This is not an MLE.
    train = record['train']['conditions'].values()
    nll = sum(sum(item[key] for key in ('fixation_nll', 'stop_nll', 'choice_nll')) for item in train)
    n = sum(item['trial_count'] for item in train)
    k = record['parameter_count']
    pd.DataFrame(
        [
            dict(
                parameters=k,
                trials=n,
                raw_train_nll=nll,
                aic=2 * k + 2 * nll,
                bic=k * np.log(n) + 2 * nll,
                interpretation='Descriptive only: regularized, condition-balanced, validation-selected; not MLE',
            )
        ]
    ).to_csv(root / 'information_criteria.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument(
        '--forgetting', action='store_true', default=True, help='Retained model (always enabled).'
    )
    parser.add_argument('--output', type=Path, default=output_root(2))
    parser.add_argument('--device', default='cpu')
    parser.add_argument(
        '--audit-workers',
        type=int,
        default=5,
        help='CPU conditions audited and evaluated in parallel; GPU analysis remains sequential.',
    )
    parser.add_argument(
        '--finalize', action='store_true', help='Audit VALIDATION, then open TEST once and simulate.'
    )
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 1235, 1236])
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = diffusion_path(args.output, args.group, args.forgetting)
    ensure_writable_destination(path)
    status_path = path.parent / 'analysis_status.json'
    if status_path.exists():
        status = json.loads(status_path.read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            status['stage'] == 'complete'
            and status['seeds'] == args.seeds
            and status['checkpoint_sha256'] == digest
        ):
            print(json.dumps(status), flush=True)
            return
    if path.with_suffix('.progress.joblib').exists():
        raise ValueError('Joint training is running; wait before finalizing.')
    model, geometry, record = load_model(path, args.device)
    spec = next(j for j in jobs(2) if SUBJECTS[j.monkey] == args.group)
    validate_record(spec, record, epochs=record['config']['training']['max_epochs'], check_data=True)
    if record['stop_reason'] not in ('max_epochs', 'patience'):
        raise ValueError('Joint training is not complete.')
    if record['evaluation_stage'] != 'test_finalized':
        if not args.finalize:
            parser.error('Use --finalize after completing validation-based model selection.')
        if 'numerical_audit' not in record:
            model = check_numerics(model, geometry, record, path, args.device, args.audit_workers)
            save_result(path, record)
        evaluate_and_save(model, geometry, record, path.parent, args.device, args.audit_workers)
        save_result(path, record)
    plot_and_simulate(model, geometry, record, path.parent, args.device, args.seeds)
    print(json.dumps(dict(stage=record['evaluation_stage'], group=args.group, **record['test']['mean'])))


if __name__ == '__main__':
    main()
