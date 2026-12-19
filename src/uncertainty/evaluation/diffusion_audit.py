"""扩散模型验证集的数值精度检查。保留全部条件的审查门槛，不提供 TEST 评估入口。"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context

import numpy as np
import torch

from uncertainty.data.datasets import make_tensors, prepare_conditions
from uncertainty.evaluation.prediction import predict
from uncertainty.models.diffusion import build_model, condition_snapshot, restore_best
from uncertainty.training.checkpoint import save_result, state_copy
from uncertainty.training.integrity import state_digest


@torch.no_grad()
def numerical_audit(model, record, prepared, device):
    batch = make_tensors(prepared, record['config'], device)['validation']
    coarse = predict(model, batch, 64)
    config = deepcopy(record['config'])
    config['model']['adaptive_race'].update(grid_size=769, max_distance=80.0, quadrature_order=96)
    fine = build_model(config, prepared['geometry'], joint=False).to(device).eval()
    state = fine.state_dict()
    state.update({k: v for k, v in model.state_dict().items() if not k.startswith('race.')})
    fine.load_state_dict(state)
    reference = predict(fine, batch, 16)
    active = np.arange(coarse.stop_probabilities.shape[1])[None] <= batch.lengths.cpu().numpy()[:, None]
    stop_error = float(abs(coarse.stop_probabilities - reference.stop_probabilities)[active].max())
    choice_error = float(abs(coarse.choice_probabilities - reference.choice_probabilities).max())
    solver, tail = model.race, 0.0
    for start in range(0, len(batch.lengths), 64):
        part = batch.select(slice(start, start + 64))
        belief = model.belief(part.value_indices, part.fixations, part.lengths)
        drift = model.race_drifts(belief)
        a, v = model.boundary, drift[:, 0]
        omitted = torch.special.ndtr(a - v - solver.max_distance)
        omitted = omitted - (2 * v * a + torch.special.log_ndtr(-solver.max_distance - a - v)).exp()
        conditional = omitted.clamp_min(0.0) / solver.survival(a, v, v.new_tensor(1.0))
        tail = max(tail, float(conditional.max()))
        mass, _, _ = solver.start(v, model.boundary)
        lengths = part.lengths.cpu()
        for step in range(1, drift.shape[1]):
            index = (lengths >= step).nonzero().flatten().to(device)
            if len(index):
                tail = max(tail, float(solver.tail_mass(mass[index], drift[index, step]).max()))
                mass = mass.index_copy(0, index, solver.propagate(mass[index], drift[index, step]))
    return dict(
        validation_trials=len(batch.lengths),
        max_stop_error=stop_error,
        max_choice_error=choice_error,
        max_tail_fraction=tail,
        reference=config['model']['adaptive_race'],
        passed=bool(stop_error < 0.005 and choice_error < 0.005 and tail < 1e-6),
    )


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


def require_numerical_audit(record):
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
    require_numerical_audit(record)
    return model
