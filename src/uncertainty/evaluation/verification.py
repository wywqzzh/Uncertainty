"""Read-only regression checks against saved validation predictions and simulations."""

from argparse import ArgumentParser

import joblib
import numpy as np
import torch

from uncertainty.config import settings
from uncertainty.data.datasets import prepare_conditions
from uncertainty.evaluation.formal import verify_pair
from uncertainty.evaluation.validation import audit, evaluate
from uncertainty.experiments.integrity import check_paired, state_digest
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.paired import load_weights
from uncertainty.experiments.registry import PAIRED, SEED
from uncertainty.paths import FITS
from uncertainty.simulation.paired import simulate
from uncertainty.training.tree import tree_fit


@torch.no_grad()
def verify(job, replay, device="cuda"):
    """Replay formal fits against their tree baseline and sampled fits on the saved device."""
    if job.spec.root == FITS:
        tree = tree_fit(job.monkey, job.group, verify_only=True)
        rows = verify_pair(job, tree, device if replay else "cpu", replay_predictions=replay)
        return sum(row["validation_trials"] for row in rows)
    path, spec = job.archive, job.spec
    record = joblib.load(path)
    model = check_paired(
        record,
        job.monkey,
        job.group,
        spec.update,
        spec.choice,
        spec.terminal_weight,
        SEED,
        settings("training/paired")["max_epochs"],
        check_data=True,
    )
    device = record['device'] if replay else 'cpu'
    load_weights(model, record)
    model.to(device).eval()
    prepared, tensors = prepare_conditions(record, ('validation',), device)
    if replay:
        _, _, predictions = evaluate(model, prepared, tensors, record, final=True)
    trials_seen = 0
    for j, (name, parts) in enumerate(tensors.items()):
        folder = path.parent / 'validation' / name
        data = parts['validation']
        trials = prepared[name]['subsets']['validation']['trials']
        trials_seen += trials.trial_count
        expected = joblib.load(folder / 'predictions.joblib')
        audit(expected, trials, data.choices.cpu().numpy(), record['final_by_condition'][name])
        if replay:
            for key, value in predictions[name].items():
                np.testing.assert_array_equal(value, expected[key], err_msg=f'{folder}: {key}')
        with np.load(folder / 'simulation.npz') as saved:
            np.testing.assert_array_equal(saved['trial_ids'], trials.trial_ids)
            if 'state_sha256' in saved and saved['state_sha256'].item() != state_digest(
                record["state_dict"]
            ):
                raise ValueError(f"Simulation does not match checkpoint: {folder}")
            repeats = saved['lengths'].shape[0]
            if (repeats, int(saved["cap"]), int(saved["seed"])) != (128, 30, SEED):
                raise ValueError(f"Invalid simulation protocol: {folder}")
            if not replay:
                continue
            values = data.value_indices.repeat(repeats, 1)
            simulated = simulate(model, values, j, int(saved['seed']), int(saved['cap']))
            for key, value in simulated.items():
                target = saved[key]
                np.testing.assert_array_equal(
                    value.cpu().numpy().reshape(target.shape), target, err_msg=f'{folder}: {key}'
                )
    return trials_seen


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--model-id', type=int, nargs='+', choices=tuple(PAIRED), default=list(PAIRED))
    parser.add_argument(
        '--replay',
        action='store_true',
        help='Replay validation predictions and archived sampled simulations',
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for number in args.model_id:
        trials = sum(verify(job, args.replay) for job in jobs(number))
        print(f'Model {number} passed, {trials} validation trials, replay={args.replay}', flush=True)


if __name__ == '__main__':
    main()
