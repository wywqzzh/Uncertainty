"""Generate experiment A and load only synthetic behavior for recovery."""

import csv
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
import torch

from uncertainty.data.datasets import prepare_conditions
from uncertainty.data.tensors import TrialTensors
from uncertainty.experiments.artifacts import save_result
from uncertainty.experiments.jobs import jobs
from uncertainty.experiments.replay import load_job
from uncertainty.paths import FIGURES, FITS, ROOT
from uncertainty.simulation.paired import simulate
from uncertainty.task import TrialBatch, make_geometry, validate_batch

DATA = ROOT / 'data/parameter_recovery/experiment_a'
FIGS = FIGURES / 'parameter_recovery/experiment_a'
SPLITS = ('train', 'validation')
REPEATS = 10
EPOCHS = 1000
CAP = 128


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_for(seed, group_id, repeat, stream):
    return int(np.random.SeedSequence([seed, 15, group_id, repeat, stream]).generate_state(1)[0])


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


@torch.no_grad()
def generate_one(model, values, condition, seed):
    result = simulate(model, values, condition, seed, cap=CAP)
    if result['truncated'].any():
        raise ValueError('Truncated trajectory: do not use forced STOP or discard the trial.')
    length = result['lengths'].cpu().numpy()
    fx = result['fixations'][:, : int(length.max())].cpu().numpy()
    return length, fx, result['choice'].cpu().numpy()


def simulate_split(model, boards, c, seed, ids):
    length, fx, y = generate_one(model, boards, c, seed)
    inputs = dict(ids=ids, values=boards.cpu().numpy() + 1, lengths=length, fixations=fx, choice=y)
    stats = dict(
        trials=len(ids),
        fixations=int(length.sum()),
        zero=int((length == 0).sum()),
        longest=fx.shape[1],
        repeats=int(((fx[:, 1:] == fx[:, :-1]) & (fx[:, 1:] > 0)).sum()),
        truncated=0,
    )
    return inputs, stats


def generate(root, seed, device):
    if root.exists():
        raise FileExistsError(f'Use a fresh experiment directory: {root}')
    (root / 'datasets').mkdir(parents=True)
    records, diagnostics = [], []
    for ix, job in enumerate(jobs(15)):
        name = f'{job.monkey}_{job.group}'
        model, rec = load_job(job, device, FITS)
        assert (
            model.method == 'expected'
            and model.choice_scope == 'depth'
            and model.terminal_weight == 1
        )
        assert rec['epochs'] == EPOCHS
        # Check the frozen source fingerprints, then use only layout and ordered identifiers.
        prep, tensors = prepare_conditions(rec, SPLITS, device)
        truth = {
            k: rec[k]
            for k in (
                'config',
                'state_dict',
                'parameters',
                'state_sha256',
                'input_sha256',
                'best_epoch',
            )
        }
        save_result(root / 'truth' / f'{name}.joblib', truth)
        for rep in range(1, REPEATS + 1):
            job_id = f'{name}_{rep:02d}'
            arrays = {'names': np.array(list(tensors))}
            for c, (dataset, parts) in enumerate(tensors.items()):
                for s, split in enumerate(SPLITS):
                    stream = seed_for(seed, ix, rep, 1 + 2 * c + s)
                    boards = parts[split].value_indices
                    ids = prep[dataset]['subsets'][split]['trials'].trial_ids
                    inputs, stats = simulate_split(model, boards, c, stream, ids)
                    for field, value in inputs.items():
                        arrays[f'c{c}_{split}_{field}'] = value
                    diagnostics.append(
                        dict(
                            job=job_id,
                            dataset=dataset,
                            split=split,
                            simulation_seed=stream,
                            **stats,
                        )
                    )
            path = root / 'datasets' / f'{job_id}.npz'
            np.savez_compressed(path, **arrays)
            records.append(
                dict(
                    job=job_id,
                    monkey=job.monkey,
                    group=job.group,
                    repeat=rep,
                    fit_seed=seed_for(seed, ix, rep, 0),
                    sha256=digest(path),
                    truth_sha256=rec['state_sha256'],
                )
            )
        print(name, 'complete', len(records), flush=True)
    assert len(records) == 60 and len(diagnostics) == 200
    seeds = [r['fit_seed'] for r in records] + [r['simulation_seed'] for r in diagnostics]
    assert len(set(seeds)) == len(seeds) and 1234 not in seeds
    meta = dict(
        model_id=15,
        seed=seed,
        device=device,
        cap=CAP,
        epochs=EPOCHS,
        repeats=REPEATS,
        torch=torch.__version__,
        numpy=np.__version__,
    )
    (root / 'design.json').write_text(json.dumps(meta, indent=2) + '\n')
    write_csv(root / 'diagnostics.csv', diagnostics)
    write_csv(root / 'manifest.csv', records)
    print('Total generated:', sum(row['trials'] for row in diagnostics), flush=True)


def manifest(root):
    with (root / 'manifest.csv').open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        f'{task.monkey}_{task.group}_{i:02d}' for task in jobs(15) for i in range(1, REPEATS + 1)
    }
    if len(rows) != len(expected) or {r['job'] for r in rows} != expected:
        raise ValueError('Incomplete experiment A manifest')
    for row in rows:
        if row['job'] != f"{row['monkey']}_{row['group']}_{int(row['repeat']):02d}":
            raise ValueError('Mismatched group')
    return rows


def synthetic_data(root, row, rec, subsets, device, trial_limit=None):
    """No generator parameters or animal choices in the optimization data."""
    path = root / 'datasets' / f"{row['job']}.npz"
    if digest(path) != row['sha256']:
        raise ValueError('Synthetic input changed')
    geo = make_geometry(**rec['config']['task'])
    prepared, tensors = {}, {}
    with np.load(path) as z:
        if list(z['names']) != list(rec['split']):
            raise ValueError('Wrong condition order')
        for i, name in enumerate(rec['split']):
            parts = {}
            tensors[name] = {}
            for s in subsets:
                if s not in SPLITS:
                    raise ValueError(s)
                prefix = f'c{i}_{s}_'
                ids = z[prefix + 'ids']
                np.testing.assert_array_equal(np.sort(ids), np.sort(rec['split'][name][s]))
                take = slice(None, trial_limit)
                nodes = z[prefix + 'values'][take].astype(np.float64)
                y = z[prefix + 'choice'][take]
                if not ((y >= 0) & (y < 8)).all():
                    raise ValueError('Invalid simulated choice')
                best = nodes[:, geo.paths - 1].sum(-1).argmax(-1)
                trials = TrialBatch(
                    nodes,
                    z[prefix + 'fixations'][take],
                    z[prefix + 'lengths'][take],
                    geo.paths[y],
                    geo.paths[best],
                    ids[take],
                )
                validate_batch(trials, geo)
                parts[s] = dict(trials=trials)
                tensors[name][s] = TrialTensors.from_trials(trials, geo, range(1, 7)).to(device)
            prepared[name] = dict(subsets=parts, geometry=geo)
    return prepared, tensors


def verify_generation(root):
    """Replay each seeded draw on the original device and check the source layouts."""
    meta = json.loads((root / "design.json").read_text())
    if (meta["model_id"], meta["cap"], meta["epochs"], meta["repeats"]) != (
        15,
        CAP,
        EPOCHS,
        REPEATS,
    ):
        raise ValueError("Experiment design mismatch")
    device = meta["device"]
    with (root / "diagnostics.csv").open() as f:
        logs = list(csv.DictReader(f))
    records = {r["job"]: r for r in manifest(root)}
    streams = {(r["job"], r["dataset"], r["split"]): r for r in logs}
    if len(streams) != len(logs) or len(streams) != 200:
        raise ValueError("Unexpected simulation log size")
    seeds = [int(r["fit_seed"]) for r in records.values()] + [
        int(r["simulation_seed"]) for r in logs
    ]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Reused seeds")
    count = 0
    for ix, task in enumerate(jobs(15)):
        model, rec = load_job(task, device, FITS)
        prepared, tensors = prepare_conditions(rec, SPLITS, device)
        name = f"{task.monkey}_{task.group}"
        for rep in range(1, REPEATS + 1):
            key = f"{name}_{rep:02d}"
            row = records[key]
            path = root / "datasets" / f"{key}.npz"
            if row["sha256"] != digest(path) or row["truth_sha256"] != rec["state_sha256"]:
                raise ValueError(f"Changed source for {key}")
            if int(row["fit_seed"]) != seed_for(meta['seed'], ix, rep, 0):
                raise ValueError("Fit seed mismatch")
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["names"], list(tensors))
                for c, (dataset, parts) in enumerate(tensors.items()):
                    for i, split in enumerate(SPLITS):
                        log = streams[(key, dataset, split)]
                        seed = seed_for(meta["seed"], ix, rep, 1 + 2 * c + i)
                        if seed != int(log["simulation_seed"]):
                            raise ValueError("Simulation seed mismatch")
                        boards = parts[split].value_indices
                        ids = prepared[dataset]["subsets"][split]["trials"].trial_ids
                        inputs, diagnostics = simulate_split(model, boards, c, seed, ids)
                        for field, val in inputs.items():
                            np.testing.assert_array_equal(
                                saved[f"c{c}_{split}_{field}"], val, err_msg=key
                            )
                        if any(int(log[k]) != v for k, v in diagnostics.items()):
                            raise ValueError("Incorrect sequence diagnostics")
                        count += len(ids)
        print(name, "verified", REPEATS, flush=True)
    print("Exact simulation replay passed for", count, "trials", flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DATA)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument(
        '--verify',
        action='store_true',
        help='Reproduce all generated sequences without writing data',
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.verify:
        verify_generation(args.root)
    else:
        generate(args.root, args.seed, args.device)
