"""Fit paired sampled and expected updates using TRAIN and VALIDATION only."""

import json
import math
from time import perf_counter

import numpy as np
import torch

from uncertainty.config import (
    FIT_GROUPS,
    METHODS,
    SEED,
    default_config,
    paired_training,
    settings,
)
from uncertainty.data.datasets import (
    CONTRASTS,
    SPLIT_SPEC,
    SUBJECTS,
    balanced_indices,
    contrast_group,
    frozen_split,
    group_datasets,
    prepare_conditions,
)
from uncertainty.data.splits import input_hashes
from uncertainty.evaluation.prediction import evaluate
from uncertainty.models.bayesian import BayesianSearch
from uncertainty.paths import validation_path
from uncertainty.task import make_geometry
from uncertainty.training.checkpoint import (
    guard_training,
    load_weights,
    resume_path,
    save_result,
    state_copy,
)
from uncertainty.training.cuda_graph import (
    capacities,
    make_update,
    resume_progress,
    save_progress,
)
from uncertainty.training.integrity import state_digest


def build_model(cfg):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg['seed'])
        return BayesianSearch(cfg, make_geometry(**cfg['task']))


def initialize(monkey, group, method, seed=SEED, *, gaze="belief"):
    if group not in FIT_GROUPS or monkey not in SUBJECTS or method not in METHODS:
        raise ValueError((monkey, group, method))
    cfg = default_config()
    options = settings("models/paired")
    bounds = options.pop("initial_ranges")
    # The reference and four masked conditions have separate RNG streams.
    # Draw all four masked gammas before slicing, even for the single c1 group.
    datasets = group_datasets(SUBJECTS[monkey])
    masked = group != 'no_mask'
    pool = datasets[1:] if masked else datasets[:1]
    names = contrast_group(monkey, group)
    start = pool.index(names[0])
    sl = slice(start, start + len(names))
    contrasts = (list(CONTRASTS) if masked else ['reference'])[sl]
    splits = {name: frozen_split(name) for name in names}
    rng = np.random.default_rng([seed, 1])
    gammas = rng.uniform(*bounds['gamma'], size=len(pool))[sl]
    belief = cfg['model']['belief']
    belief['initial'].update(**options['fixed_observation'], gamma=float(gammas[0]))
    belief['memory_retention'] = rng.uniform(*bounds['memory_retention'])
    init = dict(
        gamma=gammas.tolist(),
        alpha=rng.uniform(*bounds['alpha']),
        penalty=rng.uniform(*bounds['penalty']),
        stop_bias=rng.uniform(*bounds['stop_bias']),
        policy_confirmation_weight=rng.uniform(*bounds['policy_confirmation_weight']),
        path_confirmation_weight=rng.uniform(*bounds['path_confirmation_weight']),
    )
    cfg.update(
        seed=seed,
        model=dict(
            kind=method,
            belief=belief,
            initial=init,
            joint_contrast=dict(datasets=names, contrasts=contrasts),
            **options,
        ),
    )
    if gaze != "belief":
        if (gaze, method) != ("tree_history", "expected"):
            raise ValueError(
                "Hybrid requires expected updates, depth weights and unit loss weights"
            )
        cfg['model']['gaze'] = gaze
    cfg['model']['choice_scope'] = 'depth'
    defaults = settings("training/defaults")
    cfg['training'] = dict(
        **paired_training(method == 'sampled'),
        **{k: defaults[k] for k in ('learning_rate', 'gradient_clip', 'validation_interval')},
        terminal_weight=1.0,
        choice_weight=1.0,
        objective='normalized_gaze_stop_choice',
        selection='equal_condition_gaze_per_event_stop_and_choice_per_trial',
    )
    model = build_model(cfg)
    count = sum(p.numel() for p in model.parameters())
    gaze_count = 13 + 14 * 12 + 4 if gaze == "tree_history" else 43 * 14
    if count != gaze_count + 1 + 5 * len(names) + 6:
        raise ValueError(f'Unexpected parameter count: {count}')
    offset = (100000 if monkey == 'xixi' else 200000) + (200000 if group == 'no_mask' else 0)
    seeds = {name: [offset + seed + 3 * pool.index(name) + j for j in (1, 2)] for name in names}
    rec = dict(
        schema_version='hybrid-tree-belief-v1'
        if gaze == "tree_history"
        else 'paired-belief-updates-v1',
        monkey=monkey,
        group=group,
        method=method,
        config=cfg,
        source_split=str(SPLIT_SPEC),
        init_seed=seed,
        replay_seeds=seeds,
        split={n: {p: splits[n][p] for p in ('train', 'validation')} for n in names},
        epochs=0,
        history=[],
        fit_seconds=0.0,
        parameter_count=count,
        initial=model.settings(),
        initial_state_dict=state_copy(model),
        selection_seed=seed + 10000 + pool.index(names[0]),
        evaluation_stage='validation_only',
    )
    return model, rec


def fit_dataset(
    folder,
    *,
    monkey,
    group,
    method,
    seed,
    device,
    epochs,
    gaze="belief",
    smoke_test=False,
    resume=False,
    eager=False,
    reference_kernels=False,
    prepare_data=prepare_conditions,
    initializer=initialize,
):
    """Run the same paired protocol on frozen animal trials or a synthetic replicate."""
    torch.set_num_threads(1)
    path = folder / 'fit.joblib'
    progress = resume_path(path, 'paired')
    if not smoke_test:
        guard_training(path, progress, resume=resume)
        if path.exists() or (folder / 'last.pt').exists():
            raise FileExistsError(folder)
        folder.mkdir(exist_ok=True, parents=True)
    model, rec = initializer(
        monkey,
        group,
        method,
        seed,
        gaze=gaze,
    )
    model.to(device)
    epochs = 2 if smoke_test else epochs
    cfg = rec['config']['training']
    sampled = method == 'sampled'
    cfg.update(paired_training(sampled, smoke=smoke_test), max_epochs=epochs)
    graph = torch.device(device).type == 'cuda' and not eager
    model.fast_cuda = graph and not reference_kernels
    rec.update(cuda_graph=graph, device=device, fast_cuda=model.fast_cuda)
    prepared, tensors = prepare_data(
        rec, ('train', 'validation'), device, trial_limit=16 if smoke_test else None
    )
    if not smoke_test:
        rec['input_sha256'] = input_hashes(prepared)
        for name, d in prepared.items():
            for key in ('train', 'validation'):
                np.testing.assert_array_equal(
                    np.sort(d['subsets'][key]['trials'].trial_ids), np.sort(rec['split'][name][key])
                )
    trains = [d['train'] for d in tensors.values()]
    sizes = [len(d.lengths) for d in trains]
    rng = np.random.default_rng(seed)
    sampler = torch.Generator(device=device).manual_seed(seed + 1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], fused=graph)

    cfg['train_mean_fixations'] = [float(d.lengths.double().mean()) for d in trains]
    cfg['capacities'] = capacities(trains, cfg['batch_size'], seed, epochs)
    if resume:
        rec = resume_progress(progress, rec, model, optimizer, rng, sampler)
    else:
        base, _, _ = evaluate(model, prepared, tensors, rec)
        rec['initial_validation'] = base
        print(
            json.dumps(dict(epoch=0, train_draws=cfg['train_draws'], **base, **rec['initial'])),
            flush=True,
        )
    update = make_update(model, trains, optimizer, sampler, cfg, graph)
    save_interval = settings("training/paired")["save_interval"]
    start, elapsed = perf_counter(), rec['fit_seconds']
    best = rec.get('validation', {}).get('score', math.inf)
    for epoch in range(rec['epochs'] + 1, epochs + 1):
        begin = perf_counter()
        loss, norm = (
            torch.stack([update(ix) for ix in balanced_indices(sizes, cfg['batch_size'], rng)])
            .mean(0)
            .tolist()
        )
        if not math.isfinite(loss + norm):
            raise FloatingPointError(f'Nonfinite objective or gradient at epoch {epoch}')
        row = dict(epoch=epoch, train_loss=loss, mean_grad_norm=norm)
        check = epoch in (1, epochs) or epoch % cfg['validation_interval'] == 0
        if check:
            mean, rows, _ = evaluate(model, prepared, tensors, rec)
            if not math.isfinite(mean['score']):
                raise FloatingPointError(f'Nonfinite validation NLL at epoch {epoch}')
            row.update(mean, **model.settings())
            if mean['score'] < best:
                best = mean['score']
                rec.update(
                    best_epoch=epoch,
                    state_dict=state_copy(model),
                    validation=mean,
                    parameters=model.settings(),
                    condition_validation=rows,
                )
                rec['state_sha256'] = state_digest(rec['state_dict'])
        row.update(seconds=perf_counter() - begin)
        rec['history'].append(row)
        rec.update(epochs=epoch, fit_seconds=elapsed + perf_counter() - start)
        if check:
            print(
                json.dumps(dict(best=rec['best_epoch'], elapsed=rec['fit_seconds'], **row)),
                flush=True,
            )
        requested = not smoke_test and (folder / 'STOP').exists() and epoch < epochs
        if not smoke_test and (
            requested or epoch == 1 or epoch % save_interval == 0 or epoch == epochs
        ):
            save_progress(progress, rec, model, optimizer, rng, sampler)
        if requested:
            print(
                f"Interrupted at epoch {epoch}. Remove STOP and resume from {progress}.", flush=True
            )
            return
    load_weights(model, rec)
    # Always compute the final validation metrics with the original PyTorch implementation.
    model.fast_cuda = False
    mean, rows, pred = evaluate(model, prepared, tensors, rec, final=True)
    print(json.dumps(dict(final=True, epoch=epochs, best=rec['best_epoch'], **mean)), flush=True)
    if not smoke_test:
        if not math.isfinite(mean['score']):
            raise FloatingPointError('Nonfinite final validation NLL')
        rec.update(final_validation=mean, final_by_condition=rows)
        for name, data in pred.items():
            save_result(validation_path(folder, name), data)
        save_result(path, rec)
        progress.replace(folder / 'last.pt')
