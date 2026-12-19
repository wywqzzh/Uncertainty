"""Padded packing and graph-captured execution for paired history batches."""

import numpy as np
import torch

from uncertainty.data.datasets import balanced_indices
from uncertainty.training.checkpoint import atomic_save, restore_optimizer
from uncertainty.training.integrity import (
    check_paired_identity,
    check_selected,
    require_fingerprints,
    state_digest,
)


def capacities(trains, batch, seed, epochs):
    # Compute a safe static packing size for all batches in the predeclared shuffle.
    rng = np.random.default_rng(seed)
    sizes = [len(d.lengths) for d in trains]
    lengths = [d.lengths.cpu().numpy() + 1 for d in trains]
    caps = [0] * len(trains)
    for _ in range(epochs):
        indices = np.stack(list(balanced_indices(sizes, batch, rng)), axis=1)
        for j, ix in enumerate(indices):
            caps[j] = max(caps[j], int(lengths[j][ix].sum(1).max()))
    return caps


def make_update(model, trains, optimizer, sampler, config, use_graph):
    batch = config['batch_size']
    device = trains[0].lengths.device
    caps = config['capacities']
    mean_lengths = config['train_mean_fixations']
    idx = torch.zeros((len(trains), batch), dtype=torch.long, device=device)
    uniforms = (
        [None] * len(trains)
        if model.method == "expected"
        else [
            torch.full(
                (batch, d.fixations.size(1) + 1, 14, config['train_draws']),
                0.5,
                dtype=torch.float64,
                device=device,
            )
            for d in trains
        ]
    )

    def backward():
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        for j, train in enumerate(trains):
            d = train.select(idx[j])
            outputs = model(d, j, uniforms=uniforms[j], capacity=caps[j])
            part = model.loss(outputs, d, mean_lengths[j]) / len(trains)
            del outputs
            part.backward()
            loss = loss + part.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
        return torch.stack((loss, norm))

    if use_graph:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                backward()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            stats = backward()

    def update(indices):
        idx.copy_(torch.from_numpy(np.stack(indices)), non_blocking=True)
        for u in uniforms:
            if u is not None:
                u.uniform_(generator=sampler)
        if use_graph:
            graph.replay()
            result = stats.clone()
        else:
            result = backward()
        optimizer.step()
        model.project()
        return result

    return update


def save_progress(path, rec, model, optimizer, rng, sampler):
    state = model.state_dict()
    atomic_save(
        path,
        dict(
            record=rec,
            model=state,
            model_sha256=state_digest(state),
            optimizer=optimizer.state_dict(),
            rng=rng.bit_generator.state,
            sampler=sampler.get_state(),
        ),
    )


def resume_progress(progress, rec, model, optimizer, rng, sampler):
    saved = torch.load(progress, map_location='cpu', weights_only=False)
    for key in ('schema_version', 'split', 'config', 'device', 'cuda_graph', 'replay_seeds'):
        if rec[key] != saved['record'][key]:
            raise ValueError(f'Resume mismatch: {key}')
    if saved["record"].get("input_sha256") != rec.get("input_sha256"):
        raise ValueError("Resume mismatch: training or validation inputs")
    if model.fast_cuda != saved['record'].get('fast_cuda', False):
        raise ValueError('Resume mismatch: fast_cuda')
    if 'epochs' in rec:
        check_paired_identity(saved['record'], rec)
        require_fingerprints(saved['record'])
        check_selected(saved['record'], model, paired=True)
    restore_optimizer(saved, model, optimizer)
    rng.bit_generator.state = saved['rng']
    sampler.set_state(saved['sampler'])
    return saved['record']
