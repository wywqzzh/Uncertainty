"""Closed-loop behavior with task-paired random uniforms, never observed histories."""

import numpy as np
import torch
from .belief import Belief
from .task import PATHS


def categorical(probability, uniform):
    return (uniform[:, None] > probability.cumsum(-1)).sum(-1).clamp_max(probability.shape[-1]-1)


@torch.no_grad()
def simulate(model, values, condition, *, seed=1234, max_fixations=30, deterministic=False):
    if max_fixations < 0:
        raise ValueError('max_fixations must be nonnegative.')
    model.eval()
    n = len(values)
    uniforms = torch.as_tensor(np.random.default_rng(seed).random((n, max_fixations+1, 3)),
                               dtype=values.dtype, device=values.device)
    sequences = torch.full((n, max_fixations), -1, dtype=torch.long, device=values.device)
    lengths = torch.zeros(n, dtype=torch.long, device=values.device)
    choices = torch.full_like(lengths, -1)
    truncated = torch.zeros(n, dtype=torch.bool, device=values.device)
    stop_probabilities = torch.full((n, max_fixations+1), float('nan'), dtype=values.dtype, device=values.device)
    kernels = model.belief.observation(condition)
    state = model.belief.initial(values, kernels)
    previous = torch.zeros_like(lengths)
    active = torch.ones_like(truncated)
    for t in range(max_fixations+1):
        idx = active.nonzero().flatten()
        if not len(idx):
            break
        subset = Belief(state.mean[idx], state.variance[idx])
        fixation, stop, choice, _ = model.decision(subset, previous[idx])
        h = stop.softmax(-1)[:, 1]
        stop_probabilities[idx, t] = h
        stopped = h >= .5 if deterministic else uniforms[idx, t, 0] < h
        cap = torch.full_like(stopped, t == max_fixations)
        finish = stopped | cap
        if finish.any():
            finished = idx[finish]
            chosen = choice.argmax(-1) if deterministic else categorical(choice.exp(), uniforms[idx, t, 2])
            choices[finished] = chosen[finish]
            lengths[finished] = t
            truncated[finished] = (~stopped & cap)[finish]
            active[finished] = False
        continuing = idx[~finish]
        if len(continuing):
            next_node = fixation.argmax(-1) if deterministic else categorical(fixation.softmax(-1), uniforms[idx, t, 1])
            next_node = next_node[~finish]+1
            sequences[continuing, t] = next_node
            updated = model.belief.step(Belief(state.mean[continuing], state.variance[continuing]),
                                        values[continuing], kernels[next_node])
            state.mean[continuing], state.variance[continuing] = updated.mean, updated.variance
            previous[continuing] = next_node
    return dict(fixations=sequences.cpu().numpy(), lengths=lengths.cpu().numpy(),
                choices=choices.cpu().numpy(), truncated=truncated.cpu().numpy(),
                mean=state.mean.cpu().numpy(), variance=state.variance.cpu().numpy(),
                stop_probabilities=stop_probabilities.cpu().numpy())


def simulated_frame(frame, result):
    # Keep source/task metadata, replace every behavior-derived field that is retained.
    keep = [k for k in ('trial_uid', 'session_id', 'session_trial_index', 'contrast',
                       'node_values', 'reveal_radius') if k in frame]
    out = frame[keep].copy()
    out['fixation_seq'] = [tuple(map(int, seq[:n])) for seq, n in zip(result['fixations'], result['lengths'])]
    out['chosen_path'] = [tuple(map(int, PATHS[i])) for i in result['choices']]
    out['choice_valid'] = True
    rewards = np.asarray(out.node_values.tolist())[:, PATHS-1].sum(-1)
    out['is_optimal'] = rewards[np.arange(len(out)), result['choices']] == rewards.max(-1)
    return out
