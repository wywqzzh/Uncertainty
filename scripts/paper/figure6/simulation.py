"""Length-matched exploration-policy sampling, without STOP or path choice."""

import hashlib

import numpy as np
import torch


def task_uniforms(dataset, trial_uid, length, repeats, seed):
    """Same per-task uniforms as the saved first-order simulations."""
    digest = hashlib.sha256(f"{seed}:{dataset}:{trial_uid}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return rng.random((max(length - 1, 0), repeats)).T


@torch.no_grad()
def sample_fixations(model, frame, dataset, *, repeats=128, seed=1234, batch_size=32):
    """Give both policies the actual first node and T; sample visits 2..T.

    This is an intervention on the exploration policy, not sampling the full
    DDM conditional on its stopping time. No terminal label or choice is read.
    Padding is zero, matching the Figure 2 storage convention.
    """
    model.eval()
    device = next(model.parameters()).device
    lengths = frame.fixation_seq.map(len).to_numpy()
    maximum = int(lengths.max(initial=0))
    output = np.zeros((len(frame), repeats, maximum), dtype=np.int8)
    kernels = model.belief.observation_kernels()
    nonempty = np.flatnonzero(lengths > 0)
    for start in range(0, len(nonempty), batch_size):
        index = nonempty[start:start + batch_size]
        part = frame.iloc[index]
        local_max = int(lengths[index].max())
        random = np.zeros((len(index), repeats, max(local_max - 1, 0)))
        for i, row in enumerate(part.itertuples(index=False)):
            random[i, :, :len(row.fixation_seq) - 1] = task_uniforms(
                dataset, row.trial_uid, len(row.fixation_seq), repeats, seed)
        uniforms = torch.as_tensor(random.reshape(len(index) * repeats, local_max - 1),
                                   dtype=torch.float64, device=device)
        values = torch.as_tensor(np.asarray(part.node_values.tolist()) - 1,
                                 dtype=torch.long, device=device).repeat_interleave(repeats, 0)
        duration = torch.as_tensor(lengths[index], device=device).repeat_interleave(repeats)
        first = np.array([sequence[0] for sequence in part.fixation_seq])
        previous = torch.as_tensor(first, device=device).repeat_interleave(repeats)
        generated = torch.zeros((len(values), local_max), dtype=torch.long, device=device)
        generated[:, 0] = previous
        belief = model.belief.step(model.belief.prior.expand(len(values), 14, 6), values,
                                   kernels[0].expand(len(values), -1, -1, -1))
        belief = model.belief.step(belief, values, kernels[previous])
        for step in range(1, local_max):
            active = (duration > step).nonzero().flatten()
            logits = model.fixation_head(model.state_features(belief[active], previous[active]))
            cdf = logits.softmax(-1).cumsum(-1)
            cdf[:, -1] = 1.
            target = (uniforms[active, step - 1, None] >= cdf).sum(-1) + 1
            generated[active, step] = target
            previous[active] = target
            belief[active] = model.belief.step(belief[active], values[active], kernels[target])
        output[index, :, :local_max] = generated.reshape(len(index), repeats, local_max).cpu().numpy()
    return output


def sequence_statistics(frame, generated, motif_presence):
    """Per-task expected coverage and motif indicators; repeats stay nested."""
    lengths = frame.fixation_seq.map(len).to_numpy()
    coverage = np.full((len(frame), generated.shape[-1]), np.nan)
    actual_coverage = np.full_like(coverage, np.nan)
    motifs = np.full((len(frame), 6), np.nan)
    actual_motifs = np.full_like(motifs, np.nan)
    for i, sequence in enumerate(frame.fixation_seq):
        length = len(sequence)
        sample = generated[i, :, :length]
        seen = np.zeros((len(sample), 15), dtype=bool)
        actual_seen = set()
        for step, node in enumerate(sequence):
            actual_seen.add(node)
            seen[np.arange(len(sample)), sample[:, step]] = True
            coverage[i, step] = seen.sum(1).mean()
            actual_coverage[i, step] = len(actual_seen)
        if length >= 3:
            motifs[i] = motif_presence(sample).mean(0)
            actual_motifs[i] = motif_presence(sequence)
    return actual_coverage, coverage, actual_motifs, motifs
