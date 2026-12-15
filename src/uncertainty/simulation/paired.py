"""Stochastic closed-loop simulation for either observation update."""

import torch


@torch.no_grad()
def simulate(model, values, condition, seed, cap=30):
    """One causal history per simulated trial. The last decision precedes the cap check."""
    n, device = len(values), values.device
    rng = torch.Generator(device=device).manual_seed(seed)
    u = torch.rand(n, cap + 1, 16, generator=rng, dtype=torch.double, device=device)
    path_draws = torch.rand(n, generator=rng, dtype=torch.double, device=device)
    rows = torch.arange(n, device=device)
    lengths = rows.new_full((n,), cap)
    choice = rows.new_full((n,), -1)
    seq = rows.new_full((n, cap), -1)
    previous = torch.zeros_like(rows)
    b = None
    for t in range(cap + 1):
        if not len(rows):
            break
        random = u[rows, t]
        states, _ = model.states(
            values[rows],
            previous[:, None],
            (previous >= 0)[:, None],
            random[:, None, :14, None].contiguous(),
            condition,
            initial=b,
        )
        b = states[:, 0]
        gaze, stop, paths = model.readout(b, previous, torch.full_like(rows, t), condition)
        halt = random[:, 14] < stop[:, 0, 1].exp()
        done = rows[halt]
        lengths[done] = t
        choice[done] = (paths[halt, 0].exp().cumsum(-1) <= path_draws[done, None]).sum(1).clamp_max(7)
        if t == cap:
            break
        rows = rows[~halt]
        previous = (gaze[~halt, 0].exp().cumsum(-1) <= random[~halt, 15, None]).sum(1).clamp_max(13) + 1
        seq[rows, t] = previous
        b = b[~halt]
    return dict(lengths=lengths, choice=choice, fixations=seq, truncated=choice < 0)
