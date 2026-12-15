"""Two Bayesian sensory updates with identical gaze, stopping and choice readouts."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .joint_race import ContrastBeliefFilter
from .path_rewards import PathRewardDistribution


def entropy(p):
    return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1) / math.log(p.size(-1))


def trajectory_loss(observed, stop, choice, lengths, labels, log_draw, mean_length, terminal_weight=2.0):
    """Normalize gaze per train mean; weight terminal STOP and choice together after conditioning."""
    k = stop.size(-2)
    active = torch.arange(observed.size(1), device=lengths.device)[None, :, None] < lengths[:, None, None]
    gaze = observed.masked_fill(~active, 0.0)
    events = gaze + stop[:, :-1, :, 0].masked_fill(~active, 0.0)
    after = events.cumsum(1)
    prefix = events.sum(1)
    selected = choice.gather(-1, labels[:, None, None].expand(-1, k, 1)).squeeze(-1)
    full = prefix + stop[torch.arange(len(lengths), device=lengths.device), lengths, :, 1] + selected

    def weighted(logmean):
        # logmean(full) - logmean(prefix) is the conditional terminal log probability.
        gaze_logp = (logmean(after) - logmean(after - gaze)).sum(1)
        joint = logmean(full)
        if terminal_weight == 2.0:
            joint = 2 * joint - logmean(prefix)
        elif terminal_weight != 1.0:
            raise ValueError('Terminal weight must be 1 or 2')
        return joint + (1 / mean_length - 1) * gaze_logp

    if k == 1:
        return -weighted(lambda x: x.squeeze(-1)).mean()
    likelihood = weighted(lambda x: x.logsumexp(-1) - math.log(k))
    # Score-function gradient of the sampling distribution. Each baseline excludes
    # the history it multiplies, and the correction is exactly zero in forward.
    with torch.no_grad():
        mask = torch.eye(k, dtype=torch.bool, device=lengths.device)
        loo = weighted(lambda x: x.unsqueeze(-2).masked_fill(mask, -math.inf).logsumexp(-1) - math.log(k - 1))
        advantage = likelihood[:, None] - loo
    return -(likelihood + (advantage * (log_draw - log_draw.detach())).sum(-1)).mean()


def predictions(gaze, observed, stop, choice, lengths):
    """Filter with past events only, conditioning gaze on Continue and choice on STOP."""
    prefix = F.pad((observed + stop[:, :-1, :, 0]).cumsum(1), (0, 0, 1, 0))
    joint = prefix.unsqueeze(-1) + stop
    hazard = joint.logsumexp(2).log_softmax(-1)
    next_gaze = (gaze + joint[:, :-1, :, 0].log_softmax(-1).unsqueeze(-1)).logsumexp(2)
    weights = joint[torch.arange(len(lengths), device=lengths.device), lengths, :, 1].log_softmax(-1)
    paths = (choice + weights.unsqueeze(-1)).logsumexp(1)
    return next_gaze, paths, (-(2 * weights).logsumexp(1)).exp(), hazard


class PairedUpdateModel(nn.Module):
    def __init__(self, config, geometry):
        super().__init__()
        params = config['model']
        self.fast_cuda = False
        self.method = params['kind']
        training = config['training']
        self.terminal_weight = training['terminal_weight']
        if self.terminal_weight != training['choice_weight']:
            raise ValueError('STOP and choice must share the terminal weight')
        if self.method not in ('expected', 'sampled'):
            raise ValueError(self.method)
        n = len(params['joint_contrast']['datasets'])
        self.belief = ContrastBeliefFilter(conditions=n, distances=geometry.distances, **params['belief'])
        for key, value in [('q_near', 1.0), ('a_far', 0.0)]:
            delattr(self.belief, key)
            self.belief.register_buffer(key, torch.tensor(value, dtype=torch.double))
        self.gaze = nn.Linear(43, 14, bias=False, dtype=torch.double)
        self.path = PathRewardDistribution(geometry.paths)
        self.register_buffer('rewards', torch.arange(3, 19, dtype=torch.double))
        init = params['initial']
        with torch.no_grad():
            self.belief.log_gamma.copy_(torch.tensor(init['gamma'], dtype=torch.double).log())
        self.choice_scope = params.get('choice_scope', 'path')
        coefficients = torch.tensor([init['alpha'], init['penalty']], dtype=torch.double)
        if self.choice_scope != 'path':
            # Start with matched per-path scales for both node-based readouts.
            width = {'depth': 3, 'node': 14}[self.choice_scope]
            coefficients = (coefficients / 3)[:, None].repeat(1, width)
            paths = self.path.path_nodes
            self.register_buffer('membership', F.one_hot(paths, 14).sum(1).double(), persistent=False)
            depths = torch.empty(14, dtype=torch.long)
            for level in range(3):
                depths[paths[:, level]] = level
            self.register_buffer('depths', depths, persistent=False)
        self.log_choice = nn.Parameter(coefficients.log())
        self.stop_bias = nn.Parameter(torch.full((n,), init['stop_bias'], dtype=torch.double))
        weights = torch.tensor(
            [init['policy_confirmation_weight'], init['path_confirmation_weight']], dtype=torch.double
        )
        self.log_certainty = nn.Parameter(weights.log().repeat(n, 1))
        self.count_weight = nn.Parameter(torch.full((n,), 1e-6, dtype=torch.double))

    def states(self, values, previous, active, u, condition, initial=None):
        """B x (T+1) x histories x nodes x values. First source is the center."""
        obs = self.belief
        k = 1 if self.method == 'expected' else u.size(-1)
        w = (obs.log_base * obs.gamma[condition]).exp().masked_fill(~obs.positive_base, 0.0)[previous]
        off = (1.0 - w) / 6.0
        levels = torch.arange(6, device=w.device)
        truth = values[:, None, :, None]
        if self.method == 'sampled':
            with torch.no_grad():
                cdf = off[..., None] * (levels + 1) + w[..., None] * (levels >= truth)
                sampled = torch.searchsorted(cdf, u, right=True).clamp_max(5)
            log_draw = (off[..., None] + w[..., None] * (sampled == truth)).clamp_min(1e-300).log()
            log_draw = (log_draw * active[..., None, None]).sum((1, 2))
            evidence = sampled.transpose(2, 3)[..., None] == levels
        else:
            log_draw = None
            evidence = (truth == levels).unsqueeze(2)
        w, off = w[:, :, None, :, None], off[:, :, None, :, None]
        likelihood = off + w * evidence
        b = obs.prior.expand(len(values), k, 14, 6) if initial is None else initial
        if self.fast_cuda and initial is None:
            from .paired_cuda import BeliefRecursion

            decay = w if self.method == 'expected' else None
            return BeliefRecursion.apply(likelihood, obs.prior, obs.memory_retention, active, decay), log_draw
        states = []
        for t, y in enumerate(likelihood.unbind(1)):
            prior = obs.memory_retention * b + (1.0 - obs.memory_retention) * obs.prior
            if self.method == 'sampled':
                raw = prior * y
            else:
                # Q(o|v) = off + w I[o=v]. Sum the six posterior vectors analytically.
                denom = off[:, t] + w[:, t] * prior
                ratio = y / denom.masked_fill(denom == 0.0, 1.0)
                raw = prior * (off[:, t] * ratio.sum(-1, keepdim=True) + w[:, t] * ratio)
            updated = raw / raw.sum(-1, keepdim=True)
            b = torch.where(active[:, t, None, None, None], updated, b)
            states.append(b)
        return torch.stack(states, 1), log_draw

    def readout(self, b, previous, t, condition):
        mu, h = self.belief.statistics(b)
        x = torch.cat(((mu - 3.5) / 2.5, h), -1)
        weight = self.gaze.weight
        fix = (F.linear(x, weight[:, :28]) + weight[:, 28:].T[previous][:, None]).log_softmax(-1)
        if self.fast_cuda:
            from .paired_cuda import PathPMF

            pmf = PathPMF.apply(b, self.path.path_nodes)
        else:
            pmf = self.path.reward_distributions(b)
        hp = entropy(pmf)
        cert_n = (fix.exp() * (1.0 - h)).sum(-1)
        cert_p = 1.0 - hp.amin(-1)
        a, p = self.log_certainty[condition].exp().unbind()
        s = (
            self.stop_bias[condition]
            + a * (cert_n - 0.5)
            + p * (cert_p - 0.5)
            + self.count_weight[condition] * t[:, None]
        )
        stop = torch.stack((torch.zeros_like(s), s), -1).log_softmax(-1)
        alpha, penalty = self.log_choice.exp().unbind()
        if self.choice_scope == 'path':
            scores = alpha * ((pmf @ self.rewards - 10.5) / 7.5) - penalty * hp
        else:
            if self.choice_scope == 'depth':
                alpha, penalty = alpha[self.depths], penalty[self.depths]
            scores = F.linear(alpha * x[..., :14] - penalty * h, self.membership)
        return fix, stop, scores.log_softmax(-1)

    def per_history(self, values, fixations, lengths, u, condition, capacity=None):
        t = torch.arange(fixations.size(1) + 1, device=values.device)
        active = t[None] <= lengths[:, None]
        previous = F.pad(fixations, (1, 0)).masked_fill(~active, 0)
        beliefs, scores = self.states(values, previous, active, u, condition)
        # Static packing for graph capture, with every scored state included.
        flat = active.flatten()
        indices = (
            flat.nonzero().flatten() if capacity is None else flat.int().topk(capacity, sorted=False).indices
        )
        outputs = self.readout(
            beliefs.flatten(0, 1)[indices], previous.flatten()[indices], t[indices % len(t)], condition
        )

        def unpack(x):
            result = x.new_zeros(flat.numel(), *x.shape[1:])
            return result.index_copy_(0, indices, x).unflatten(0, active.shape)

        fix, stop, choice = map(unpack, outputs)
        if capacity is not None:
            stop = stop.masked_fill(flat.sum() > capacity, float('nan'))
        rows = torch.arange(len(values), device=values.device)
        targets = (fixations - 1).masked_fill(~active[:, 1:], 0)
        obs = fix[:, :-1].gather(-1, targets[..., None, None].expand(-1, -1, fix.size(2), 1))
        return (
            fix[:, :-1],
            obs.squeeze(-1).masked_fill(~active[:, 1:, None], 0.0),
            stop,
            choice[rows, lengths],
            scores,
        )

    def forward(self, data, u, condition, mean_length, capacity):
        _, obs, stop, choice, scores = self.per_history(
            data.value_indices, data.fixations, data.lengths, u, condition, capacity
        )
        return trajectory_loss(
            obs, stop, choice, data.lengths, data.choices, scores, mean_length, self.terminal_weight
        )

    @torch.no_grad()
    def predict(self, values, fixations, lengths, u, condition):
        return predictions(*self.per_history(values, fixations, lengths, u, condition)[:4], lengths)

    @torch.no_grad()
    def project(self):
        self.belief.memory_retention.clamp_(0.0, 1.0)
        self.belief.log_gamma.clamp_(self.belief.bounds[2, 0], self.belief.bounds[2, 1])
        self.count_weight.clamp_(min=1e-6)

    @torch.no_grad()
    def settings(self):
        a, p = self.log_choice.exp().tolist()
        eta = self.log_certainty.exp().T.tolist()
        return dict(
            q_near=1.0,
            a_far=0.0,
            gamma=self.belief.gamma.tolist(),
            retention=float(self.belief.memory_retention),
            alpha=a,
            penalty=p,
            stop_bias=self.stop_bias.tolist(),
            policy_confirmation_weight=eta[0],
            path_confirmation_weight=eta[1],
            count_weight=self.count_weight.tolist(),
        )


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
