"""Belief-guided and Hybrid search, decision probabilities and trajectory losses."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.models.belief import (
    Belief,
    entropy,
    node_value,
    path_buffers,
    path_distribution,
)
from uncertainty.models.history import TreeHistoryPolicy


class BayesianSearch(nn.Module):
    def __init__(self, config, geometry):
        super().__init__()
        params = config['model']
        if params['fixed_observation'] != {'q_near': 1.0, 'a_far': 0.0} or params['fixation_bias']:
            raise ValueError("Paired updates require fixed endpoints (1, 0) and unbiased gaze")
        self.count_floor = float(params['count_floor'])
        if not 0 < self.count_floor < float('inf'):
            raise ValueError("count_floor must be finite and positive")
        self.fast_cuda = False
        self.method = params['kind']
        training = config['training']
        if training['terminal_weight'] != 1 or training['choice_weight'] != 1:
            raise ValueError('Expected unit STOP and choice weights')
        if self.method not in ('expected', 'sampled'):
            raise ValueError(self.method)
        n = len(params['joint_contrast']['datasets'])
        init = params["initial"]
        if len(init["gamma"]) != n:
            raise ValueError("Expected one gamma per condition.")
        observation = dict(params["belief"])
        observation["initial"] = {**params["fixed_observation"], "gamma": init["gamma"]}
        self.belief = Belief(distances=geometry.distances, fixed_endpoints=True, **observation)
        self.uses_history = params.get("gaze", "belief") == "tree_history"
        if self.uses_history:
            self.gaze = TreeHistoryPolicy(geometry)
        else:
            self.gaze = nn.Linear(43, 14, bias=False, dtype=torch.double)
        self.path = path_buffers(geometry.paths)
        self.register_buffer('rewards', torch.arange(3, 19, dtype=torch.double))
        if params['choice_scope'] != 'depth':
            raise ValueError('Expected depth-weighted choice')
        coefficients = torch.tensor([init['alpha'], init['penalty']], dtype=torch.double)
        coefficients = (coefficients / 3)[:, None].repeat(1, 3)
        paths = self.path.path_nodes
        self.register_buffer('membership', F.one_hot(paths, 14).sum(1).double(), persistent=False)
        depths = torch.empty(14, dtype=torch.long)
        for level in range(3):
            depths[paths[:, level]] = level
        self.register_buffer('depths', depths, persistent=False)
        self.log_choice = nn.Parameter(coefficients.log())
        self.stop_bias = nn.Parameter(torch.full((n,), init['stop_bias'], dtype=torch.double))
        weights = torch.tensor(
            [init['policy_confirmation_weight'], init['path_confirmation_weight']],
            dtype=torch.double,
        )
        self.log_certainty = nn.Parameter(weights.log().repeat(n, 1))
        self.count_weight = nn.Parameter(torch.full((n,), self.count_floor, dtype=torch.double))

    def states(self, values, previous, active, u, condition, initial=None):
        return self.belief.sequence(
            self.method, values, previous, active, u, condition, initial, self.fast_cuda
        )

    def fixation(self, x, previous, *, last=None, t=None):
        if self.uses_history:
            if last is None or t is None:
                raise ValueError("Hybrid gaze requires the visit history through the current state")
            return self.gaze(previous, last, t)
        return packed_log_probs(self.gaze.weight, x, previous)

    def stop(self, fix, h, hp, t, condition):
        node, path = confirmations(fix.exp(), h, hp)
        a, p = self.log_certainty[condition].exp().unbind()
        score = self.stop_bias[condition] + a * (node - 0.5) + p * (path - 0.5)
        score = score + self.count_weight[condition] * t[:, None]
        return torch.stack((torch.zeros_like(score), score), -1).log_softmax(-1)

    def choice(self, x, h):
        alpha, penalty = self.log_choice.exp().unbind()
        scores = packed_node_scores(x, h, self.membership, alpha, penalty, self.depths)
        return scores.log_softmax(-1)

    def readout(self, b, previous, t, condition, last=None):
        mu, h = self.belief.statistics(b)
        x = torch.cat((node_value(mu), h), -1)
        fix = self.fixation(x, previous, last=last, t=t)
        pmf = path_distribution(b, self.path, fast_cuda=self.fast_cuda)
        hp = entropy(pmf)
        stop = self.stop(fix, h, hp, t, condition)
        return fix, stop, self.choice(x, h)

    def forward(self, batch, condition, *, uniforms=None, capacity=None):
        """Compute per-history log probabilities without reading path choices."""
        values, fixations, lengths = batch.value_indices, batch.fixations, batch.lengths
        t = torch.arange(fixations.size(1) + 1, device=values.device)
        active = t[None] <= lengths[:, None]
        previous = F.pad(fixations, (1, 0)).masked_fill(~active, 0)
        beliefs, scores = self.states(values, previous, active, uniforms, condition)
        # Static packing for graph capture, with every scored state included.
        flat = active.flatten()
        indices = (
            flat.nonzero().flatten()
            if capacity is None
            else flat.int().topk(capacity, sorted=False).indices
        )
        last = self.gaze.visits(previous).flatten(0, 1)[indices] if self.uses_history else None
        outputs = self.readout(
            beliefs.flatten(0, 1)[indices],
            previous.flatten()[indices],
            t[indices % len(t)],
            condition,
            last,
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

    @staticmethod
    def loss(outputs, batch, mean_length):
        _, obs, stop, choice, scores = outputs
        return trajectory_loss(obs, stop, choice, batch.lengths, batch.choices, scores, mean_length)

    @torch.no_grad()
    def predict(self, batch, condition, *, uniforms=None):
        outputs = self(batch, condition, uniforms=uniforms)
        return predictions(*outputs[:4], batch.lengths)

    @torch.no_grad()
    def project(self):
        self.belief.memory_retention.clamp_(0.0, 1.0)
        self.belief.log_gamma.clamp_(self.belief.bounds[2, 0], self.belief.bounds[2, 1])
        self.count_weight.clamp_(min=self.count_floor)

    @torch.no_grad()
    def settings(self):
        a, p = self.log_choice.exp().tolist()
        eta = self.log_certainty.exp().T.tolist()
        return dict(
            q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far),
            gamma=self.belief.gamma.tolist(),
            retention=float(self.belief.memory_retention),
            alpha=a,
            penalty=p,
            stop_bias=self.stop_bias.tolist(),
            policy_confirmation_weight=eta[0],
            path_confirmation_weight=eta[1],
            count_weight=self.count_weight.tolist(),
        )


def packed_node_scores(x, h, membership, alpha, penalty, depths):
    return F.linear(alpha[depths] * x[..., :14] - penalty[depths] * h, membership)


def packed_log_probs(weight, x, previous):
    # Index the one-hot part once per state, shared by all chains.
    return (F.linear(x, weight[:, :28]) + weight[:, 28:].T[previous][:, None]).log_softmax(-1)


def confirmations(policy, node_entropy, path_entropy):
    return (policy * (1.0 - node_entropy)).sum(-1), 1.0 - path_entropy.amin(-1)


def trajectory_loss(observed, stop, choice, lengths, labels, log_draw, mean_length):
    """Normalize gaze by the training mean and give STOP and choice unit weight."""
    k = stop.size(-2)
    active = (
        torch.arange(observed.size(1), device=lengths.device)[None, :, None]
        < lengths[:, None, None]
    )
    gaze = observed.masked_fill(~active, 0.0)
    events = gaze + stop[:, :-1, :, 0].masked_fill(~active, 0.0)
    after = events.cumsum(1)
    prefix = events.sum(1)
    selected = choice.gather(-1, labels[:, None, None].expand(-1, k, 1)).squeeze(-1)
    full = (
        prefix + stop[torch.arange(len(lengths), device=lengths.device), lengths, :, 1] + selected
    )

    def weighted(logmean):
        gaze_logp = (logmean(after) - logmean(after - gaze)).sum(1)
        joint = logmean(full)
        return joint + (1 / mean_length - 1) * gaze_logp

    if k == 1:
        return -weighted(lambda x: x.squeeze(-1)).mean()
    likelihood = weighted(lambda x: x.logsumexp(-1) - math.log(k))
    # Score-function gradient of the sampling distribution. Each baseline excludes
    # the history it multiplies, and the correction is exactly zero in forward.
    with torch.no_grad():
        mask = torch.eye(k, dtype=torch.bool, device=lengths.device)
        loo = weighted(
            lambda x: x.unsqueeze(-2).masked_fill(mask, -math.inf).logsumexp(-1) - math.log(k - 1)
        )
        advantage = likelihood[:, None] - loo
    return -(likelihood + (advantage * (log_draw - log_draw.detach())).sum(-1)).mean()


def predictions(gaze, observed, stop, choice, lengths):
    """Filter with past events only, conditioning gaze on Continue and choice on STOP."""
    prefix = F.pad((observed + stop[:, :-1, :, 0]).cumsum(1), (0, 0, 1, 0))
    joint = prefix.unsqueeze(-1) + stop
    hazard = joint.logsumexp(2).log_softmax(-1)
    next_gaze = (gaze + joint[:, :-1, :, 0].log_softmax(-1).unsqueeze(-1)).logsumexp(2)
    weights = joint[torch.arange(len(lengths), device=lengths.device), lengths, :, 1].log_softmax(
        -1
    )
    paths = (choice + weights.unsqueeze(-1)).logsumexp(1)
    return next_gaze, paths, (-(2 * weights).logsumexp(1)).exp(), hazard


def joint_loss(model, outputs, batch, train_mean_length):
    """Masked likelihood and mean gamma penalty for the two reference models."""
    fixation_logits, stop_logits, choice_logits = outputs[:3]
    lengths = batch.lengths
    batch_size, steps, _ = fixation_logits.shape
    active = torch.arange(steps, device=fixation_logits.device)[None, :] < lengths[:, None]
    logits = fixation_logits[active]
    targets = batch.fixations[active] - 1
    fixation = F.cross_entropy(logits, targets, reduction="sum")

    states = torch.arange(stop_logits.shape[1], device=stop_logits.device)[None, :]
    continue_mask = states < lengths[:, None]
    terminal_mask = states == lengths[:, None]
    stop_log_probability = stop_logits.log_softmax(-1)
    stop = (
        -(
            stop_log_probability[..., 0][continue_mask].sum()
            + stop_log_probability[..., 1][terminal_mask].sum()
        )
        / batch_size
    )
    choice = F.cross_entropy(choice_logits, batch.choices, reduction="sum")
    return (
        fixation / (batch_size * train_mean_length)
        + stop
        + choice / batch_size
        + model.gamma_lambda * model.belief.gamma.mean()
    )
