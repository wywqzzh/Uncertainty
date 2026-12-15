"""Two Bayesian sensory updates with identical gaze, stopping and choice readouts."""

import torch
from torch import nn
from torch.nn import functional as F

from uncertainty.belief.observation import ContrastBeliefFilter
from uncertainty.belief.path import PathRewardDistribution
from uncertainty.belief.recursion import belief_sequence
from uncertainty.belief.statistics import entropy, node_value
from uncertainty.decision.choice import packed_node_scores, path_score
from uncertainty.decision.fixation import packed_log_probs
from uncertainty.decision.stop import timed_stop
from uncertainty.training.likelihood import predictions, trajectory_loss


class PairedUpdateModel(nn.Module):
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
        self.terminal_weight = training['terminal_weight']
        if self.terminal_weight != training['choice_weight']:
            raise ValueError('STOP and choice must share the terminal weight')
        if self.method not in ('expected', 'sampled'):
            raise ValueError(self.method)
        n = len(params['joint_contrast']['datasets'])
        self.belief = ContrastBeliefFilter(conditions=n, distances=geometry.distances, **params['belief'])
        for key, value in params['fixed_observation'].items():
            delattr(self.belief, key)
            self.belief.register_buffer(key, torch.tensor(value, dtype=torch.double))
        self.uses_history = params.get("gaze", "belief") == "tree_history"
        if self.uses_history:
            from uncertainty.decision.tree_history import TreeHistoryPolicy

            self.gaze = TreeHistoryPolicy()
        else:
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
        self.count_weight = nn.Parameter(torch.full((n,), self.count_floor, dtype=torch.double))

    def states(self, values, previous, active, u, condition, initial=None):
        return belief_sequence(
            self.belief, self.method, values, previous, active, u, condition, initial, self.fast_cuda
        )

    def fixation_log_probs(self, x, previous, last=None, t=None):
        if self.uses_history:
            if last is None or t is None:
                raise ValueError("Hybrid gaze requires the visit history through the current state")
            return self.gaze(previous, last, t)
        return packed_log_probs(self.gaze.weight, x, previous)

    def stop_log_probs(self, fix, h, hp, t, condition):
        return timed_stop(
            fix,
            h,
            hp,
            t,
            self.stop_bias[condition],
            self.log_certainty[condition],
            self.count_weight[condition],
        )

    def choice_log_probs(self, x, h, pmf, hp):
        alpha, penalty = self.log_choice.exp().unbind()
        if self.choice_scope == 'path':
            scores = path_score(pmf, self.rewards, hp, alpha, penalty)
        else:
            depths = self.depths if self.choice_scope == 'depth' else None
            scores = packed_node_scores(x, h, self.membership, alpha, penalty, depths)
        return scores.log_softmax(-1)

    def readout(self, b, previous, t, condition, last=None):
        mu, h = self.belief.statistics(b)
        x = torch.cat((node_value(mu), h), -1)
        fix = self.fixation_log_probs(x, previous, last, t)
        if self.fast_cuda:
            from uncertainty.kernels.path import PathPMF

            pmf = PathPMF.apply(b, self.path.path_nodes)
        else:
            pmf = self.path.reward_distributions(b)
        hp = entropy(pmf)
        stop = self.stop_log_probs(fix, h, hp, t, condition)
        return fix, stop, self.choice_log_probs(x, h, pmf, hp)

    def per_history(self, values, fixations, lengths, u, condition, capacity=None):
        t = torch.arange(fixations.size(1) + 1, device=values.device)
        active = t[None] <= lengths[:, None]
        previous = F.pad(fixations, (1, 0)).masked_fill(~active, 0)
        beliefs, scores = self.states(values, previous, active, u, condition)
        # Static packing for graph capture, with every scored state included.
        flat = active.flatten()
        indices = (
            flat.nonzero().flatten()
            if capacity is None
            else flat.int().topk(capacity, sorted=False).indices
        )
        last = self.gaze.visits(previous).flatten(0, 1)[indices] if self.uses_history else None
        outputs = self.readout(
            beliefs.flatten(0, 1)[indices], previous.flatten()[indices], t[indices % len(t)], condition, last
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
