"""Task-reward policies with frozen categorical perception (no monkey labels).

The environment owns hidden rewards. The actor sees beliefs, condition, previous
fixation and (for the MLP policy) elapsed count only. Terminal choice uses either
the weak-optimal posterior or the original mean-entropy readout. Any genuinely
tied best path earns full reward.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .path_confidence import PathComparison
from .path_entropy_choice import PathEntropyChoiceModel
from .node_path_choice import NodePathChoiceModel


def categorical_sample(probability, uniform):
    """Inverse-CDF sampling with explicit randomness, including zero-mass bins."""
    return (uniform[..., None] >= probability.cumsum(-1)).sum(-1).clamp_max(probability.shape[-1]-1)


class FrozenObservation(nn.Module):
    def __init__(self, kernels, priors, retention, paths):
        super().__init__()
        self.register_buffer('kernels', kernels.detach().clone().double())
        self.register_buffer('priors', priors.detach().clone().double())
        self.register_buffer('retention', retention.detach().clone().double())
        self.comparison = PathComparison(paths)

    def initial(self, condition):
        return self.priors[condition, None, :].expand(-1, 14, -1).clone()

    @staticmethod
    def statistics(beliefs):
        values = torch.arange(1, 7, device=beliefs.device, dtype=beliefs.dtype)
        mean = (beliefs*values).sum(-1)
        entropy = -(beliefs*beliefs.clamp_min(torch.finfo(beliefs.dtype).tiny).log()).sum(-1)/math.log(6.)
        return mean, entropy

    def update(self, belief, condition, fixation, observations):
        """Condition on an actual observation; no hidden values in this interface."""
        prior = self.priors[condition, None, :]
        memory = self.retention[condition, None, None]
        predicted = memory*belief + (1-memory)*prior
        kernels = self.kernels[condition, fixation]
        likelihood = kernels.gather(-2, observations[..., None, None].expand(-1, -1, 1, 6)).squeeze(-2)
        joint = predicted*likelihood
        return joint/joint.sum(-1, keepdim=True)

    def observe(self, belief, hidden_values, condition, fixation, uniform):
        """Environment-only sensory sampling; values are zero-based categories."""
        kernels = self.kernels[condition, fixation]
        probability = kernels.gather(-1, hidden_values[..., None, None].expand(-1, -1, 6, 1)).squeeze(-1)
        observations = categorical_sample(probability, uniform)
        return self.update(belief, condition, fixation, observations), observations

    def choice(self, belief):
        _, weak_probability, _ = self.comparison(belief)
        return weak_probability.argmax(-1), weak_probability

    def reward(self, hidden_values, choice):
        totals = (hidden_values[:, self.comparison.rewards.path_nodes]+1).sum(-1)
        selected = totals.gather(-1, choice[:, None]).squeeze(-1)
        regret = totals.max(-1).values-selected
        return (regret == 0).double(), regret

    def optimal_paths(self, hidden_values):
        totals = (hidden_values[:, self.comparison.rewards.path_nodes]+1).sum(-1)
        return totals == totals.amax(-1, keepdim=True)


class OptimalPolicy(nn.Module):
    """Shared actor-critic; no trainable sensory or terminal-choice parameters."""
    def __init__(self, conditions, widths=(64, 32)):
        super().__init__()
        self.conditions = conditions
        self.widths = tuple(widths)
        inputs = 84+15+conditions+1
        self.encoder = nn.Sequential(nn.Linear(inputs, widths[0]), nn.Tanh(),
                                     nn.Linear(widths[0], widths[1]), nn.Tanh())
        self.fixation_head = nn.Linear(widths[1], 14)
        self.stop_head = nn.Linear(widths[1], 1)
        self.value_head = nn.Linear(widths[1], 1)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=1.)
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.fixation_head.weight, gain=.01)
        nn.init.orthogonal_(self.stop_head.weight, gain=.01)
        nn.init.constant_(self.stop_head.bias, -2.)

    def features(self, belief, previous, condition, count, max_fixations):
        budget = torch.full_like(condition, float(count)/max(1, max_fixations), dtype=torch.float32)
        return torch.cat(((6*belief.flatten(1)-1).float(), F.one_hot(previous, 15).float(),
                          F.one_hot(condition, self.conditions).float(), budget[:, None]), -1)

    def forward(self, features):
        hidden = self.encoder(features)
        fixation = self.fixation_head(hidden).log_softmax(-1)
        stop = self.stop_head(hidden)
        # Actions 0..13: continue and look at node 1..14. Action 14: stop.
        log_probability = torch.cat((F.logsigmoid(-stop)+fixation, F.logsigmoid(stop)), -1)
        return log_probability, self.value_head(hidden).squeeze(-1)


class MeanEntropyPolicy(nn.Module):
    """Original path or node mean/entropy readouts with a separate critic.

    Cached feature 43 is path certainty. Condition and elapsed count are critic
    inputs only; fixation uses 0:43, STOP uses the two original certainties.
    """

    def __init__(self, environment, *, node_weights=False):
        super().__init__()
        self.node_weights = node_weights
        self.conditions = len(environment.priors)
        paths = environment.comparison.rewards.path_nodes.cpu().numpy()+1
        if node_weights:
            self.readout = NodePathChoiceModel(environment, paths, stop_confirmation={},
                value_weights=(2.5,)*14, entropy_weights=(1.,)*14, weight_scope='node')
        else:
            self.readout = PathEntropyChoiceModel(environment, paths, stop_confirmation={})
        self.value = nn.Sequential(nn.Linear(44+self.conditions+1, 32, dtype=torch.float64),
                                   nn.Tanh(), nn.Linear(32, 1, dtype=torch.float64))

    def features(self, belief, previous, condition, count, max_fixations):
        state = self.readout.state_features(belief, previous)
        pmf = self.readout.stop_confirmation.path_rewards.reward_distributions(belief)
        entropy = -(pmf*pmf.clamp_min(torch.finfo(pmf.dtype).tiny).log()).sum(-1)/math.log(16.)
        certainty = 1.-entropy.amin(-1)
        time = torch.full_like(certainty, float(count)/max(1, max_fixations))
        return torch.cat((state, certainty[:, None],
                          F.one_hot(condition, self.conditions).to(state.dtype), time[:, None]), -1)

    def forward(self, features):
        fixation = self.readout.fixation_head(features[:, :43]).log_softmax(-1)
        node_certainty = (fixation.exp()*(1.-features[:, 14:28])).sum(-1)
        stop = self.readout.stop_confirmation.from_certainties(node_certainty, features[:, 43])[:, 1:2]
        log_probability = torch.cat((F.logsigmoid(-stop)+fixation, F.logsigmoid(stop)), -1)
        return log_probability, self.value(features).squeeze(-1)

    def choice_logits(self, belief):
        if self.node_weights:
            mean, entropy = self.readout.belief.statistics(belief)
            features = torch.cat(((mean-3.5)/2.5, entropy), -1)
            return self.readout.choice_logits(features)
        return self.readout.choice_logits(belief)

    def choice(self, belief, condition=None):
        logits = self.choice_logits(belief)
        return logits.argmax(-1), logits.softmax(-1)

    def choice_loss(self, belief, optimal_paths, condition=None):
        """Only generated TRAIN terminal states; all genuinely tied best paths count."""
        logits = self.choice_logits(belief.detach())
        return (logits.logsumexp(-1)-logits.masked_fill(~optimal_paths, -torch.inf).logsumexp(-1)).mean()

    def choice_parameters(self):
        if self.node_weights:
            return (self.readout.raw_value_weights, self.readout.raw_entropy_weights)
        return (self.readout.raw_entropy_weight, self.readout.raw_choice_temperature)

    def policy_parameters(self):
        return (*self.readout.fixation_head.parameters(), *self.readout.stop_confirmation.parameters(),
                *self.value.parameters())

    @torch.no_grad()
    def parameters_summary(self):
        if self.node_weights:
            return dict(value_weights=self.readout.value_weights.cpu().tolist(),
                        entropy_weights=self.readout.entropy_weights.cpu().tolist(),
                        **self.readout.stop_confirmation.parameters_summary())
        return dict(entropy_weight=float(self.readout.entropy_weight),
                    choice_temperature=float(self.readout.choice_temperature),
                    **self.readout.stop_confirmation.parameters_summary())


class GroupedMeanEntropyPolicy(nn.Module):
    """Independent No mask readouts; the two mask conditions share readouts.

    Condition selects the parameter group only. Time and condition one-hot
    remain absent from the fixation, STOP and choice formulas within a group.
    The two critics are separate and never supply action logits.
    """

    def __init__(self, environment, *, node_weights=False):
        super().__init__()
        if len(environment.priors) != 3:
            raise ValueError('Expected No mask, c1 and c0.25 in this order.')
        self.groups = nn.ModuleList([MeanEntropyPolicy(environment, node_weights=node_weights) for _ in range(2)])

    def features(self, belief, previous, condition, count, max_fixations):
        return self.groups[0].features(belief, previous, condition, count, max_fixations)

    def forward(self, features):
        no_mask = features[:, 44].bool()
        first_logp, first_value = self.groups[0](features)
        mask_logp, mask_value = self.groups[1](features)
        return (torch.where(no_mask[:, None], first_logp, mask_logp),
                torch.where(no_mask, first_value, mask_value))

    def choice_logits(self, belief, condition):
        return torch.where((condition == 0)[:, None],
                           self.groups[0].choice_logits(belief),
                           self.groups[1].choice_logits(belief))

    def choice(self, belief, condition):
        logits = self.choice_logits(belief, condition)
        return logits.argmax(-1), logits.softmax(-1)

    def choice_loss(self, belief, optimal_paths, condition):
        logits = self.choice_logits(belief.detach(), condition)
        # Equal TRAIN samples per condition, hence equal condition weighting.
        return (logits.logsumexp(-1)-logits.masked_fill(~optimal_paths, -torch.inf).logsumexp(-1)).mean()

    def choice_parameters(self):
        return tuple(p for group in self.groups for p in group.choice_parameters())

    def policy_parameters(self):
        return tuple(p for group in self.groups for p in group.policy_parameters())

    def parameters_summary(self):
        return {name: group.parameters_summary() for name, group in zip(('no_mask', 'mask'), self.groups)}


@torch.no_grad()
def rollout(actor, environment, hidden_values, condition, *, max_fixations, cost,
            generator=None, greedy=False, collect=False,
            observation_uniform=None):
    """Complete episodes, including zero fixations and forced budget termination.

    No policy gradient is assigned to the forced terminal action at the cap.
    Time is the number of acquired node fixations; initial central sensing is free.
    """
    device, batch = hidden_values.device, len(hidden_values)
    episode_cost = torch.as_tensor(cost, device=device, dtype=torch.float64).expand(batch)
    if observation_uniform is None:
        observation_uniform = torch.rand((batch, max_fixations+1, 14), device=device,
                                         dtype=torch.float64, generator=generator)
    action_uniform = torch.rand((batch, max_fixations+1), device=device, generator=generator)
    belief = environment.initial(condition)
    previous = torch.zeros(batch, dtype=torch.long, device=device)
    belief, _ = environment.observe(belief, hidden_values, condition, previous, observation_uniform[:, 0])
    active = torch.ones(batch, dtype=torch.bool, device=device)
    lengths = previous.clone()
    choices = previous.clone()
    truncated = torch.zeros_like(active)
    sequence = torch.zeros((batch, max_fixations), dtype=torch.long, device=device)
    confidence = torch.zeros(batch, dtype=torch.float64, device=device)
    samples = []
    for t in range(max_fixations+1):
        indices = active.nonzero().flatten()
        if not len(indices):
            break
        features = actor.features(belief[indices], previous[indices], condition[indices], t, max_fixations)
        log_probability, value = actor(features)
        if greedy:
            # Same hierarchical decisions as training: stop first, then fixation.
            action = log_probability[:, :14].argmax(-1)
            action[log_probability[:, 14].exp() >= .5] = 14
        else:
            action = categorical_sample(log_probability.exp(), action_uniform[indices, t])
        if t == max_fixations:
            truncated[indices] = action != 14
            action.fill_(14)
        elif collect:
            samples.append((features, action, log_probability.gather(-1, action[:, None]).squeeze(-1),
                            value, indices, torch.full_like(indices, t)))
        stopping = action == 14
        stopped = indices[stopping]
        if len(stopped):
            if hasattr(actor, 'choice'):
                choice, probability = actor.choice(belief[stopped], condition[stopped])
            else:
                choice, probability = environment.choice(belief[stopped])
            choices[stopped] = choice
            confidence[stopped] = probability.gather(-1, choice[:, None]).squeeze(-1)
            lengths[stopped] = t
            active[stopped] = False
        continuing = indices[~stopping]
        if len(continuing):
            fixation = action[~stopping]+1
            sequence[continuing, t] = fixation
            belief[continuing], _ = environment.observe(
                belief[continuing], hidden_values[continuing], condition[continuing], fixation,
                observation_uniform[continuing, t+1])
            previous[continuing] = fixation
    success, regret = environment.reward(hidden_values, choices)
    result = dict(lengths=lengths, choices=choices, truncated=truncated, fixations=sequence,
                  success=success, regret=regret, confidence=confidence,
                  task_return=success-episode_cost*lengths.double(), terminal_belief=belief)
    if collect and samples:
        features, action, old_logp, value, episode, time = [torch.cat(items) for items in zip(*samples)]
        returns = (success[episode]-episode_cost[episode]*(lengths[episode]-time).double()).float()
        result['training'] = dict(features=features, action=action, old_logp=old_logp,
                                  value=value, returns=returns, episode=episode, time=time)
    return result


def ppo_update(actor, optimizer, samples, *, epochs=4, minibatch=1024, clip=.2,
               entropy_weight=.01, generator=None):
    """Undiscounted complete-episode returns; PPO changes no task reward."""
    advantage = samples['returns']-samples['value']
    advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-6)
    size = len(advantage)
    records = []
    for _ in range(epochs):
        order = torch.randperm(size, device=advantage.device, generator=generator)
        for ids in order.split(minibatch):
            logp, value = actor(samples['features'][ids])
            taken = logp.gather(-1, samples['action'][ids, None]).squeeze(-1)
            ratio = (taken-samples['old_logp'][ids]).exp()
            policy_loss = -torch.minimum(ratio*advantage[ids], ratio.clamp(1-clip, 1+clip)*advantage[ids]).mean()
            value_loss = .5*(value-samples['returns'][ids]).square().mean()
            entropy = -(logp.exp()*logp).sum(-1).mean()
            loss = policy_loss+value_loss-entropy_weight*entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            parameters = [p for group in optimizer.param_groups for p in group['params']]
            nn.utils.clip_grad_norm_(parameters, .5, error_if_nonfinite=True)
            optimizer.step()
            records.append(torch.stack((policy_loss.detach(), value_loss.detach(), entropy.detach())))
    return torch.stack(records).mean(0).cpu().tolist()
