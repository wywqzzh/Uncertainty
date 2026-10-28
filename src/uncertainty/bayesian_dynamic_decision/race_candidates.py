"""Three isolated joint-race experiments: belief inputs, depth and observations."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_race import AdaptiveBoundaryRace, BoundarySimulation
from .joint_race import ContrastBeliefFilter
from .race_simulation import diffusion_interval

CANDIDATES = ('full_belief', 'deeper_network', 'sampled_observation')


class CandidateBeliefFilter(ContrastBeliefFilter):
    """The same observation kernel, optionally retaining sampled observations."""

    def __init__(self, *, sampled=False, temperature=.5, **kwargs):
        super().__init__(**kwargs)
        self.sampled = sampled
        self.temperature = temperature

    def observation_kernels(self, condition=0):
        return super().observation_kernels(condition)

    def conditioned_step(self, belief, kernels, observation):
        if self.memory_retention is not None:
            belief = self.memory_retention * belief + (1. - self.memory_retention) * self.prior
        joint = belief.unsqueeze(-2) * kernels
        denominator = joint.sum(-1, keepdim=True)
        posterior = joint / denominator.masked_fill(denominator == 0., 1.)
        updated = (observation[..., None] * posterior).sum(-2)
        return updated / updated.sum(-1, keepdim=True)

    def sampled_step(self, belief, value_indices, kernels, gumbels):
        probability = kernels.gather(-1, value_indices[..., None, None].expand(-1, -1, 6, 1))[..., 0]
        log_probability = probability.clamp_min(torch.finfo(probability.dtype).tiny).log()
        log_probability = log_probability.masked_fill(probability == 0., -torch.inf)
        scores = log_probability + gumbels
        index = scores.argmax(-1)
        hard = F.one_hot(index, 6).to(belief.dtype)
        if torch.is_grad_enabled():
            soft = (scores / self.temperature).softmax(-1)
            # Exact categorical observations forward; biased relaxed gradients backward.
            observation = hard - soft.detach() + soft
        else:
            observation = hard
        return self.conditioned_step(belief, kernels, observation), index

    @staticmethod
    def gumbels(shape, device, *, generator=None):
        uniform = torch.rand(shape, dtype=torch.float64, device=device, generator=generator)
        uniform = uniform.clamp_min(torch.finfo(uniform.dtype).tiny)
        return -(-uniform.log()).log()

    def forward(self, value_indices, fixations, lengths, condition=0, *, noise=None):
        if not self.sampled:
            return super().forward(value_indices, fixations, lengths, condition)
        n, steps = fixations.shape
        if noise is None:
            noise = self.gumbels((n, steps + 1, 14, 6), value_indices.device)
        kernels = self.observation_kernels(condition)
        belief, _ = self.sampled_step(self.prior.expand(n, 14, 6), value_indices,
                                     kernels[0].expand(n, -1, -1, -1), noise[:, 0])
        states = [belief]
        for time in range(steps):
            active = time < lengths
            source = fixations[:, time].masked_fill(~active, 0)
            updated, _ = self.sampled_step(belief, value_indices, kernels[source], noise[:, time + 1])
            belief = torch.where(active[:, None, None], updated, belief)
            states.append(belief)
        return torch.stack(states, 1)


def mix_histories(fixation, stop, choice, beliefs, fixations, lengths):
    """Causal latent-history filtering; STOP precedes the next fixation.

    Inputs have batch, particle axes. History weights contain only earlier
    observed fixations and survival. The final choice is conditional on STOP;
    its label never enters the filter or earlier predictions.
    """
    n, particles, steps, _ = fixation.shape
    log_fixation, log_stop, log_choice = (x.log_softmax(-1) for x in (fixation, stop, choice))
    log_history = fixation.new_zeros((n, particles))
    fixation_states, stop_states, belief_states = [], [], []
    terminal_choice = choice.new_zeros((n, 8))
    for time in range(steps + 1):
        weights = log_history.log_softmax(1)
        stop_states.append(torch.logsumexp(weights[..., None] + log_stop[:, :, time], 1))
        belief_states.append((weights.exp()[..., None, None] * beliefs[:, :, time]).sum(1))
        stop_weights = (log_history + log_stop[:, :, time, 1]).log_softmax(1)
        current_choice = torch.logsumexp(stop_weights[..., None] + log_choice, 1)
        terminal_choice = torch.where((lengths == time)[:, None], current_choice, terminal_choice)
        if time == steps:
            break
        continue_weights = (log_history + log_stop[:, :, time, 0]).log_softmax(1)
        fixation_states.append(torch.logsumexp(continue_weights[..., None] + log_fixation[:, :, time], 1))
        target = (fixations[:, time] - 1).clamp_min(0)
        observed = log_fixation[:, :, time].gather(-1, target[:, None, None].expand(-1, particles, 1))[..., 0]
        updated = continue_weights + observed
        log_history = torch.where((lengths > time)[:, None], updated, log_history)
    fix = torch.stack(fixation_states, 1) if steps else fixation.new_empty((n, 0, 14))
    return fix, torch.stack(stop_states, 1), terminal_choice, torch.stack(belief_states, 1)


class CandidateRace(AdaptiveBoundaryRace):
    """Fixed-bound F8-8 with exactly one of the three experimental changes."""

    def __init__(self, belief, paths, *, candidate, train_particles=4, evaluation_particles=32, **kwargs):
        if candidate not in CANDIDATES:
            raise ValueError(f'Unknown race candidate: {candidate}')
        super().__init__(belief, paths, **kwargs)
        self.candidate = candidate
        self.train_particles = train_particles
        self.evaluation_particles = evaluation_particles
        if candidate == 'full_belief':
            self.fixation_head = nn.Linear(99, 14, dtype=torch.float64)
            self.drift_encoder[0] = nn.Linear(84, 8, dtype=torch.float64)
        elif candidate == 'deeper_network':
            self.fixation_head = nn.Sequential(nn.Linear(43, 32, dtype=torch.float64), nn.Tanh(),
                nn.Linear(32, 16, dtype=torch.float64), nn.Tanh(), nn.Linear(16, 14, dtype=torch.float64))
            self.drift_encoder.extend([nn.Linear(8, 8, dtype=torch.float64), nn.Tanh()])

    def features(self, beliefs, fixations, lengths):
        if self.candidate != 'full_belief':
            return super().features(beliefs, fixations, lengths)
        active = torch.arange(beliefs.shape[1], device=lengths.device)[None] <= lengths[:, None]
        previous = torch.cat((fixations.new_zeros((len(lengths), 1)), fixations), 1).masked_fill(~active, 0)
        features = torch.cat((beliefs.flatten(-2), F.one_hot(previous, 15).to(beliefs.dtype)), -1)
        return features.masked_fill(~active[..., None], 0.)

    def state_features(self, beliefs, previous_fixations):
        if self.candidate != 'full_belief':
            return super().state_features(beliefs, previous_fixations)
        if beliefs.ndim == 2:
            beliefs = beliefs.unsqueeze(0)
        previous = torch.as_tensor(previous_fixations, dtype=torch.long, device=beliefs.device).reshape(-1)
        previous = previous.expand(len(beliefs))
        return torch.cat((beliefs.flatten(-2), F.one_hot(previous, 15).to(beliefs.dtype)), -1)

    def drifts(self, beliefs):
        if self.candidate != 'full_belief':
            return super().drifts(beliefs)
        return self.drift_head(self.drift_encoder(beliefs.flatten(-2)))

    def particle_beliefs(self, value_indices, fixations, lengths, condition, particles, noise=None):
        values = value_indices.repeat_interleave(particles, 0)
        targets = fixations.repeat_interleave(particles, 0)
        counts = lengths.repeat_interleave(particles, 0)
        noise = None if noise is None else noise.flatten(0, 1)
        beliefs = self.belief(values, targets, counts, condition, noise=noise)
        return beliefs, targets, counts

    def forward(self, value_indices, fixations, lengths, condition=0, *, particles=None, noise=None):
        if self.candidate != 'sampled_observation':
            beliefs = self.belief(value_indices, fixations, lengths, condition)
            return self.forward_beliefs(beliefs, fixations, lengths)
        if particles is None:
            particles = self.train_particles if self.training else self.evaluation_particles
        # The reference grid is large: evaluation streams four histories at a
        # time, then combines their probabilities. Training retains all four.
        chunk = particles if torch.is_grad_enabled() else min(particles, 4)
        if noise is None:
            noise = self.belief.gumbels((len(lengths), particles, fixations.shape[1] + 1, 14, 6), value_indices.device)
        parts = []
        for start in range(0, particles, chunk):
            count = min(chunk, particles - start)
            beliefs, targets, counts = self.particle_beliefs(value_indices, fixations, lengths, condition,
                                                            count, noise[:, start:start + count])
            output = self.forward_beliefs(beliefs, targets, counts)
            parts.append([x.reshape(len(lengths), count, *x.shape[1:]) for x in output])
        outputs = [torch.cat([part[j] for part in parts], 1) for j in range(4)]
        return mix_histories(*outputs, fixations, lengths)

    def observation_penalty(self):
        return self.gamma_lambda * self.belief.gamma.mean()

    @torch.no_grad()
    def parameters_summary(self):
        result = dict(candidate=self.candidate, boundary=float(self.boundary), q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far), history_weight=float(self.history_weight),
            gamma=self.belief.gamma.cpu().tolist())
        if self.belief.memory_retention is not None:
            result['memory_retention'] = float(self.belief.memory_retention)
        return result


@dataclass
class CandidateSimulation(BoundarySimulation):
    observations: np.ndarray  # Sampled category 0..5; -1 for mean-posterior candidates/padding.


@torch.no_grad()
def simulate_candidate(model, value_indices, *, max_fixations=30, seed=1234):
    """One actual sensory history per generated task, then an exact interval race."""
    model.eval()
    device = value_indices.device
    generator = torch.Generator(device=device).manual_seed(seed)
    n = len(value_indices)
    dtype = torch.float64
    fixations = torch.full((n, max_fixations), -1, dtype=torch.long, device=device)
    lengths = torch.zeros(n, dtype=torch.long, device=device)
    choices, truncated = torch.zeros_like(lengths), torch.zeros(n, dtype=torch.bool, device=device)
    evidence = torch.full((n, max_fixations + 1, 8), torch.nan, dtype=dtype, device=device)
    times = torch.full((n, max_fixations + 1), torch.nan, dtype=dtype, device=device)
    boundaries = torch.full_like(times, torch.nan)
    beliefs = torch.full((n, max_fixations + 1, 14, 6), torch.nan, dtype=dtype, device=device)
    observations = torch.full((n, max_fixations + 1, 14), -1, dtype=torch.long, device=device)
    kernels = model.belief.observation_kernels()

    def observe(belief, values, kernel):
        if model.belief.sampled:
            noise = model.belief.gumbels((*values.shape, 6), device, generator=generator)
            return model.belief.sampled_step(belief, values, kernel, noise)
        return model.belief.step(belief, values, kernel), values.new_full(values.shape, -1)

    active = torch.arange(n, device=device)
    previous = torch.zeros(n, dtype=torch.long, device=device)
    belief, observation = observe(model.belief.prior.expand(n, 14, 6), value_indices,
                                  kernels[0].expand(n, -1, -1, -1))
    distance = model.boundary.expand(n, 8).clone()
    previous_scores = torch.zeros_like(distance)
    for step in range(max_fixations + 1):
        beliefs[active, step], observations[active, step] = belief, observation
        scores = model.drifts(belief)
        drift = model.drift_from_scores(scores, previous_scores)
        distance, stopped, winner, duration = diffusion_interval(model.race, distance, drift, generator)
        boundaries[active, step] = model.boundary
        evidence[active, step] = model.boundary - distance
        times[active, step] = step + duration
        lengths[active] = step
        choices[active[stopped]] = winner[stopped]
        if step == max_fixations:
            truncated[active[~stopped]] = True
            choices[active[~stopped]] = distance[~stopped].argmin(-1)
            break
        keep = ~stopped
        active = active[keep]
        if not len(active):
            break
        belief, distance, previous = belief[keep], distance[keep], previous[keep]
        previous_scores = scores[keep]
        logits = model.fixation_head(model.state_features(belief, previous))
        previous = torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten() + 1
        fixations[active, step] = previous
        belief, observation = observe(belief, value_indices[active], kernels[previous])
    return CandidateSimulation(*(x.cpu().numpy() for x in
        (fixations, lengths, choices, truncated, evidence, times, beliefs, boundaries, observations)))
