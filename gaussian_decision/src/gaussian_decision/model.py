"""Four independent Gaussian readout variants, sharing only this new package."""

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .belief import Belief, GaussianBelief
from .observation import positive_raw
from .paths import GaussianPaths
from .posterior import WinnerProbability
from .task import PRIOR_VARIANCE

VARIANTS = ('path_mean_sd', 'depth_weights', 'node_weights', 'posterior')


@dataclass
class Prediction:
    fixation_logits: torch.Tensor
    stop_logits: torch.Tensor
    choice_log_probs: torch.Tensor
    belief: Belief
    posterior_log_mass: torch.Tensor | None = None


class GaussianDecision(nn.Module):
    def __init__(self, variant, conditions, integration_points=256):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.belief = GaussianBelief(conditions)
        self.paths = GaussianPaths()
        self.fixation = nn.Linear(43, 14, dtype=torch.float64)
        self.stop_bias = nn.Parameter(torch.tensor(-1., dtype=torch.float64))
        self.raw_stop_weights = nn.Parameter(positive_raw([1., 1.]))
        if variant == 'posterior':
            self.winner = WinnerProbability(integration_points)
            self.raw_confidence_weight = nn.Parameter(positive_raw(.1))
        elif variant == 'path_mean_sd':
            self.raw_penalty = nn.Parameter(positive_raw(1.))
            self.raw_temperature = nn.Parameter(positive_raw(1.))
        else:
            count = 3 if variant == 'depth_weights' else 14
            self.raw_value_weights = nn.Parameter(positive_raw([1.]*count))
            self.raw_sd_weights = nn.Parameter(positive_raw([1.]*count))

    def features(self, state, previous):
        return torch.cat((state.mean, (state.variance/PRIOR_VARIANCE).sqrt(),
                          F.one_hot(previous, 15).to(state.mean.dtype)), -1)

    def decision(self, state, previous):
        fixation = self.fixation(self.features(state, previous))
        policy = fixation.softmax(-1)
        mean, variance = self.paths.moments(state)
        cn = (policy*PRIOR_VARIANCE/(PRIOR_VARIANCE+state.variance)).sum(-1)
        cp = ((PRIOR_VARIANCE/3.)/(PRIOR_VARIANCE/3.+variance)).amax(-1)
        stop = self.stop_bias+(torch.stack((cn-.5, cp-.5), -1)*F.softplus(self.raw_stop_weights)).sum(-1)
        log_mass = None
        if self.variant == 'posterior':
            choice, log_mass = self.winner(mean, self.paths.covariance(state.variance))
            log_max = choice.amax(-1).clamp(max=-1e-12)
            log_odds = log_max-torch.log(-torch.expm1(log_max))
            stop = stop+F.softplus(self.raw_confidence_weight)*log_odds
        elif self.variant == 'path_mean_sd':
            scores = (mean-F.softplus(self.raw_penalty)*(variance/(PRIOR_VARIANCE/3.)).sqrt())/F.softplus(self.raw_temperature)
            choice = scores.log_softmax(-1)
        else:
            m = state.mean[..., self.paths.nodes]
            u = (state.variance/PRIOR_VARIANCE).sqrt()[..., self.paths.nodes]
            alpha, penalty = F.softplus(self.raw_value_weights), F.softplus(self.raw_sd_weights)
            if self.variant == 'node_weights':
                alpha, penalty = alpha[self.paths.nodes], penalty[self.paths.nodes]
            choice = (alpha*m-penalty*u).sum(-1).log_softmax(-1)
        return fixation, torch.stack((torch.zeros_like(stop), stop), -1), choice, log_mass

    def forward(self, values, fixations, lengths, condition):
        belief = self.belief(values, fixations, lengths, condition)
        time = torch.arange(fixations.shape[1]+1, device=values.device)[None]
        active = time <= lengths[:, None]
        previous = torch.cat((torch.zeros_like(lengths[:, None]), fixations), 1).masked_fill(~active, 0)
        valid_state = Belief(belief.mean[active], belief.variance[active])
        f, s, c, mass = self.decision(valid_state, previous[active])
        all_f = values.new_zeros((*active.shape, 14))
        all_s = values.new_zeros((*active.shape, 2))
        all_c = values.new_zeros((*active.shape, 8))
        all_f[active], all_s[active], all_c[active] = f, s, c
        all_f = all_f[:, :-1].masked_fill(~(time[:, :-1] < lengths[:, None])[..., None], 0.)
        return Prediction(all_f, all_s, all_c[torch.arange(len(values), device=values.device), lengths], belief, mass)

    @torch.no_grad()
    def project(self):
        self.belief.project()

    @torch.no_grad()
    def parameter_summary(self):
        def val(x):
            return x.detach().cpu().tolist()
        result = dict(variant=self.variant, parameters=sum(p.numel() for p in self.parameters()),
            near_precision=val(self.belief.observation.precision),
            a_far=val(self.belief.observation.a_far), gamma=val(self.belief.observation.gamma),
            retention=val(self.belief.retention), stop_bias=val(self.stop_bias),
            stop_weights=val(F.softplus(self.raw_stop_weights)))
        for name in ('penalty', 'temperature', 'value_weights', 'sd_weights', 'confidence_weight'):
            if hasattr(self, 'raw_'+name):
                result[name] = val(F.softplus(getattr(self, 'raw_'+name)))
        return result
