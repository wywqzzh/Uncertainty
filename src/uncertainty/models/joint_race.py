"""Cross-contrast F8-8: shared subject parameters, condition-specific gamma."""

import torch

from uncertainty.models.diffusion import AdaptiveBoundaryRace


class JointContrastRace(AdaptiveBoundaryRace):
    """A single decision mechanism fitted jointly to all contrast conditions."""

    def forward(self, value_indices, fixations, lengths, condition):
        beliefs = self.belief(value_indices, fixations, lengths, condition)
        return self.forward_beliefs(beliefs, fixations, lengths)

    def observation_penalty(self):
        # Averaging condition losses must apply the mean gamma penalty once.
        return self.gamma_lambda * self.belief.gamma.mean()

    @torch.no_grad()
    def parameters_summary(self):
        summary = dict(
            boundary=float(self.boundary),
            q_near=float(self.belief.q_near),
            a_far=float(self.belief.a_far),
            history_weight=float(self.history_weight),
            gamma=self.belief.gamma.cpu().tolist(),
        )
        summary['memory_retention'] = float(self.belief.memory_retention)
        return summary
