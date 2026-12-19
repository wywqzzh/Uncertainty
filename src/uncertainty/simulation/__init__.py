"""Closed-loop simulations share one set of behavioral arrays."""


def behavior(fixations, lengths, choice, truncated):
    """Keep each model's cap rule. A truncated trial may have a forced choice."""
    return {
        "fixations": fixations.cpu().numpy(),
        "lengths": lengths.cpu().numpy(),
        "choice": choice.cpu().numpy(),
        "truncated": truncated.cpu().numpy(),
    }
