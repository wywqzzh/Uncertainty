"""Scope deterministic PyTorch settings to the fit that needs them."""

from functools import wraps

import torch


def deterministic_fit(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        enabled = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            return fn(*args, **kwargs)
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn)

    return run
