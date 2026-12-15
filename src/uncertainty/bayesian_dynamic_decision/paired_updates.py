"""Stable import path for previously saved models."""

from uncertainty.models.bayesian import PairedUpdateModel
from uncertainty.simulation.paired import simulate

__all__ = ['PairedUpdateModel', 'simulate']
