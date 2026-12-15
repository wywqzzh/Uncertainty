"""Records returned by single-trial and batch simulation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationResult:
    fixations: np.ndarray
    stopped: bool
    stop_reason: str
    choice_index: int
    chosen_path: np.ndarray
    beliefs: np.ndarray
    fixation_probabilities: np.ndarray
    stop_probabilities: np.ndarray
    choice_probabilities: np.ndarray


@dataclass(frozen=True)
class BatchSimulation:
    fixations: np.ndarray
    lengths: np.ndarray
    choices: np.ndarray
    truncated: np.ndarray
