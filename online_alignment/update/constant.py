"""Constant-tempo update step."""

# library imports
import numpy as np

# custom imports
from .base import UpdateStep


class ConstantTempo(UpdateStep):
    """Play the reference at a fixed rate, alpha = 1 by default. Ignores the aligner."""

    def __init__(self, alpha: float = 1.0):
        if not alpha > 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)

    def reset(self, start) -> None:
        pass

    def step(self, t: float, new_observations: np.ndarray, position: float) -> float:
        return self.alpha
