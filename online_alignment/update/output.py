"""The shared output stage: what every update step's requested rate goes through."""

# library imports
import numpy as np

# custom imports
from .base import UpdateStep


class Clipped(UpdateStep):
    """Clip another update step's rate to [1 / alpha_max, alpha_max].

    The range is symmetric in ratio: the output is never stretched or compressed by more than
    a factor of alpha_max. The wrapped update step's own state (and logs) are untouched.
    A rate that isn't finite raises, naming the update step: clipping would pass NaN through.
    """

    def __init__(self, update_step: UpdateStep, alpha_max: float = 2.0):
        if not (np.isfinite(alpha_max) and alpha_max >= 1):
            raise ValueError(f"alpha_max must be finite and >= 1, got {alpha_max}")
        self.update_step = update_step
        self.alpha_max = float(alpha_max)

    def reset(self, start) -> None:
        self.update_step.reset(start)

    def step(self, t: float, new_observations: np.ndarray, position: float) -> float:
        alpha = self.update_step.step(t, new_observations, position)
        if not np.isfinite(alpha):
            name = type(self.update_step).__name__
            raise ValueError(f"{name} requested a rate of {alpha} at t = {t}")
        return float(min(max(alpha, 1.0 / self.alpha_max), self.alpha_max))
