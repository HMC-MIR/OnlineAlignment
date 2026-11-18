"""Update step that aims to meet the soloist a fixed time ahead."""

# standard imports
from typing import Tuple

# library imports
import numpy as np

# custom imports
from ..constants import TICK
from .base import UpdateStep


class MeetAligner(UpdateStep):
    """Aim to meet the soloist, as the aligner sees them, `horizon` seconds from now.

    The soloist's tempo v is the least-squares slope of reference against query time over
    the observations in the last `window` seconds (1 until the observations span a full
    window), so one noisy observation moves it little. The latest observation (r, t_r) is
    carried forward at that tempo to the soloist's estimated position now,
    s = r + v (t - t_r). If the soloist keeps tempo v, the output at position p meets them at
    t + horizon with

        alpha = v + (s - p) / horizon

    Re-planned every tick, this matches the soloist's tempo and closes the position gap with
    time constant `horizon`. horizon = TICK (one tick) means: be where the aligner says by
    the next tick; `ConstantTempo` is the other extreme.

    v and alpha are clipped to alpha_range, whose lower limit must be > 0 so the output keeps
    moving. Before the first observation alpha = 1.

    State: the observations of the last `window` seconds, and v, which is refit only when
    new observations arrive.
    """

    def __init__(
        self,
        horizon: float = 1.0,
        window: float = 1.0,
        alpha_range: Tuple[float, float] = (0.5, 2.0),
    ):
        lo, hi = alpha_range
        if not 0 < lo <= hi:
            raise ValueError(f"alpha_range must satisfy 0 < low <= high, got {alpha_range}")
        if not horizon > 0 or not window > 0:
            raise ValueError(f"horizon and window must be > 0, got {horizon}, {window}")
        self.horizon = horizon
        self.window = window
        self.alpha_range = (lo, hi)
        self.reset(None)

    def reset(self, start) -> None:
        self._obs = np.empty((2, 0))  # observations of the last `window` seconds
        self._v = min(max(1.0, self.alpha_range[0]), self.alpha_range[1])  # tempo estimate

    def step(self, t: float, new_observations: np.ndarray, position: float) -> float:
        lo, hi = self.alpha_range
        if new_observations.shape[1] > 0:
            obs = np.concatenate([self._obs, new_observations], axis=1)
            t_r = obs[1, -1]
            self._obs = obs = obs[:, np.searchsorted(obs[1], t_r - self.window) :]
            v = 1.0
            if t_r - obs[1, 0] >= max(self.window - TICK, 1e-9):
                tw = obs[1] - obs[1].mean()
                rw = obs[0] - obs[0].mean()
                v = float(tw @ rw / (tw @ tw))
            self._v = min(max(v, lo), hi)
        if self._obs.shape[1] == 0:
            return 1.0
        r, t_r = self._obs[:, -1]
        alpha = self._v + (r + self._v * (t - t_r) - position) / self.horizon
        return float(min(max(alpha, lo), hi))
