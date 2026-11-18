"""Base class for update steps."""

# standard imports
from abc import ABC, abstractmethod
from typing import Tuple

# library imports
import numpy as np


class UpdateStep(ABC):
    """Base class for update steps: turn an aligner's observations into a playback rate.

    An accompaniment plays the reference at a rate alpha = d(reference)/d(wall clock) that is
    recomputed once per tick (``online_alignment.constants.TICK`` seconds). Call ``reset()``
    at the start of each performance, then ``step()`` once per tick with the observations
    that arrived since the previous tick.

    Times are in seconds. An observation (r, t) means "at query time t the aligner places
    the soloist at reference time r"; ``observations`` arrays are 2xK, rows
    [reference; query], with query times non-decreasing across calls.
    """

    @abstractmethod
    def reset(self, start: Tuple[float, float]) -> None:
        """Clear all state for a new performance.

        Args:
            start: the start point (query time, reference time): where the output starts.
        """

    @abstractmethod
    def step(self, t: float, new_observations: np.ndarray, position: float) -> float:
        """Advance one tick.

        Args:
            t: the tick's query time.
            new_observations: 2xk [reference; query], the observations stamped after the
                previous tick and at or before t (k may be 0).
            position: the output's current reference position.

        Returns:
            alpha: the playback rate until the next tick, a float > 0.
        """
