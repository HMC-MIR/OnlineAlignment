"""Anchors: the reference positions at which anchor-based tempo models observe the soloist.

An anchor is a reference time (s): a beat, an onset, a point on a grid. `CrossingTracker`
finds when the soloist, as the aligner sees them, first reaches each anchor;
`merge_anchors` thins out anchors too close together to time reliably.
"""

# standard imports
from typing import List, NamedTuple

# library imports
import numpy as np


def _checked(anchors) -> np.ndarray:
    """A float copy of `anchors`, which must be 1-D, finite and strictly increasing."""
    anchors = np.array(anchors, dtype=float)
    if anchors.ndim != 1:
        raise ValueError(f"anchors must be 1-D, got shape {anchors.shape}")
    if not np.all(np.isfinite(anchors)):
        raise ValueError("anchors must be finite")
    if np.any(np.diff(anchors) <= 0):
        raise ValueError("anchors must be strictly increasing")
    return anchors


def merge_anchors(anchors, g_min: float = 0.0) -> np.ndarray:
    """Drop anchors closer than `g_min` reference seconds to the previous anchor kept.

    Greedy from the start: the first anchor is kept, then each anchor at least `g_min` after
    the last one kept, so of anchors closer together than `g_min` the earliest survives.
    g_min = 0 keeps every anchor.

    Args:
        anchors: reference times (s), strictly increasing.
        g_min: the shortest gap to keep (s), >= 0.

    Returns:
        the anchors kept, a new array.
    """
    anchors = _checked(anchors)
    if not g_min >= 0:
        raise ValueError(f"g_min must be >= 0, got {g_min}")
    if g_min == 0 or len(anchors) == 0:
        return anchors
    kept = [anchors[0]]
    for a in anchors[1:]:
        if a - kept[-1] >= g_min:
            kept.append(a)
    return np.array(kept)


def g_min_from_jitter(sigma: float, max_error: float = 0.1) -> float:
    """The shortest anchor gap whose tempo estimate is within `max_error` despite jitter.

    For choosing `AccompanionR`'s `g_min` (anchors closer than it are merged) once the
    aligner's timing jitter has been measured; the models don't call it themselves. The rule
    is this package's R spec (its guarded default was g_min = sqrt(2) sigma / 0.1), not the
    ACCompanion paper's or code's.

    A tempo measured over one gap is the time between its two crossings over the gap's
    length. If each crossing time is off by independent jitter of standard deviation
    `sigma` (s), their difference is off by sqrt(2) sigma, and the tempo by sqrt(2) sigma /
    gap, relatively. This returns the gap at which that is `max_error`. (`sigma` is in
    query seconds and gaps in reference seconds; they agree at tempo 1.)
    """
    if not sigma >= 0 or not max_error > 0:
        raise ValueError(f"need sigma >= 0 and max_error > 0, got {sigma}, {max_error}")
    return float(np.sqrt(2) * sigma / max_error)


class Crossing(NamedTuple):
    """The soloist, as the aligner sees them, first reaching anchor `n` at query time `time`."""

    n: int
    time: float


class CrossingTracker:
    """When the soloist, as the aligner sees them, first reaches each anchor.

    Feed observations (r, q) in query-time order: at query time q the aligner places the
    soloist at reference time r. The tracker follows the running maximum M of r, so the
    aligner moving back never undoes a crossing, and each anchor is crossed once: anchor n
    is crossed by the first observation that brings M to a_n or beyond. Its time is
    interpolated between that observation and the previous one, as if M rose linearly in
    query time between them:

        time = q_prev + (q - q_prev) (a_n - M_prev) / (M - M_prev)

    One observation may cross several anchors, each at its own time. Anchors the first
    observation is already at or past are crossed at its time. Observations whose r is not
    finite are skipped.

    State: `times` (each anchor's crossing time, NaN until crossed), `fired` (anchors
    0 .. fired - 1 have been crossed) and `running_max` (M, -inf before any observation).
    """

    def __init__(self, anchors):
        self.anchors = _checked(anchors)
        self.reset()

    def reset(self) -> None:
        """Forget every observation and crossing, for a new performance."""
        self.times = np.full(len(self.anchors), np.nan)
        self.fired = 0
        self.running_max = -np.inf
        self._q_prev = None  # query time of the last observation with a finite r

    def feed(self, r: float, q: float) -> List[Crossing]:
        """Take one observation; return the crossings it makes, in anchor order."""
        r, q = float(r), float(q)
        if not np.isfinite(r):
            return []
        if self._q_prev is not None and q < self._q_prev:
            raise ValueError(f"query times must not decrease: {q} after {self._q_prev}")
        m_prev, q_prev = self.running_max, self._q_prev
        self.running_max = m = max(m_prev, r)
        self._q_prev = q
        crossings = []
        # every anchor not yet crossed lies above m_prev, so m > m_prev whenever one is crossed
        while self.fired < len(self.anchors) and self.anchors[self.fired] <= m:
            a = self.anchors[self.fired]
            time = q if q_prev is None else q_prev + (q - q_prev) * (a - m_prev) / (m - m_prev)
            self.times[self.fired] = time
            crossings.append(Crossing(self.fired, time))
            self.fired += 1
        return crossings

    def feed_many(self, observations: np.ndarray) -> List[Crossing]:
        """Take a 2xk array of observations [reference; query] (as `UpdateStep.step` gets
        them), in order; return their crossings."""
        observations = np.asarray(observations, dtype=float)
        if observations.ndim != 2 or observations.shape[0] != 2:
            raise ValueError(f"observations must be 2xk, got shape {observations.shape}")
        crossings = []
        for r, q in observations.T:
            crossings.extend(self.feed(r, q))
        return crossings
