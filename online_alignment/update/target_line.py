"""The target-line controller: steer the output onto a predicted soloist trajectory."""

# standard imports
from typing import NamedTuple

# library imports
import numpy as np

# custom imports
from .anchors import _checked


class Plan(NamedTuple):
    """One tick's plan: the rate requested, the anchor aimed at (-1: none) and the time until
    the soloist is predicted to reach it (NaN: none)."""

    alpha: float
    target: int
    time_to_go: float


class TargetLine:
    """Steer the output onto a line: the soloist's predicted trajectory.

    The line passes through (tau_ref, a_ref) with slope 1 / b_hat (b_hat: query seconds per
    reference second), predicting the soloist at reference position

        l(tau) = a_ref + (tau - tau_ref) / b_hat

    at query time tau, and at anchor a at query time arrival(a) = tau_ref + b_hat (a - a_ref).
    A model sets the line (`set`); `plan` then aims the output at the target, an anchor
    ahead of it, to reach it when the soloist is predicted to:

        alpha = (a_m - position) / (arrival(a_m) - now)

    The target is chosen as the first anchor above the output's position whose arrival is
    at least `h_min` away, and kept until the output reaches it, its arrival passes, or the
    line changes; then the next is chosen. With no anchor to choose (the end of the piece),
    alpha = 1 / b_hat. alpha is constant along the way unless the output is clipped, and
    1 / b_hat once the output is on the line; it is always finite and > 0. It is not
    clipped here.
    """

    def __init__(self, anchors, h_min: float = 0.1):
        if not h_min > 0:
            raise ValueError(f"h_min must be > 0, got {h_min}")
        self.anchors = _checked(anchors)
        self.h_min = float(h_min)
        self.tau_ref = self.a_ref = self.b_hat = None
        self._target = None  # index of the anchor aimed at; None: choose one

    def set(self, tau_ref: float, a_ref: float, b_hat: float) -> None:
        """Set the line. A new target is chosen unless the line is unchanged."""
        tau_ref, a_ref, b_hat = float(tau_ref), float(a_ref), float(b_hat)
        if not (np.isfinite(tau_ref) and np.isfinite(a_ref) and np.isfinite(b_hat)):
            raise ValueError(f"the line must be finite, got {tau_ref}, {a_ref}, {b_hat}")
        if not b_hat > 0:
            raise ValueError(f"b_hat must be > 0, got {b_hat}")
        if (tau_ref, a_ref, b_hat) != (self.tau_ref, self.a_ref, self.b_hat):
            self.tau_ref, self.a_ref, self.b_hat = tau_ref, a_ref, b_hat
            self._target = None

    def position_at(self, tau: float) -> float:
        """The soloist's predicted reference position at query time tau."""
        return self.a_ref + (tau - self.tau_ref) / self.b_hat

    def arrival(self, a: float) -> float:
        """The query time the soloist is predicted to reach reference position a."""
        return self.tau_ref + self.b_hat * (a - self.a_ref)

    def plan(self, now: float, position: float) -> Plan:
        """The rate that brings the output at `position` onto the line by its target."""
        if self.b_hat is None:
            raise RuntimeError("set the line before planning")
        m = self._target
        if m is None or position >= self.anchors[m] or self.arrival(self.anchors[m]) <= now:
            m = self._target = self._choose(now, position)
        if m is None:
            return Plan(1.0 / self.b_hat, -1, np.nan)
        time_to_go = self.arrival(self.anchors[m]) - now
        return Plan((self.anchors[m] - position) / time_to_go, m, time_to_go)

    def _choose(self, now: float, position: float):
        """The first anchor above `position` arriving at least h_min from now, or None."""
        # the line rises, so arriving h_min or more from now means lying at or above l(now + h_min)
        above = np.searchsorted(self.anchors, position, side="right")
        late_enough = np.searchsorted(self.anchors, self.position_at(now + self.h_min), side="left")
        m = int(max(above, late_enough))
        return m if m < len(self.anchors) else None
