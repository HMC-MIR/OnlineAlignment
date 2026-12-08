"""The ACCompanion's reactive tempo model, R, adapted to a time-stretched output."""

# standard imports
from typing import Optional

# library imports
import numpy as np

# custom imports
from ..anchors import CrossingTracker, merge_anchors
from ..base import UpdateStep
from ..target_line import TargetLine

TICK_FIELDS = (
    "t",
    "p_tilde",
    "p_hat",
    "alpha",
    "target",
    "time_to_go",
    "b_hat",
    "tau_ref",
    "a_ref",
)
CROSSING_FIELDS = ("n", "s_tilde", "b_obs", "b_hat", "skipped")


class AccompanionR(UpdateStep):
    """R from Cancino-Chacon et al., "The ACCompanion", IJCAI 2023 (appendix A.1).

    At each anchor n the soloist crosses (as the aligner sees them; `CrossingTracker`), at
    query time s_n, R takes the tempo of the last gap and nothing else:

        b_obs = (s_n - s_{n-1}) / (a_n - a_{n-1}),    b_hat = b_obs

    (b_hat: query seconds per reference second), and predicts the soloist from the anchor just
    crossed: the line through (s_n, a_n) with slope 1 / b_hat. The original reschedules MIDI
    there and then; a time-stretched output can't jump, so `TargetLine` steers it onto the line
    by an anchor ahead. The rate returned is not clipped: wrap the model in `Clipped`.

    Args:
        anchors: reference times (s) at which to observe the soloist, strictly increasing.
        b0: the beat period until R measures its first gap, the one ending at the second
            anchor at or after the soloist's first observed position (the second crossing
            when the performance starts before the first anchor); one anchor later with
            `paper_index_order` (1: the reference's own tempo).
        h_min: the least time (s) to leave to reach a new target anchor (`TargetLine`).
        g_min: None (the paper's R): no guard. Otherwise anchors closer than g_min (s) are
            merged (`merge_anchors`; 0 merges none) and b_obs is clipped to
            [1 / alpha_max, alpha_max].
        alpha_max: the guard's limit; use the output stage's.
        paper_index_order: False: the line through anchor n uses the b_obs measured there.
            True, as printed in the paper: it uses the previous b_hat, and b_obs takes effect
            at the next crossing.

    A b_obs that isn't > 0 (two anchors crossed at the same instant) is never used. Neither
    is a gap whose start the aligner never saw: when the first observation is already past
    anchor n - 1, its crossing time is that observation's, later than the soloist's, so the
    gap to anchor n would be measured short and b_obs too small; it is NaN. Before the
    first crossing alpha = 1 / b0. With no anchor crossed for a while (a held note) the
    line keeps advancing, and so does the output: R's characteristic failure.

    Logs (numpy arrays, cleared by `reset`): `tick_log`, one entry per tick: the time, the
    latest observation p_tilde, the output's position p_hat, the alpha requested, the target
    anchor and the time to reach it, and the line's slope b_hat and reference point (tau_ref,
    a_ref); `crossing_log`, one entry per crossing: n, the crossing time s_tilde, b_obs (NaN
    where the gap's start wasn't seen), b_hat after it, whether the tempo was left unchanged,
    the time the output crossed the same anchor ("realized", NaN until it has) and
    A = realized - s_tilde (+: the output late).
    """

    _crossing_fields = CROSSING_FIELDS

    def __init__(
        self,
        anchors,
        b0: float = 1.0,
        h_min: float = 0.1,
        g_min: Optional[float] = None,
        alpha_max: float = 2.0,
        paper_index_order: bool = False,
    ):
        if not (np.isfinite(b0) and b0 > 0):
            raise ValueError(f"b0 must be finite and > 0, got {b0}")
        if not (np.isfinite(alpha_max) and alpha_max >= 1):
            raise ValueError(f"alpha_max must be finite and >= 1, got {alpha_max}")
        self.guarded = g_min is not None
        self.anchors = merge_anchors(anchors, g_min if self.guarded else 0.0)
        self.b0, self.h_min, self.alpha_max = float(b0), float(h_min), float(alpha_max)
        self.paper_index_order = bool(paper_index_order)
        TargetLine(self.anchors, self.h_min)  # check h_min now
        self.reset(None)

    def reset(self, start) -> None:
        self._soloist = CrossingTracker(self.anchors)
        self._output = CrossingTracker(self.anchors)  # when the output crosses each anchor
        self.line = TargetLine(self.anchors, self.h_min)
        self.b_hat = self.b0
        self._p_tilde = np.nan
        self._ticks, self._crossings = [], []

    def step(self, t: float, new_observations: np.ndarray, position: float) -> float:
        if new_observations.shape[1] > 0:
            self._p_tilde = float(new_observations[0, -1])
        for n, s in self._soloist.feed_many(new_observations):
            self._cross(n, s)
        self._output.feed(position, t)
        if self.line.b_hat is None:  # no crossing yet
            plan, line = (1.0 / self.b0, -1, np.nan), (self.b0, np.nan, np.nan)
        else:
            plan = self.line.plan(t, position)
            line = (self.line.b_hat, self.line.tau_ref, self.line.a_ref)
        self._ticks.append((t, self._p_tilde, position, *plan, *line))
        return float(plan[0])

    def _cross(self, n: int, s: float) -> None:
        """R's update at the soloist's crossing of anchor n at query time s."""
        b_obs = self._b_obs(n, s)
        skipped = not b_obs > 0
        if not skipped:
            used = b_obs
            if self.guarded:
                used = min(max(b_obs, 1.0 / self.alpha_max), self.alpha_max)
            new_b_hat = self._tempo(used)
        if self.paper_index_order:
            self.line.set(s, self.anchors[n], self.b_hat)
        if not skipped:
            self.b_hat = new_b_hat
        if not self.paper_index_order:
            self.line.set(s, self.anchors[n], self.b_hat)
        self._crossings.append((n, s, b_obs, self.b_hat, skipped))

    def _tempo(self, b_obs: float) -> float:
        """The new b_hat from a usable b_obs (> 0, clipped if guarded), with `self.b_hat`
        still the previous estimate. R: the last gap's alone. Subclasses smooth it."""
        return b_obs

    def _b_obs(self, n: int, s: float) -> float:
        """The tempo of the gap ending at anchor n, crossed at s: NaN at n = 0, and when
        anchor n - 1 was already behind the first observation (its time isn't the soloist's)."""
        if n == 0 or self.anchors[n - 1] < self._soloist.first_position:
            return np.nan
        return (s - self._soloist.times[n - 1]) / (self.anchors[n] - self.anchors[n - 1])

    @property
    def tick_log(self) -> dict:
        rows = np.array(self._ticks, dtype=float).reshape(-1, len(TICK_FIELDS))
        log = {name: rows[:, k] for k, name in enumerate(TICK_FIELDS)}
        log["target"] = log["target"].astype(int)
        return log

    @property
    def crossing_log(self) -> dict:
        fields = self._crossing_fields
        rows = np.array(self._crossings, dtype=float).reshape(-1, len(fields))
        log = {name: rows[:, k] for k, name in enumerate(fields)}
        log["n"] = log["n"].astype(int)
        log["skipped"] = log["skipped"].astype(bool)
        log["realized"] = self._output.times[log["n"]]
        log["A"] = log["realized"] - log["s_tilde"]
        return log
