"""The ACCompanion's linear synchronization model, L, adapted to a time-stretched output."""

# standard imports
from typing import Optional, Tuple

# library imports
import numpy as np

# custom imports
from .reactive import CROSSING_FIELDS, AccompanionR

SCHEDULES = ("corrected", "accompanion")


class AccompanionL(AccompanionR):
    """L from Cancino-Chacon et al., "The ACCompanion", IJCAI 2023 (appendix A.3), at anchors.

    Unlike R and MA, L predicts each anchor crossing from its own last prediction rather than
    from the soloist's last crossing, and corrects both the prediction and the tempo by its
    error. At the soloist's crossing of anchor n at query time s_n:

        A_n         = o_hat_n - s_n
        o_hat_{n+1} = o_hat_n + b_hat_n (a_{n+1} - a_n) - eta_o A_n
        b_hat_{n+1} = b_hat_n - eta_b A_n      if A_n < 0  (the soloist is late)
                      b_hat_n - 2 eta_b A_n    otherwise   (the soloist is early, or on time)

    With `paper_index_order=True` the prediction steps by the previous b_hat, as printed;
    by default by the updated one, as in R and the original code. The output follows a line
    of the same slope: with `schedule="corrected"` (default, the paper's eq. 7) the line of
    the predictions, through (o_hat_n - eta_o A_n, a_n); with `schedule="accompanion"` the
    one the original app schedules from, through (o_hat_n, a_n), so each correction reaches
    the output a crossing later.

    Where R learns nothing (b_obs not > 0: the first crossing, anchors the first observation
    is already past, the first anchor after a mid-gap start, two anchors crossed at the same
    instant), L resyncs instead, like the original's `resync` after a fermata: o_hat_n = s_n,
    so A_n = 0, b_hat is kept, and the line passes through (s_n, a_n). Otherwise those
    crossings, timed by when the aligner first saw the soloist, would read as the soloist
    early, and each would cut b_hat.

    A tempo update is skipped (b_hat kept) unless it leaves the beat period b_hat P within
    `tempo_window`, as in the original, and b_hat > 0, so that the line stays defined. The
    guard (g_min set) clips b_hat, not b_obs, to [1 / alpha_max, alpha_max] before that
    check; L uses b_obs only to decide when to resync. `skipped` in `crossing_log` marks the
    crossings where b_hat wasn't updated, as in R; the log adds o_hat (the predicted
    crossing time) and A_pred (o_hat - s_tilde).

    The defaults are the original code's (CPJKU/accompanion 0b6141c, `LinearSyncModel`):
    eta_p = 0.7 and eta_t = 0.3 per beat, and a beat period window of (0.25, 3] s. The
    paper gives no values.

    Args:
        anchors: reference times (s) at which to observe the soloist, strictly increasing.
        eta_o: the crossing-time correction rate, in [0, 1]: the fraction of the prediction
            error corrected at once (the original's eta_p). 1 redraws the line through the
            soloist, as R does. 0 leaves only the tempo to correct the error, and L never
            converges: on a steady soloist the error swings forever (and grows with
            `paper_index_order`), and with eta_b = 0 as well it grows without bound. It is
            accepted for parameter sweeps.
        eta_b: the tempo learning rate (1/s), >= 0, applied once per crossing. 0 keeps b0.
            None: the original's eta_t = 0.3 per beat, 0.3 / beat_period.
        beat_period: P, the reference's beat period (reference seconds per beat), to convert
            the original's per-beat settings. None: the median gap of `anchors`, right when
            they are the beats; pass it when they aren't (a grid, say).
        tempo_window: (lo, hi), the beat periods b_hat P (s per beat) a tempo update must
            leave L within, lo < b_hat P <= hi; None for no window.
        schedule: "corrected" or "accompanion", the line the output follows (above).
        **kwargs: `AccompanionR`'s (b0, h_min, g_min, alpha_max, paper_index_order).
    """

    _crossing_fields = CROSSING_FIELDS + ("o_hat", "A_pred")

    def __init__(
        self,
        anchors,
        eta_o: float = 0.7,
        eta_b: Optional[float] = None,
        beat_period: Optional[float] = None,
        tempo_window: Optional[Tuple[float, float]] = (0.25, 3.0),
        schedule: str = "corrected",
        **kwargs,
    ):
        if not (np.isfinite(eta_o) and 0 <= eta_o <= 1):
            raise ValueError(f"eta_o must be in [0, 1], got {eta_o}")
        if schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {schedule!r}")
        if tempo_window is not None:
            lo, hi = (float(x) for x in tempo_window)
            if not (lo >= 0 and hi > lo):
                raise ValueError(
                    f"tempo_window must be (lo, hi) with 0 <= lo < hi, got {tempo_window}"
                )
            tempo_window = (lo, hi)
        self.eta_o, self.schedule, self.tempo_window = float(eta_o), schedule, tempo_window
        super().__init__(anchors, **kwargs)  # checks the anchors
        if beat_period is None:
            gaps = np.diff(np.asarray(anchors, dtype=float))
            if len(gaps) == 0:
                raise ValueError("beat_period: pass it, with fewer than two anchors")
            beat_period = float(np.median(gaps))
        if not (np.isfinite(beat_period) and beat_period > 0):
            raise ValueError(f"beat_period must be finite and > 0, got {beat_period}")
        self.beat_period = float(beat_period)
        if eta_b is None:
            eta_b = 0.3 / self.beat_period
        if not (np.isfinite(eta_b) and eta_b >= 0):
            raise ValueError(f"eta_b must be finite and >= 0, got {eta_b}")
        self.eta_b = float(eta_b)

    def reset(self, start) -> None:
        super().reset(start)
        self._pred = None  # the line of the predictions: (tau_ref, a_ref, b_hat)

    def _cross(self, n: int, s: float) -> None:
        """L's update at the soloist's crossing of anchor n at query time s."""
        a_n = self.anchors[n]
        b_obs = self._b_obs(n, s)
        if not b_obs > 0:  # where R learns nothing, resync: as at the first crossing
            self._pred = (s, a_n, self.b_hat)
            self.line.set(s, a_n, self.b_hat)
            self._crossings.append((n, s, b_obs, self.b_hat, True, s, 0.0))
            return
        tau_ref, a_ref, b_pred = self._pred
        o_hat = tau_ref + b_pred * (a_n - a_ref)
        A = o_hat - s
        new_b_hat = self.b_hat - (self.eta_b if A < 0 else 2.0 * self.eta_b) * A
        if self.guarded:
            new_b_hat = min(max(new_b_hat, 1.0 / self.alpha_max), self.alpha_max)
        skipped = not (np.isfinite(new_b_hat) and new_b_hat > 0)
        if not skipped and self.tempo_window is not None:
            lo, hi = self.tempo_window
            skipped = not lo < new_b_hat * self.beat_period <= hi
        slope = self.b_hat
        if not skipped:
            self.b_hat = new_b_hat
        if not self.paper_index_order:
            slope = self.b_hat
        self._pred = (o_hat - self.eta_o * A, a_n, slope)
        self.line.set(o_hat if self.schedule == "accompanion" else self._pred[0], a_n, slope)
        self._crossings.append((n, s, b_obs, self.b_hat, skipped, o_hat, A))
