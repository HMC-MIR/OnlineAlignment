"""The ACCompanion's linear synchronization model, L, adapted to a time-stretched output."""

# library imports
import numpy as np

# custom imports
from .reactive import CROSSING_FIELDS, AccompanionR


class AccompanionL(AccompanionR):
    """L from Cancino-Chacon et al., "The ACCompanion", IJCAI 2023 (appendix A.3), at anchors.

    Unlike R and MA, L predicts each anchor crossing from its own last prediction rather than
    from the soloist's last crossing, and corrects both the prediction and the tempo by its
    error. At the soloist's crossing of anchor n at query time s_n:

        A_n         = o_hat_n - s_n
        o_hat_{n+1} = o_hat_n + b_hat_n (a_{n+1} - a_n) - eta_o A_n
        b_hat_{n+1} = b_hat_n - eta_b A_n      if A_n < 0  (the soloist is late)
                      b_hat_n - 2 eta_b A_n    otherwise   (the soloist is early, or on time)

    o_hat_n is when the current line predicted the crossing (s_n itself at the first
    crossing, so A_0 = 0), and the new line passes through (o_hat_n - eta_o A_n, a_n) with
    slope 1 / b_hat. With `paper_index_order=True` the slope is the previous b_hat, so the
    line reaches a_{n+1} at exactly o_hat_{n+1} above; by default it is the updated one, as
    in R.

    The arguments, logs and startup are R's, except the guard: with g_min set, b_hat (not
    b_obs, which L does not use) is clipped to [1 / alpha_max, alpha_max]. An update that
    would leave b_hat <= 0 is skipped (b_hat kept), so that the line stays defined.
    `crossing_log` adds o_hat (the predicted crossing time) and A_pred (o_hat - s_tilde);
    its b_obs is logged for reference only.

    Args:
        anchors: reference times (s) at which to observe the soloist, strictly increasing.
        eta_o: the crossing-time correction rate, in [0, 1]: the fraction of the prediction
            error corrected at once. 1 redraws the line through the soloist, as R does.
        eta_b: the tempo learning rate (1/s), >= 0, applied once per crossing. 0 keeps b0.
        **kwargs: `AccompanionR`'s (b0, h_min, g_min, alpha_max, paper_index_order).

    The paper gives no values for eta_o and eta_b; the defaults are a starting point.
    """

    _crossing_fields = CROSSING_FIELDS + ("o_hat", "A_pred")

    def __init__(self, anchors, eta_o: float = 0.5, eta_b: float = 0.1, **kwargs):
        if not (np.isfinite(eta_o) and 0 <= eta_o <= 1):
            raise ValueError(f"eta_o must be in [0, 1], got {eta_o}")
        if not (np.isfinite(eta_b) and eta_b >= 0):
            raise ValueError(f"eta_b must be finite and >= 0, got {eta_b}")
        self.eta_o, self.eta_b = float(eta_o), float(eta_b)
        super().__init__(anchors, **kwargs)

    def _cross(self, n: int, s: float) -> None:
        """L's update at the soloist's crossing of anchor n at query time s."""
        a_n = self.anchors[n]
        b_obs = np.nan
        if n > 0:
            b_obs = (s - self._soloist.times[n - 1]) / (a_n - self.anchors[n - 1])
        o_hat = s if self.line.b_hat is None else self.line.arrival(a_n)
        A = o_hat - s
        new_b_hat = self.b_hat - (self.eta_b if A < 0 else 2.0 * self.eta_b) * A
        if self.guarded:
            new_b_hat = min(max(new_b_hat, 1.0 / self.alpha_max), self.alpha_max)
        skipped = not (np.isfinite(new_b_hat) and new_b_hat > 0)
        slope = self.b_hat
        if not skipped:
            self.b_hat = new_b_hat
        if not self.paper_index_order:
            slope = self.b_hat
        self.line.set(o_hat - self.eta_o * A, a_n, slope)
        self._crossings.append((n, s, b_obs, self.b_hat, skipped, o_hat, A))
