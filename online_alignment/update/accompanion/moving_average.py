"""The ACCompanion's moving average tempo model, MA, adapted to a time-stretched output."""

# library imports
import numpy as np

# custom imports
from .reactive import AccompanionR


class AccompanionMA(AccompanionR):
    """MA from Cancino-Chacon et al., "The ACCompanion", IJCAI 2023 (appendix A.2).

    R with a smoothed tempo: at each anchor the soloist crosses, the new tempo is a weighted
    average of the last estimate and the last gap's,

        b_hat <- eta b_hat + (1 - eta) b_obs,

    an exponential moving average of the observed beat periods starting from b0. The
    arguments, guard, logs and startup are the same. eta = 0 is R; eta = 1 never leaves
    b0. With the guard on, b_obs is clipped before it is averaged.

    Args:
        anchors: reference times (s) at which to observe the soloist, strictly increasing.
        eta: the weight of the last estimate, in [0, 1]. The paper gives no value.
        **kwargs: `AccompanionR`'s (b0, h_min, g_min, alpha_max, paper_index_order).
    """

    def __init__(self, anchors, eta: float = 0.5, **kwargs):
        if not (np.isfinite(eta) and 0 <= eta <= 1):
            raise ValueError(f"eta must be in [0, 1], got {eta}")
        self.eta = float(eta)
        super().__init__(anchors, **kwargs)

    def _tempo(self, b_obs: float) -> float:
        return self.eta * self.b_hat + (1.0 - self.eta) * b_obs
