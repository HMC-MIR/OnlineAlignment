"""Tests for Clipped, the shared output stage."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.update import AccompanionR, Clipped, ConstantTempo, UpdateStep
from tests.core.update.simulator import line, simulate

ANCHORS = np.arange(0.0, 30.0, 0.5)


@pytest.mark.parametrize("alpha, clipped", [(5.0, 2.0), (0.1, 0.5), (1.3, 1.3)])
def test_clipped_keeps_the_rate_within_a_factor_of_alpha_max(alpha, clipped):
    assert Clipped(ConstantTempo(alpha), alpha_max=2.0).step(0.0, np.empty((2, 0)), 0.0) == clipped


def test_clipped_passes_reset_through():
    r = AccompanionR(ANCHORS)
    simulate(Clipped(r), line(1.0), duration=2.0)
    Clipped(r).reset((0.0, 0.0))
    assert len(r.tick_log["t"]) == 0


class Requests(UpdateStep):
    """An update step that requests a given rate, even an invalid one."""

    def __init__(self, alpha):
        self.alpha = alpha

    def reset(self, start):
        pass

    def step(self, t, new_observations, position):
        return self.alpha


@pytest.mark.parametrize("alpha", [np.nan, np.inf, -np.inf])
def test_clipped_raises_on_a_rate_that_is_not_finite(alpha):
    with pytest.raises(ValueError, match="Requests requested a rate of"):
        Clipped(Requests(alpha)).step(0.5, np.empty((2, 0)), 0.0)


@pytest.mark.parametrize("alpha_max", [0.5, np.nan, np.inf])
def test_clipped_rejects_a_bad_alpha_max(alpha_max):
    with pytest.raises(ValueError):
        Clipped(ConstantTempo(), alpha_max=alpha_max)
