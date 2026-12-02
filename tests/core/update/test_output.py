"""Tests for Clipped, the shared output stage."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.update import AccompanionR, Clipped, ConstantTempo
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


@pytest.mark.parametrize("alpha_max", [0.5, np.nan, np.inf])
def test_clipped_rejects_a_bad_alpha_max(alpha_max):
    with pytest.raises(ValueError):
        Clipped(ConstantTempo(), alpha_max=alpha_max)
