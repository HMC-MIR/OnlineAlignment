"""Tests for ConstantTempo."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.constants import TICK
from online_alignment.update import ConstantTempo
from tests.core.update.simulator import line, simulate


@pytest.mark.parametrize("alpha", [1.0, 0.8])
def test_plays_at_a_fixed_rate_whatever_the_soloist_does(alpha):
    output = simulate(ConstantTempo(alpha), line(1.5))
    assert np.allclose(np.diff(output[0]) / TICK, alpha)


def test_rejects_a_rate_that_does_not_advance():
    with pytest.raises(ValueError):
        ConstantTempo(0.0)
