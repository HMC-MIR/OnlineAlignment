"""Tests for MeetAligner."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.constants import TICK
from online_alignment.update import MeetAligner
from tests.core.update.simulator import line, simulate


@pytest.mark.parametrize("horizon", [TICK, 1.0])
def test_following_a_steady_soloist_ends_on_their_line(horizon):
    output = simulate(MeetAligner(horizon=horizon), line(1.2))
    late = output[1] > 10
    assert np.allclose(output[0, late], 1.2 * output[1, late], atol=1e-3)


def test_closes_a_gap_with_time_constant_horizon():
    obs = line(1.0)
    obs[0] += 0.5  # the soloist is 0.5 s ahead from the start
    output = simulate(MeetAligner(horizon=1.0), obs)
    gap = obs[0, : output.shape[1]] - output[0]
    # tempo is estimated as 1 from the start, so the gap decays as exp(-t / horizon)
    after = output[1] > 1.0
    assert np.allclose(gap[after], 0.5 * np.exp(-output[1][after]), atol=0.01)


def test_tempo_is_a_regression_not_an_endpoint_slope():
    obs = line(1.2)[:, : int(2.0 / TICK)]  # 2 s of a soloist at 1.2
    obs[0, -1] += 0.05  # the latest observation is 50 ms off
    # with a huge horizon alpha is the tempo estimate; the endpoint slope would be 1.25
    meet = MeetAligner(horizon=1e9)
    meet.reset((0.0, 0.0))
    alpha = meet.step(obs[1, -1], obs, 0.0)
    assert abs(alpha - 1.2) < 0.01


def test_clips_alpha():
    obs = line(1.0)
    obs[0] += 50.0  # far ahead: wants a huge alpha
    output = simulate(MeetAligner(alpha_range=(0.25, 2.0)), obs)
    assert np.allclose(np.diff(output[0]) / TICK, 2.0)


def test_a_one_tick_horizon_waits_when_the_aligner_is_behind():
    obs = line(1.0)
    obs[0] = np.where(obs[1] < 5, obs[0], obs[0] - 2.0)  # the aligner falls back 2 s at t = 5
    output = simulate(MeetAligner(horizon=TICK, alpha_range=(1e-3, np.inf)), obs)
    after = (output[1] > 5.1) & (output[1] < 6.9)
    assert np.all(np.diff(output[0, after]) / TICK < 0.01)  # all but stopped
    assert np.allclose(output[0, output[1] > 8], output[1, output[1] > 8] - 2.0, atol=1e-3)


def test_no_observations_plays_at_alpha_1():
    output = simulate(MeetAligner(), np.empty((2, 0)))
    assert np.allclose(np.diff(output[0]) / TICK, 1.0)


def test_reset_forgets_the_previous_performance():
    meet = MeetAligner()
    first = simulate(meet, line(1.5))
    simulate(meet, line(0.7))
    assert np.array_equal(simulate(meet, line(1.5)), first)


def test_keeps_only_the_last_window_of_observations():
    meet = MeetAligner(window=1.0)
    simulate(meet, line(1.0))
    assert meet._obs[1, -1] - meet._obs[1, 0] <= 1.0


@pytest.mark.parametrize("kwargs", [{"alpha_range": (0.0, 2.0)}, {"horizon": 0.0}, {"window": -1}])
def test_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        MeetAligner(**kwargs)
