"""Tests for TargetLine, the target-line controller."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.constants import TICK
from online_alignment.update import TargetLine

ANCHORS = np.arange(0.0, 30.0, 0.5)  # every 0.5 s of reference


def unit_line(b_hat=1.0):
    """A controller whose line passes through (0, 0): l(tau) = tau / b_hat."""
    line = TargetLine(ANCHORS)
    line.set(0.0, 0.0, b_hat)
    return line


def follow(line, now, position, duration, clip=None):
    """Play the plan tick by tick: position += alpha TICK, alpha clipped to `clip` if given.

    Returns:
        the ticks' times, the output's positions and the plans.
    """
    times = now + TICK * np.arange(int(round(duration / TICK)))
    positions, plans = np.empty(len(times)), []
    for k, t in enumerate(times):
        positions[k] = position
        plan = line.plan(t, position)
        plans.append(plan)
        alpha = plan.alpha if clip is None else min(max(plan.alpha, clip[0]), clip[1])
        position += alpha * TICK
    return times, positions, plans


def test_on_the_line_alpha_is_the_lines_rate():
    line = unit_line(1 / 1.2)
    plan = line.plan(1.0, 1.2)
    # the first anchor above 1.2 arriving 0.1 s or more from now: 1.5, at 1.5 / 1.2 = 1.25
    assert plan.target == 3
    assert plan.time_to_go == pytest.approx(0.25)
    assert plan.alpha == pytest.approx(1.2, abs=1e-12)


def test_the_target_is_the_first_anchor_ahead_arriving_h_min_or_more_from_now():
    # on the line, 0.05 s before anchor 1.5: too close, so 2.0
    assert unit_line().plan(1.45, 1.45).target == 4
    # on an anchor: the next one
    assert unit_line().plan(1.0, 1.0).target == 3
    # 0.8 s behind: 0.5 and 1.0 are behind the line, so 1.5
    plan = unit_line().plan(1.0, 0.2)
    assert plan.target == 3 and plan.alpha == pytest.approx(1.3 / 0.5)
    # 1.2 s ahead: the first anchor above the output, 2.5, arriving 1.5 s from now
    plan = unit_line().plan(1.0, 2.2)
    assert plan.target == 5 and plan.alpha == pytest.approx(0.3 / 1.5)


def test_the_target_is_kept_until_reached():
    line = unit_line()
    assert line.plan(5.0, 4.5).target == 11  # anchor 5.5
    # 0.05 s before its arrival, so too close to be chosen now, but kept
    assert line.plan(5.45, 5.4).target == 11
    assert line.plan(5.52, 5.51).target == 12  # passed: the next
    line.set(0.0, 0.0, 1.0)  # the same line: kept
    assert line.plan(5.53, 5.52).target == 12
    line.set(0.0, 0.0, 0.9)  # a new line: chosen again
    assert line.plan(5.53, 5.52).target == 13  # l(5.63) = 6.26


@pytest.mark.parametrize("offset", [-0.5, 0.5])
def test_an_offset_closes_by_the_target_anchor(offset):
    line = unit_line()
    times, positions, plans = follow(line, 5.0, 5.0 + offset, 5.0)
    first = plans[0]
    assert first.alpha == pytest.approx(2.0 if offset < 0 else 0.5)
    reached = positions >= ANCHORS[first.target]
    k = np.argmax(reached)  # the first tick at or past the target
    # alpha is constant until then, and the output overshoots the line by at most one tick
    assert np.allclose([p.alpha for p in plans[:k]], first.alpha, rtol=0, atol=1e-9)
    offsets = positions - times
    assert abs(offsets[k]) <= abs(first.alpha - 1.0) * TICK + 1e-12
    # after the next anchor the output is on the line, at its rate
    later = times > ANCHORS[first.target] + 1.0
    assert np.all(np.abs(offsets[later]) < 2e-3)
    assert np.allclose([p.alpha for p, keep in zip(plans, later) if keep], 1.0, atol=5e-3)


def test_recovers_after_clipping():
    line = unit_line()
    times, positions, plans = follow(line, 5.0, 4.0, 10.0, clip=(0.75, 1.5))  # 1 s behind
    alphas = np.array([p.alpha for p in plans])
    assert np.all(np.isfinite(alphas)) and np.all(alphas > 0)
    assert np.all(alphas[times < 6.5] > 1.5)  # clipped while catching up
    later = times > 9.0  # caught up by about 7 s, at 0.5 s per s
    assert np.all(np.abs(positions[later] - times[later]) < 2e-3)
    assert np.allclose(alphas[later], 1.0, atol=5e-3)


@pytest.mark.parametrize("now, position", [(29.45, 29.45), (31.0, 31.0), (10.0, 29.8)])
def test_with_no_anchor_left_alpha_is_the_lines_rate(now, position):
    plan = unit_line(0.8).plan(now, position)
    assert plan.alpha == 1.25 and plan.target == -1 and np.isnan(plan.time_to_go)


def test_alpha_is_always_finite_and_positive():
    rng = np.random.default_rng(0)
    line = TargetLine(ANCHORS)
    for k in range(2000):
        if k == 0 or rng.random() < 0.2:
            line.set(rng.uniform(-5, 35), rng.uniform(-5, 35), rng.uniform(0.3, 3.0))
        now = rng.uniform(-5, 35)
        position = rng.choice(ANCHORS) if rng.random() < 0.2 else rng.uniform(-5, 35)
        alpha = line.plan(now, position).alpha
        assert np.isfinite(alpha) and alpha > 0


@pytest.mark.parametrize("b_hat", [0.0, -1.0, np.nan, np.inf])
def test_b_hat_must_be_positive_and_finite(b_hat):
    with pytest.raises(ValueError):
        TargetLine(ANCHORS).set(0.0, 0.0, b_hat)


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        TargetLine(ANCHORS, h_min=0.0)
    with pytest.raises(ValueError):
        TargetLine(ANCHORS).set(np.nan, 0.0, 1.0)
    with pytest.raises(RuntimeError):
        TargetLine(ANCHORS).plan(0.0, 0.0)
