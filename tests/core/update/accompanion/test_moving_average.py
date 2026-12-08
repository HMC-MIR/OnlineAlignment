"""Tests for AccompanionMA (the ACCompanion's moving average tempo model)."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.update import AccompanionMA, AccompanionR, Clipped
from tests.core.update.simulator import line, simulate
from tests.core.update.accompanion.test_reactive import ANCHORS, jittered, tempo_step


def run(observations, model=AccompanionMA, anchors=ANCHORS, duration=30.0, **kwargs):
    m = model(anchors, **kwargs)
    simulate(Clipped(m, m.alpha_max), observations, duration=duration, start=(0.0, 0.0))
    alphas = m.tick_log["alpha"]
    assert np.all(np.isfinite(alphas)) and np.all(alphas > 0)
    return m


def test_each_crossing_averages_the_last_estimate_with_the_last_gap():
    m = run(tempo_step(at=5.0, after=1.3), eta=0.7)
    crossings = m.crossing_log
    b_hat, b_obs = crossings["b_hat"], crossings["b_obs"]
    assert b_hat[0] == 1.0  # the first crossing measures nothing: b0
    assert np.allclose(b_hat[1:], 0.7 * b_hat[:-1] + 0.3 * b_obs[1:], rtol=0, atol=1e-12)


def test_the_tempo_converges_geometrically_after_a_step():
    m = run(tempo_step(at=5.0, after=1.3), eta=0.5)
    crossings = m.crossing_log
    n, b_hat = crossings["n"], crossings["b_hat"]
    # from anchor 6.0 every gap measures 1 / 1.3, so the error halves at each crossing
    err = b_hat[n >= 12][:10] - 1 / 1.3  # before it reaches rounding error
    assert np.all(err > 0)
    assert np.allclose(err[1:] / err[:-1], 0.5, rtol=1e-9)


def test_a_steady_soloist_is_followed_exactly():
    m = run(line(1.2), b0=1 / 1.2, eta=0.8)
    assert np.allclose(m.crossing_log["A"], 0.0, atol=1e-9)


def test_irregular_anchors_give_the_exact_tempo():
    gaps = np.random.default_rng(1).uniform(0.5, 0.65, 50)  # uneven, as in the review's probes
    anchors = np.r_[0.3, 0.3 + np.cumsum(gaps)]
    m = run(line(1.25), anchors=anchors, eta=0.5)
    crossings = m.crossing_log
    assert np.array_equal(crossings["n"], np.arange(len(anchors)))
    assert np.allclose(crossings["b_obs"][1:], 0.8, rtol=0, atol=1e-12)
    # from b0 = 1 the error to 0.8 halves at each crossing
    expected = 0.8 + 0.2 * 0.5 ** np.arange(len(anchors))
    assert np.allclose(crossings["b_hat"], expected, rtol=0, atol=1e-12)


def test_eta_zero_is_r():
    obs = jittered(sigma=0.02)
    ma = run(obs, eta=0.0, g_min=0.0)
    r = run(obs, model=AccompanionR, g_min=0.0)
    assert np.array_equal(ma.crossing_log["b_hat"], r.crossing_log["b_hat"])
    assert np.array_equal(ma.tick_log["alpha"], r.tick_log["alpha"])


def test_eta_one_keeps_b0():
    m = run(tempo_step(), eta=1.0, b0=0.9)
    assert np.all(m.crossing_log["b_hat"] == 0.9)


def test_smoothing_steadies_a_jittered_tempo():
    obs = jittered(sigma=0.02)
    ma = run(obs, eta=0.8, g_min=0.0).crossing_log["b_hat"][5:]
    r = run(obs, model=AccompanionR, g_min=0.0).crossing_log["b_hat"][5:]
    assert np.std(ma) < 0.5 * np.std(r)


@pytest.mark.parametrize("g_min, b_hat", [(0.0, 1.95), (None, 2.45)])
def test_the_guard_clips_before_averaging(g_min, b_hat):
    # from b_hat = 1.9, a gap at b_obs = 3: clipped to 2 and then averaged, 1.95; averaged and
    # then clipped it would be 2.0. Unguarded, 2.45
    m = AccompanionMA([0.0, 1.0, 2.0], eta=0.5, b0=1.9, g_min=g_min)
    m.step(0.0, np.array([[0.0], [0.0]]), 0.0)
    m.step(3.0, np.array([[1.0], [3.0]]), 0.0)
    crossings = m.crossing_log
    assert crossings["b_obs"][1] == 3.0
    assert crossings["b_hat"][1] == pytest.approx(b_hat, abs=1e-12)


def test_the_guard_keeps_b_hat_within_the_limits():
    m = run(jittered(sigma=0.02), anchors=np.arange(0.0, 30.0, 0.02), eta=0.5, g_min=0.0)
    b_hat = m.crossing_log["b_hat"]
    assert b_hat.min() >= 0.5 and b_hat.max() <= 2.0


@pytest.mark.parametrize("eta", [-0.1, 1.1, np.nan])
def test_a_bad_eta_is_rejected(eta):
    with pytest.raises(ValueError):
        AccompanionMA(ANCHORS, eta=eta)
