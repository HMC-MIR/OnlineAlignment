"""Tests for AccompanionL (the ACCompanion's linear synchronization model)."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.update import AccompanionL, Clipped
from tests.core.update.simulator import line, simulate
from tests.core.update.accompanion.test_reactive import ANCHORS, jittered, tempo_step


def run(observations, anchors=ANCHORS, duration=30.0, **kwargs):
    m = AccompanionL(anchors, **kwargs)
    simulate(Clipped(m, m.alpha_max), observations, duration=duration, start=(0.0, 0.0))
    alphas = m.tick_log["alpha"]
    assert np.all(np.isfinite(alphas)) and np.all(alphas > 0)
    return m


@pytest.mark.parametrize("paper_index_order", [False, True])
def test_each_crossing_follows_the_papers_update(paper_index_order):
    eta_o, eta_b = 0.4, 0.15
    m = run(tempo_step(at=5.0, after=1.3), eta_o=eta_o, eta_b=eta_b,
            paper_index_order=paper_index_order)
    c = m.crossing_log
    a = ANCHORS[c["n"]]
    o_hat, A, b_hat = c["o_hat"], c["A_pred"], c["b_hat"]
    assert not c["skipped"].any()
    assert A[0] == 0.0 and b_hat[0] == 1.0  # the first crossing starts the prediction
    assert np.allclose(A, o_hat - c["s_tilde"], rtol=0, atol=1e-12)
    # b_{n+1} = b_n - eta_b A_n, doubled when the soloist is early
    gain = np.where(A[1:] < 0, eta_b, 2 * eta_b)
    assert np.allclose(b_hat[1:], b_hat[:-1] - gain * A[1:], rtol=0, atol=1e-12)
    # o_hat_{n+1} = o_hat_n - eta_o A_n + b delta^score, b the new estimate or the previous
    b_line = b_hat[:-1] if not paper_index_order else np.r_[1.0, b_hat[:-2]]
    expected = o_hat[:-1] - eta_o * A[:-1] + b_line * np.diff(a)
    assert np.allclose(o_hat[1:], expected, rtol=0, atol=1e-9)
    assert (A[1:] > 0).any() and (A[1:] < 0).any()  # both branches were exercised


def test_a_steady_soloist_is_followed_exactly():
    m = run(line(1.2), b0=1 / 1.2)
    c = m.crossing_log
    assert np.allclose(c["A_pred"], 0.0, atol=1e-9)
    assert np.allclose(c["b_hat"], 1 / 1.2, rtol=0, atol=1e-12)
    assert np.allclose(c["A"], 0.0, atol=1e-9)


def test_it_locks_onto_a_tempo_change():
    m = run(tempo_step(at=5.0, after=1.3))
    c = m.crossing_log
    late = c["n"] >= 40
    assert np.allclose(c["b_hat"][late], 1 / 1.3, atol=1e-3)
    assert np.all(np.abs(c["A_pred"][late]) < 1e-2)


def test_full_onset_correction_and_no_tempo_learning_is_r_at_b0():
    m = run(tempo_step(), eta_o=1.0, eta_b=0.0, b0=0.9)
    c = m.crossing_log
    assert np.all(c["b_hat"] == 0.9)
    assert np.array_equal(m.tick_log["tau_ref"][-1:], c["s_tilde"][-1:])


def test_an_early_soloist_moves_the_tempo_twice_as_far():
    m = AccompanionL(ANCHORS, eta_o=0.5, eta_b=0.1)
    m._cross(0, 0.0)  # the line: (0, 0), slope 1
    m._cross(1, 0.4)  # predicted at 0.5: 0.1 s early
    early = 1.0 - m.b_hat
    m = AccompanionL(ANCHORS, eta_o=0.5, eta_b=0.1)
    m._cross(0, 0.0)
    m._cross(1, 0.6)  # 0.1 s late
    late = m.b_hat - 1.0
    assert np.isclose(early, 0.02) and np.isclose(late, 0.01)


def test_a_tempo_update_to_zero_or_below_is_skipped():
    m = AccompanionL(ANCHORS, eta_b=10.0)
    m._cross(0, 0.0)
    m._cross(1, 0.3)  # 0.2 s early: b_hat would be 1 - 2 * 10 * 0.2 < 0
    c = m.crossing_log
    assert c["skipped"][-1] and m.b_hat == 1.0


def test_the_guard_clips_b_hat():
    m = AccompanionL(ANCHORS, eta_b=10.0, g_min=0.0)
    m._cross(0, 0.0)
    m._cross(1, 0.3)
    assert m.b_hat == 0.5
    m = run(jittered(sigma=0.05), eta_b=2.0, g_min=0.0)
    b_hat = m.crossing_log["b_hat"]
    assert b_hat.min() >= 0.5 and b_hat.max() <= 2.0


def test_reset_clears_the_prediction():
    m = run(tempo_step())
    m.reset(None)
    assert m.b_hat == m.b0 and m.line.b_hat is None and len(m.crossing_log["n"]) == 0


@pytest.mark.parametrize("kwargs", [{"eta_o": -0.1}, {"eta_o": 1.5}, {"eta_o": np.nan},
                                    {"eta_b": -1.0}, {"eta_b": np.inf}])
def test_bad_learning_rates_are_rejected(kwargs):
    with pytest.raises(ValueError):
        AccompanionL(ANCHORS, **kwargs)
