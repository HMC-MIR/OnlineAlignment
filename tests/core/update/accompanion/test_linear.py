"""Tests for AccompanionL (the ACCompanion's linear synchronization model)."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.update import AccompanionL, Clipped
from tests.core.update.simulator import line, simulate
from tests.core.update.accompanion.test_reactive import ANCHORS, jittered, tempo_step
from tests.core.update.accompanion.test_reactive import run as run_r


def run(observations, anchors=ANCHORS, duration=30.0, start=(0.0, 0.0), **kwargs):
    m = AccompanionL(anchors, **kwargs)
    simulate(Clipped(m, m.alpha_max), observations, duration=duration, start=start)
    alphas = m.tick_log["alpha"]
    assert np.all(np.isfinite(alphas)) and np.all(alphas > 0)
    return m


def crossed(m, *times):
    """Feed `m` the soloist reaching ANCHORS[0], ANCHORS[1], ... at `times`, one observation
    on each anchor."""
    for n, t in enumerate(times):
        m.step(t, np.array([[ANCHORS[n]], [t]]), 0.0)
    return m


@pytest.mark.parametrize("paper_index_order", [False, True])
def test_each_crossing_follows_the_papers_update(paper_index_order):
    eta_o, eta_b = 0.4, 0.15
    m = run(
        tempo_step(at=5.0, after=1.3), eta_o=eta_o, eta_b=eta_b, paper_index_order=paper_index_order
    )
    c = m.crossing_log
    a = ANCHORS[c["n"]]
    o_hat, A, b_hat = c["o_hat"], c["A_pred"], c["b_hat"]
    assert c["skipped"][0] and not c["skipped"][1:].any()
    assert A[0] == 0.0 and b_hat[0] == 1.0  # the first crossing resyncs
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


def test_irregular_anchors():
    gaps = np.random.default_rng(1).uniform(0.5, 0.65, 50)  # uneven, as in the review's probes
    anchors = np.r_[0.3, 0.3 + np.cumsum(gaps)]
    # at the right tempo every prediction is exact, however uneven the gaps
    c = run(line(1.25), anchors=anchors, b0=0.8).crossing_log
    assert np.allclose(c["A_pred"], 0.0, rtol=0, atol=1e-12)
    assert np.allclose(c["b_hat"], 0.8, rtol=0, atol=1e-12)
    # from b0 = 1, each prediction steps by the gap it spans, and L locks onto the tempo
    m = run(line(1.25), anchors=anchors)
    c = m.crossing_log
    o_hat, A, b_hat = c["o_hat"], c["A_pred"], c["b_hat"]
    expected = o_hat[:-1] - m.eta_o * A[:-1] + b_hat[:-1] * np.diff(anchors[c["n"]])
    assert np.allclose(o_hat[1:], expected, rtol=0, atol=1e-9)
    assert np.allclose(b_hat[-10:], 0.8, atol=1e-3) and np.all(np.abs(A[-10:]) < 1e-3)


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
    # the line from anchor 0 at 0 s, slope 1, predicts anchor 0.5 at 0.5 s
    early = 1.0 - crossed(AccompanionL(ANCHORS, eta_o=0.5, eta_b=0.1), 0.0, 0.4).b_hat
    late = crossed(AccompanionL(ANCHORS, eta_o=0.5, eta_b=0.1), 0.0, 0.6).b_hat - 1.0
    assert np.isclose(early, 0.02) and np.isclose(late, 0.01)


def test_a_tempo_update_to_zero_or_below_is_skipped():
    m = crossed(AccompanionL(ANCHORS, eta_b=10.0), 0.0, 0.3)  # 0.2 s early
    c = m.crossing_log  # b_hat would be 1 - 2 * 10 * 0.2 < 0
    assert c["b_obs"][-1] > 0 and c["A_pred"][-1] == pytest.approx(0.2)  # not a resync
    assert c["skipped"][-1] and m.b_hat == 1.0


def test_the_guard_clips_b_hat():
    m = AccompanionL(ANCHORS, eta_b=10.0, g_min=0.0, tempo_window=None)
    assert crossed(m, 0.0, 0.3).b_hat == 0.5
    m = run(jittered(sigma=0.05), eta_b=2.0, g_min=0.0, tempo_window=None)
    b_hat = m.crossing_log["b_hat"]
    assert b_hat.min() >= 0.5 and b_hat.max() <= 2.0


@pytest.mark.parametrize("start", [2.0, 2.3, 10.0])
def test_a_mid_piece_start_resyncs_instead_of_learning(start):
    # the anchors up to the first observation are crossed at its time, and after a mid-gap
    # start the next one is timed from it: read as the soloist early, each would cut b_hat
    obs = line(1.0)
    obs[0] += start
    m = run(obs, start=(0.0, start))
    c = m.crossing_log
    k = int(np.searchsorted(ANCHORS, start, side="right"))  # anchors crossed at once
    resynced = np.arange(len(c["n"])) < (k if start in ANCHORS else k + 1)
    assert np.array_equal(c["skipped"], resynced)
    assert np.all(c["A_pred"][resynced] == 0.0) and np.all(c["b_hat"][resynced] == 1.0)
    assert np.allclose(c["b_hat"], 1.0, rtol=0, atol=1e-12)
    assert np.allclose(c["A_pred"], 0.0, atol=1e-9)
    r, _ = run_r(obs, start=(0.0, start))  # at b_hat = b0 and A_pred = 0, L is R
    assert np.allclose(m.tick_log["alpha"], r.tick_log["alpha"], rtol=0, atol=1e-9)


def test_anchors_crossed_at_the_same_instant_resync():
    m = crossed(AccompanionL(ANCHORS), 0.0, 0.5)  # on time: b_hat 1
    m.step(0.5, np.array([[1.0], [0.5]]), 0.0)  # anchor 1.0 at the same instant as 0.5
    c = m.crossing_log
    assert c["b_obs"][2] == 0.0 and c["skipped"][2] and c["A_pred"][2] == 0.0
    assert m.b_hat == 1.0 and (m.line.tau_ref, m.line.a_ref) == (0.5, 1.0)


def test_without_onset_correction_l_never_converges():
    # eta_o = 0 is accepted (the benchmark's sweep uses it), but only the tempo corrects the
    # error: on a steady soloist at 1.2 it swings forever in the default order, grows in the
    # paper's, and with eta_b = 0 as well grows without bound
    def envelope(**kwargs):  # the largest |A_pred| in each quarter of a minute
        obs = line(1.2, duration=100.0)
        anchors = np.arange(0.0, 120.0, 0.5)
        m = run(obs, anchors=anchors, duration=60.0, tempo_window=None, **kwargs)
        return np.array([q.max() for q in np.array_split(np.abs(m.crossing_log["A_pred"]), 4)])

    assert envelope(eta_o=0.5, eta_b=0.1)[1:].max() < 1e-3  # the defaults converge
    assert np.allclose(envelope(eta_o=0.0, eta_b=0.1), 0.376, atol=0.002)  # a steady swing
    assert np.all(np.diff(envelope(eta_o=0.0, eta_b=0.1, paper_index_order=True)) > 0)
    assert np.all(np.diff(envelope(eta_o=0.0, eta_b=0.0)) > 2.9)


def test_the_defaults_are_the_original_codes():
    m = AccompanionL(ANCHORS)  # beats every 0.5 s
    assert (m.eta_o, m.beat_period, m.tempo_window, m.schedule) == (
        0.7,
        0.5,
        (0.25, 3.0),
        "corrected",
    )
    assert m.eta_b == pytest.approx(0.3 / 0.5)  # eta_t = 0.3 per beat
    m = AccompanionL(np.arange(0.0, 30.0, 0.1), beat_period=0.5)  # a grid, not the beats
    assert m.beat_period == 0.5 and m.eta_b == pytest.approx(0.6)
    assert AccompanionL(ANCHORS, eta_b=0.1).eta_b == 0.1


@pytest.mark.parametrize("window, b_hat", [((0.25, 3.0), 1.0), (None, 0.4)])
def test_the_tempo_window_skips_an_update_outside_it(window, b_hat):
    # 0.1 s early: b_hat 1 - 2 * 3 * 0.1 = 0.4, a beat period of 0.2 s, below 0.25 s
    m = crossed(AccompanionL(ANCHORS, eta_b=3.0, tempo_window=window), 0.0, 0.4)
    assert m.crossing_log["skipped"][-1] == (window is not None)
    assert m.b_hat == pytest.approx(b_hat)


def test_the_accompanion_schedule_corrects_a_crossing_later():
    obs = tempo_step(at=5.0, after=1.3)
    corrected = run(obs)
    accompanion = run(obs, schedule="accompanion")
    c, a = corrected.crossing_log, accompanion.crossing_log
    for key in ("n", "s_tilde", "o_hat", "A_pred", "b_hat", "skipped"):  # the same model
        assert np.array_equal(c[key], a[key])
    # the line through the prediction before its correction, not after
    assert accompanion.line.tau_ref == a["o_hat"][-1]
    assert corrected.line.tau_ref == pytest.approx(c["o_hat"][-1] - 0.7 * c["A_pred"][-1])
    assert not np.array_equal(c["A"], a["A"])  # the output differs


def test_reset_clears_the_prediction():
    m = run(tempo_step())
    m.reset(None)
    assert m.b_hat == m.b0 and m.line.b_hat is None and len(m.crossing_log["n"]) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eta_o": -0.1},
        {"eta_o": 1.5},
        {"eta_o": np.nan},
        {"eta_b": -1.0},
        {"eta_b": np.inf},
        {"beat_period": 0.0},
        {"beat_period": np.nan},
        {"tempo_window": (3.0, 0.25)},
        {"tempo_window": (-1.0, 3.0)},
        {"tempo_window": (np.nan, 3.0)},
        {"schedule": "late"},
    ],
)
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        AccompanionL(ANCHORS, **kwargs)


def test_one_anchor_needs_a_beat_period():
    with pytest.raises(ValueError, match="beat_period"):
        AccompanionL([1.0])
    assert AccompanionL([1.0], beat_period=0.5).eta_b == pytest.approx(0.6)
