"""Tests for AccompanionR (the ACCompanion's reactive tempo model) and Clipped."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.constants import TICK
from online_alignment.update import AccompanionR, Clipped, ConstantTempo, UpdateStep
from tests.core.update.simulator import line, simulate

ANCHORS = np.arange(0.0, 30.0, 0.5)  # every 0.5 s of reference


def run(observations, anchors=ANCHORS, duration=30.0, start=(0.0, 0.0), **kwargs):
    """R behind the output stage, through the simulator. Every alpha R requests must be
    finite and > 0 (the spec's test 9).

    Returns:
        the model (for its logs) and the output log, 2xN [reference; query] at the ticks.
    """
    r = AccompanionR(anchors, **kwargs)
    output = simulate(Clipped(r, r.alpha_max), observations, duration=duration, start=start)
    alphas = r.tick_log["alpha"]
    assert len(alphas) == output.shape[1] - 1
    assert np.all(np.isfinite(alphas)) and np.all(alphas > 0)
    return r, output


def tempo_step(at=5.0, before=1.0, after=1.3, duration=30.0):
    """Observations every tick of a soloist from (0, 0) changing tempo at query time `at`."""
    q = np.arange(0.0, duration, TICK)
    return np.stack([np.where(q < at, before * q, before * at + after * (q - at)), q])


def jittered(rate=1.0, sigma=0.02, seed=0):
    obs = line(rate)
    obs[0] += np.random.default_rng(seed).normal(0.0, sigma, obs.shape[1])
    return obs


# ------------------------------------------------------------------------------- AccompanionR


def test_a_steady_soloist_is_followed_exactly():
    # b0 = the soloist's tempo, so the output starts on the line
    r, output = run(line(1.2), b0=1 / 1.2)
    assert np.allclose(output[0], 1.2 * output[1], rtol=0, atol=1e-9)
    after = r.tick_log["t"] > 0.5 / 1.2  # the second crossing
    assert np.allclose(r.tick_log["alpha"][after], 1.2, rtol=0, atol=1e-9)
    crossings = r.crossing_log
    assert np.array_equal(crossings["n"], np.arange(len(ANCHORS)))
    assert np.allclose(crossings["A"], 0.0, atol=1e-9)


def test_irregular_anchors_give_the_exact_tempo():
    gaps = np.random.default_rng(1).uniform(0.5, 0.65, 50)  # uneven, as in the review's probes
    anchors = np.r_[0.3, 0.3 + np.cumsum(gaps)]
    r, _ = run(line(1.25), anchors=anchors)
    crossings, ticks = r.crossing_log, r.tick_log
    assert np.array_equal(crossings["n"], np.arange(len(anchors)))
    assert np.allclose(crossings["b_hat"][1:], 0.8, rtol=0, atol=1e-12)
    # the output starts at b0 = 1, behind the soloist, and is with them from the third anchor
    assert np.allclose(crossings["A"][2:], 0.0, atol=1e-9)
    assert np.allclose(ticks["alpha"][ticks["t"] > crossings["s_tilde"][3]], 1.25, atol=1e-3)


@pytest.mark.parametrize("offset", [-0.2, 0.2])
def test_an_offset_closes_by_the_first_target_anchor(offset):
    # alpha 1.4 behind, 0.6 ahead: inside the output stage's [0.5, 2]
    r, output = run(line(1.0), start=(0.0, offset))
    ticks, crossings = r.tick_log, r.crossing_log
    assert ticks["alpha"][0] == pytest.approx(1.0 + (-offset) / 0.5)
    assert ticks["target"][0] == 1  # anchor 0.5
    # the output crosses the target anchor as the soloist does, and stays with them
    assert np.allclose(crossings["A"][1:], 0.0, atol=1e-9)
    if offset < 0:
        assert crossings["A"][0] > 0  # late at anchor 0
    later = ticks["t"] > 1.6
    assert np.all(np.abs(output[0, 1:][later] - output[1, 1:][later]) < 1e-3)
    assert np.allclose(ticks["alpha"][later], 1.0, atol=1e-4)


@pytest.mark.parametrize("offset, alpha, target", [(-0.5, 2.0, 1), (0.5, 0.5, 2)])
def test_the_specs_half_second_offsets_close_by_the_first_target_anchor(offset, alpha, target):
    # the spec's test 2. 0.5 s behind, the request is exactly the clip limit, 2; 0.5 s ahead,
    # the output already sits on the 0.5 s anchor, so it aims at 1.0 s, at exactly 0.5
    r, output = run(line(1.0), start=(0.0, offset))
    ticks, crossings = r.tick_log, r.crossing_log
    assert ticks["alpha"][0] == pytest.approx(alpha) and ticks["target"][0] == target
    assert np.allclose(crossings["A"][target:], 0.0, atol=1e-9)  # with the soloist from there
    later = ticks["t"] > 2.0
    assert np.all(np.abs(output[0, 1:][later] - output[1, 1:][later]) < 1e-3)
    assert np.allclose(ticks["alpha"][later], 1.0 / ticks["b_hat"][later], atol=1e-4)


def test_a_tempo_step_is_picked_up_from_the_first_gap_after_it():
    r, _ = run(tempo_step(at=5.0, after=1.3))
    crossings = r.crossing_log
    n = crossings["n"]
    assert np.allclose(crossings["b_hat"][(n >= 1) & (n <= 9)], 1.0, rtol=0, atol=1e-9)  # to 4.5
    # anchor 5.0's crossing is interpolated across the change, so the gaps on either side of
    # it measure something in between
    assert np.all((crossings["b_hat"][(n == 10) | (n == 11)] > 1 / 1.3))
    assert np.all((crossings["b_hat"][(n == 10) | (n == 11)] < 1.0))
    assert np.allclose(crossings["b_hat"][n >= 12], 1 / 1.3, rtol=0, atol=1e-9)  # from 6.0


@pytest.mark.parametrize("paper_index_order", [False, True])
def test_the_index_order_decides_which_tempo_the_new_line_uses(paper_index_order):
    r, _ = run(tempo_step(), paper_index_order=paper_index_order)
    ticks, crossings = r.tick_log, r.crossing_log
    processed = np.searchsorted(ticks["t"], crossings["s_tilde"], side="left")  # at that tick
    line_slope = ticks["b_hat"][processed]
    if paper_index_order:  # the tempo measured at the previous crossing
        assert np.allclose(line_slope[1:], crossings["b_hat"][:-1], rtol=0, atol=1e-12)
        assert line_slope[1] == 1.0  # b0
    else:  # the tempo measured here
        assert np.allclose(line_slope, crossings["b_hat"], rtol=0, atol=1e-12)


def test_jitter_crosses_each_anchor_once_in_order():
    r, _ = run(jittered(sigma=0.02), g_min=0.0)
    crossings = r.crossing_log
    assert np.array_equal(crossings["n"], np.arange(len(ANCHORS)))
    assert np.all(np.diff(crossings["s_tilde"]) >= 0)
    assert np.all((crossings["b_hat"] >= 0.5) & (crossings["b_hat"] <= 2.0))


def test_tiny_gaps_blow_the_tempo_up_unless_guarded():
    tiny = np.arange(0.0, 30.0, 0.02)  # anchors 20 ms apart, as far apart as the jitter
    obs = jittered(sigma=0.02)

    def tempos(g_min):
        crossings = run(obs, anchors=tiny, g_min=g_min)[0].crossing_log
        return crossings["b_hat"][~crossings["skipped"]]

    unguarded = tempos(None)
    assert unguarded.min() < 0.5 and unguarded.max() > 2.0
    clipped = tempos(0.0)
    assert clipped.min() >= 0.5 and clipped.max() <= 2.0
    merged = tempos(0.3)  # anchors 0.3 s apart: within ~10%
    assert np.median(np.abs(merged - 1.0)) < 0.1 and np.all(np.abs(merged - 1.0) < 0.2)


def test_in_a_stall_the_output_keeps_going_at_the_last_tempo():
    q = np.arange(0.0, 30.0, TICK)
    obs = np.stack([np.where(q < 5, q, np.where(q < 8, 5.0, q - 3.0)), q])  # held 5-8 s
    r, output = run(obs)
    ticks = r.tick_log
    # the last crossing (5.0, interpolated across the stop) set the line's tempo; once on the
    # line, the output plays at it
    held = (ticks["t"] > 6.2) & (ticks["t"] < 8.0)
    assert np.allclose(ticks["alpha"][held], 1 / ticks["b_hat"][held], rtol=0, atol=1e-4)
    assert output[0, 1:][ticks["t"] > 7.9][0] > 7.8  # 3 s ahead of the soloist by the end


def test_before_any_crossing_alpha_is_one_over_b0():
    q = np.arange(0.0, 5.0, TICK)
    obs = np.stack([np.full_like(q, 0.2), q])  # held below the first anchor
    r, _ = run(obs, anchors=np.arange(0.5, 30.0, 0.5), b0=0.8, duration=5.0)
    assert np.all(r.tick_log["alpha"] == 1.25)
    assert len(r.crossing_log["n"]) == 0


def test_the_line_has_slope_b0_until_the_second_crossing():
    r, _ = run(line(1.0), anchors=np.arange(1.0, 30.0, 1.0), b0=0.8, duration=5.0)
    ticks = r.tick_log
    before = ticks["t"] < 1.0
    assert np.all(ticks["alpha"][before] == 1.25) and np.all(ticks["target"][before] == -1)
    first = (ticks["t"] >= 1.0) & (ticks["t"] < 2.0)
    assert np.all(ticks["b_hat"][first] == 0.8)
    assert np.allclose(ticks["b_hat"][ticks["t"] >= 2.0 + TICK], 1.0)


def test_in_paper_order_the_line_has_slope_b0_until_the_third_crossing():
    r, _ = run(
        line(1.0), anchors=np.arange(1.0, 30.0, 1.0), b0=0.8, duration=5.0, paper_index_order=True
    )
    ticks = r.tick_log
    first_two = (ticks["t"] >= 1.0) & (ticks["t"] < 3.0)  # b_obs at 2 s is used from 3 s
    assert np.all(ticks["b_hat"][first_two] == 0.8)
    assert np.allclose(ticks["b_hat"][ticks["t"] >= 3.0 + TICK], 1.0)


def test_anchors_crossed_at_the_same_instant_leave_the_tempo_alone():
    obs = line(1.0)
    obs[0] += 3.0  # the first observation is already past anchors 0 to 3.0
    r, _ = run(obs, b0=0.8)
    crossings = r.crossing_log
    assert np.all(crossings["skipped"][:7]) and not crossings["skipped"][7]
    assert np.all(crossings["b_hat"][:7] == 0.8)
    assert crossings["b_hat"][7] == pytest.approx(1.0)


@pytest.mark.parametrize("past", [0.5, 0.9])
def test_the_first_gap_after_a_mid_gap_start_is_not_measured(past):
    # first seen `past` of the way from anchor 3 to 4: anchor 3 is crossed at the first
    # observation's time, after the soloist, so the gap to 4 would read b_obs = 1 - past
    obs = line(1.0)
    obs[0] += 3.0 + past
    r, _ = run(obs, anchors=np.arange(0.0, 30.0, 1.0), b0=0.8, start=(0.0, 3.0 + past))
    crossings = r.crossing_log
    assert np.all(np.isnan(crossings["b_obs"][:5])) and np.all(crossings["skipped"][:5])
    assert crossings["s_tilde"][4] == pytest.approx(1.0 - past)
    assert np.all(crossings["b_hat"][:5] == 0.8)
    assert crossings["b_obs"][5] == pytest.approx(1.0) == crossings["b_hat"][5]
    assert r.tick_log["alpha"].max() < 2.0  # within the clip; measuring that gap asks > 100


def test_a_start_exactly_at_an_anchor_measures_the_next_gap():
    obs = line(1.0)
    obs[0] += 3.0  # anchor 3 is crossed at the first observation's time, exactly
    r, _ = run(obs, anchors=np.arange(0.0, 30.0, 1.0), b0=0.8, start=(0.0, 3.0))
    crossings = r.crossing_log
    assert np.all(crossings["skipped"][:4])
    assert crossings["b_obs"][4] == pytest.approx(1.0) and not crossings["skipped"][4]


def test_g_min_merges_the_anchors_and_turns_the_guard_on():
    assert not AccompanionR(ANCHORS).guarded
    r = AccompanionR([0.0, 0.1, 0.5, 0.6, 1.0], g_min=0.3)
    assert r.guarded and np.array_equal(r.anchors, [0.0, 0.5, 1.0])
    assert np.array_equal(AccompanionR(ANCHORS, g_min=0.0).anchors, ANCHORS)


def test_reset_starts_a_new_performance():
    r, _ = run(line(1.0), duration=5.0)
    r.reset((0.0, 0.0))
    assert len(r.tick_log["t"]) == 0 and len(r.crossing_log["n"]) == 0
    assert r.b_hat == r.b0 and r.line.b_hat is None


@pytest.mark.parametrize(
    "kwargs", [{"b0": 0.0}, {"b0": np.inf}, {"alpha_max": 0.9}, {"h_min": 0.0}, {"g_min": -1.0}]
)
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        AccompanionR(ANCHORS, **kwargs)


# ------------------------------------------------------------------------------------ Clipped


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
