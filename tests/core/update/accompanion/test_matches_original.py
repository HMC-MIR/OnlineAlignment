"""Our R, MA and L against the original ACCompanion's RSM, MASM and LSM.

The originals (CPJKU/accompanion 0b6141c) run through `AccompanionOriginal`, on the same
soloist, crossing tracker and target line as ours. R and MA are the same models as RSM and
MASM, so the outputs match. L at its defaults, which are LSM's (eta_o = eta_p = 0.7,
eta_b = eta_t / P with eta_t = 0.3 per beat of P reference seconds, and LSM's tempo window),
makes the same prediction, error and tempo at every crossing, and with schedule="accompanion",
which schedules from the prediction before its phase correction as the original does (see
`AccompanionOriginal`), the same output. From a mid-gap start R and MA skip the
first gap, whose start the aligner never saw, L resyncs there, and the originals learn from it
(update/README.md), so the soloists here start on an anchor; the last test pins the difference
for R and MA.
"""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.constants import TICK
from online_alignment.update import AccompanionL, AccompanionMA, AccompanionR, Clipped
from tests.core.update.accompanion.test_reactive import ANCHORS, jittered, tempo_step
from tests.core.update.simulator import line, simulate

pytest.importorskip("scipy")  # the original's tempo_models.py imports it
from online_alignment.update.accompanion.original import AccompanionOriginal  # noqa: E402

TOL = 1e-9  # s; the differences are rounding, about 1e-14


def sinusoidal(depth=0.2, period=7.0, duration=30.0):
    """A soloist whose rate swings between 1 - depth and 1 + depth."""
    q = np.arange(0.0, duration, TICK)
    return np.stack([q + depth * period / (2 * np.pi) * (1 - np.cos(2 * np.pi * q / period)), q])


def jittered_from_anchor_0():
    """`jittered`, first observed on anchor 0 rather than 0.0025 s past it."""
    obs = jittered()
    obs[0, 0] = 0.0
    return obs


SOLOISTS = {
    "steady": line(1.2),
    "tempo step": tempo_step(at=5.0, after=1.3),
    "sinusoidal": sinusoidal(),
    "jittered": jittered_from_anchor_0(),
}
UNITS = [0.5, 1.0]  # the score unit P: the anchors' spacing (beats), and reference seconds


def run(model, observations):
    output = simulate(Clipped(model, 2.0), observations, duration=30.0)
    return model.crossing_log, output


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("soloist", SOLOISTS)
@pytest.mark.parametrize("ours, theirs", [(AccompanionR, "RSM"), (AccompanionMA, "MASM")])
def test_r_and_ma_match_the_original(ours, theirs, soloist, unit):
    obs = SOLOISTS[soloist]
    our_log, our_output = run(ours(ANCHORS), obs)
    their_log, their_output = run(AccompanionOriginal(ANCHORS, theirs, score_unit=unit), obs)
    np.testing.assert_array_equal(our_log["n"], their_log["n"])
    np.testing.assert_allclose(our_log["b_hat"], their_log["b_hat"], rtol=0, atol=TOL)
    np.testing.assert_allclose(our_output, their_output, rtol=0, atol=TOL)


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("soloist", SOLOISTS)
def test_l_at_its_defaults_is_the_original_lsm(soloist, unit):
    obs = SOLOISTS[soloist]
    ours, our_output = run(AccompanionL(ANCHORS, beat_period=unit, schedule="accompanion"), obs)
    theirs, their_output = run(AccompanionOriginal(ANCHORS, "LSM", score_unit=unit), obs)
    np.testing.assert_array_equal(ours["n"], theirs["n"])
    # L marks its first crossing, a resync, as skipped; the adapter marks only bad periods
    assert ours["skipped"][0] and not ours["skipped"][1:].any() and not theirs["skipped"].any()
    # the predicted crossing, its error and the tempo after it
    np.testing.assert_allclose(ours["o_hat"], theirs["est_onset"], rtol=0, atol=TOL)
    np.testing.assert_allclose(ours["A_pred"], theirs["asynchrony"], rtol=0, atol=TOL)
    np.testing.assert_allclose(ours["b_hat"], theirs["b_hat"], rtol=0, atol=TOL)
    np.testing.assert_allclose(our_output, their_output, rtol=0, atol=TOL)


@pytest.mark.parametrize(
    "ours, theirs, b_hat", [(AccompanionR, "RSM", 0.2), (AccompanionMA, "MASM", 0.6)]
)
def test_from_a_mid_gap_start_r_and_ma_skip_the_first_gap_and_the_originals_do_not(
    ours, theirs, b_hat
):
    obs = line(1.0)
    obs[0] += 1.4  # first seen 0.8 of the way from anchor 1.0 to 1.5, reached 0.1 s later
    our_log, _ = run(ours(ANCHORS), obs)
    their_log, _ = run(AccompanionOriginal(ANCHORS, theirs), obs)
    np.testing.assert_array_equal(our_log["n"], their_log["n"])
    assert np.isnan(our_log["b_obs"][3]) and our_log["b_hat"][3] == 1.0  # b0 kept
    assert their_log["b_hat"][3] == pytest.approx(b_hat)  # 0.1 s / 0.5 s; MASM averages it with 1
