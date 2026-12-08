"""Tests for AccompanionOriginal (the original ACCompanion's tempo models as update steps)."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.update import Clipped
from tests.core.update.accompanion.test_matches_original import SOLOISTS
from tests.core.update.accompanion.test_reactive import ANCHORS
from tests.core.update.simulator import line, simulate

pytest.importorskip("scipy")  # the original's tempo_models.py imports it
from online_alignment.update.accompanion.original import (  # noqa: E402
    MODELS,
    AccompanionOriginal,
    make_model,
    tempo_models,
)


def run(model, observations, duration=30.0):
    """The model behind the output stage. Every alpha it requests must be finite and > 0."""
    output = simulate(Clipped(model, model.alpha_max), observations, duration=duration)
    alphas = model.tick_log["alpha"]
    assert np.all(np.isfinite(alphas)) and np.all(alphas > 0)
    return model, output


@pytest.mark.parametrize("soloist", SOLOISTS)
@pytest.mark.parametrize("name", MODELS)
def test_every_model_follows_every_soloist(name, soloist):
    m, output = run(AccompanionOriginal(ANCHORS, name, score_unit=0.5), SOLOISTS[soloist])
    log = m.crossing_log
    assert len(log["n"]) == len(ANCHORS)  # every anchor crossed, once
    assert np.all(np.isfinite(output))


def test_bad_arguments_raise():
    with pytest.raises(ValueError, match="unknown model"):
        AccompanionOriginal(ANCHORS, "XSM")
    with pytest.raises(ValueError, match="score_unit"):
        AccompanionOriginal(ANCHORS, "RSM", score_unit=0.0)


def test_the_logs_carry_the_models_output():
    m, _ = run(AccompanionOriginal(ANCHORS, "RSM", score_unit=0.5), line(1.25))
    log = m.crossing_log
    # RSM's estimated onset is the performed one, with the time offset removed
    np.testing.assert_allclose(log["est_onset"], log["s_tilde"], rtol=0, atol=1e-12)
    # its beat period is the last gap's, per score unit
    np.testing.assert_allclose(log["beat_period"][1:], 0.5 * log["b_obs"][1:], rtol=1e-12)
    np.testing.assert_allclose(log["b_hat"][1:], 0.8, rtol=1e-9)
    assert log["resynced"].dtype == bool and not log["resynced"].any()


def test_an_onset_at_zero_needs_the_time_offset():
    """The original reads an onset at 0.0 s as no onset (`if self.prev_perf_onset:`)."""
    soloist = line(1.25)  # crosses the anchor at 0 s at 0 s
    offset, _ = run(AccompanionOriginal(ANCHORS, "RSM"), soloist)
    assert offset.crossing_log["b_hat"][1] == pytest.approx(0.8)
    no_offset, _ = run(AccompanionOriginal(ANCHORS, "RSM", time_offset=0.0), soloist)
    assert no_offset.crossing_log["b_hat"][1] == 1.0  # the gap from 0 s is not learned
    # any offset but 0 does: the models are shift-invariant
    _, a = run(AccompanionOriginal(ANCHORS, "LSM", score_unit=0.5), SOLOISTS["sinusoidal"])
    _, b = run(
        AccompanionOriginal(ANCHORS, "LSM", score_unit=0.5, time_offset=10.0),
        SOLOISTS["sinusoidal"],
    )
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


@pytest.mark.parametrize("name", MODELS)
def test_crossings_at_the_same_instant_resync(name):
    soloist = line(1.0)
    soloist[0] += 5.0  # the first observation is already past the anchors up to 5 s
    m, _ = run(AccompanionOriginal(ANCHORS, name, score_unit=0.5), soloist)
    log = m.crossing_log
    caught_up = log["n"][(log["n"] > 0) & (log["n"] <= 10)]
    assert log["resynced"][caught_up].all() and not log["resynced"][11:].any()
    # a resync moves the model to the onset and learns no tempo
    np.testing.assert_array_equal(log["est_onset"][caught_up], 0.0)
    np.testing.assert_array_equal(log["beat_period"][caught_up], 0.5)


def test_without_resync_a_zero_period_keeps_the_slope():
    soloist = line(1.0)
    soloist[0] += 5.0
    m, _ = run(
        AccompanionOriginal(ANCHORS, "RSM", score_unit=0.5, resync_same_instant=False), soloist
    )
    log = m.crossing_log
    # RSM returns a period of 0 for each anchor crossed at the same instant
    np.testing.assert_array_equal(log["beat_period"][1:11], 0.0)
    assert log["skipped"][1:11].all() and not log["skipped"][11:].any()
    np.testing.assert_array_equal(log["b_hat"][:11], 1.0)


class Backwards:
    """A model whose tempo has gone negative, as JADAMSM's can."""

    def __init__(self, init_beat_period):
        self.beat_period, self.asynchrony = init_beat_period, 0.0

    def __call__(self, performed_onset, score_onset):
        return -1.0, performed_onset

    def resync(self, performed_onset, score_onset):
        pass


def test_an_invalid_period_keeps_the_slope():
    m, _ = run(AccompanionOriginal(ANCHORS, Backwards, b0=0.9), line(1.0))
    log = m.crossing_log
    assert log["skipped"].all()
    np.testing.assert_array_equal(log["b_hat"], 0.9)


def test_jadamsm_is_reproducible():
    """JADAMSM adds random motor noise. Its default generators are shared by every instance,
    created at import; make_model gives each model its own, seeded."""
    soloist = SOLOISTS["jittered"]
    m, first = run(AccompanionOriginal(ANCHORS, "JADAMSM", score_unit=0.5), soloist)
    _, again = run(m, soloist)  # reset() makes a new model
    _, other = run(AccompanionOriginal(ANCHORS, "JADAMSM", score_unit=0.5), soloist)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first, other)
    _, seeded = run(
        AccompanionOriginal(ANCHORS, lambda bp: make_model("JADAMSM", bp, seed=7), score_unit=0.5),
        soloist,
    )
    assert not np.array_equal(first, seeded)


def test_jadamsm_defaults_share_their_noise():
    """Why make_model seeds JADAMSM: built with the original's defaults, each run draws on from
    where the last one left off."""
    soloist = SOLOISTS["jittered"]

    def shared(bp):
        return tempo_models.JADAMSM(init_beat_period=bp)

    _, first = run(AccompanionOriginal(ANCHORS, shared, score_unit=0.5), soloist)
    _, second = run(AccompanionOriginal(ANCHORS, shared, score_unit=0.5), soloist)
    assert not np.array_equal(first, second)
