"""Tests for the anchor utilities: merge_anchors and CrossingTracker."""

# library imports
import numpy as np
import pytest

# custom imports
from online_alignment.constants import TICK
from online_alignment.update import CrossingTracker, merge_anchors
from tests.core.update.simulator import line

ANCHORS = np.arange(0.5, 20.0, 0.5)  # every 0.5 s of reference


def fired(crossings):
    return [c.n for c in crossings]


def times(crossings):
    return np.array([c.time for c in crossings])


# ------------------------------------------------------------------------------- merge_anchors


def test_merging_with_g_min_0_keeps_every_anchor():
    anchors = np.array([0.0, 0.01, 0.5, 0.52, 3.0])
    merged = merge_anchors(anchors)
    assert np.array_equal(merged, anchors)
    assert merged is not anchors


def test_merging_keeps_the_earliest_of_close_anchors():
    assert np.array_equal(merge_anchors([0.0, 0.1, 0.25, 0.3, 1.0], g_min=0.2), [0.0, 0.25, 1.0])
    # gaps are measured from the last anchor kept, not the previous anchor
    assert np.array_equal(merge_anchors([0.0, 0.15, 0.3, 0.45], g_min=0.2), [0.0, 0.3])


@pytest.mark.parametrize("anchors", [[1.0, 0.5], [0.5, 0.5], [0.0, np.nan], [[0.0, 1.0]]])
def test_anchors_must_be_1d_finite_and_strictly_increasing(anchors):
    with pytest.raises(ValueError):
        merge_anchors(anchors)
    with pytest.raises(ValueError):
        CrossingTracker(anchors)


@pytest.mark.parametrize("g_min", [-0.1, np.nan])
def test_g_min_must_be_non_negative(g_min):
    with pytest.raises(ValueError):
        merge_anchors([0.0, 1.0], g_min=g_min)


# ----------------------------------------------------------------------------- CrossingTracker


def test_a_steady_soloist_crosses_each_anchor_on_time():
    tracker = CrossingTracker(ANCHORS)
    crossings = tracker.feed_many(line(1.2))
    assert fired(crossings) == list(range(len(ANCHORS)))
    assert np.allclose(times(crossings), ANCHORS / 1.2, rtol=0, atol=1e-12)
    assert np.array_equal(tracker.times, times(crossings))
    assert tracker.fired == len(ANCHORS)


def test_batches_of_any_size_give_the_same_crossings():
    obs = line(1.2)
    whole = CrossingTracker(ANCHORS).feed_many(obs)
    tracker = CrossingTracker(ANCHORS)
    cuts = np.sort(np.random.default_rng(0).integers(0, obs.shape[1], 300))  # some batches empty
    batched = [c for batch in np.split(obs, cuts, axis=1) for c in tracker.feed_many(batch)]
    assert batched == whole


def test_crossing_times_are_interpolated_in_the_observations_own_query_times():
    tracker = CrossingTracker([1.0, 2.0])
    assert tracker.feed(0.0, 0.0) == []
    assert tracker.feed(0.5, 0.3) == []
    # M rises from 0.5 at q = 0.3 to 1.5 at q = 1.1: anchor 1.0 is reached halfway, at 0.7
    crossings = tracker.feed(1.5, 1.1)
    assert fired(crossings) == [0]
    assert crossings[0].time == pytest.approx(0.7)


def test_jitter_never_crosses_an_anchor_twice_or_goes_back_in_time():
    obs = line(1.0)
    obs[0] += np.random.default_rng(0).normal(0.0, 0.02, obs.shape[1])
    crossings = CrossingTracker(ANCHORS).feed_many(obs)
    assert fired(crossings) == list(range(len(ANCHORS)))
    assert np.all(np.diff(times(crossings)) >= 0)


def test_one_observation_past_three_anchors_crosses_each_at_its_own_time():
    tracker = CrossingTracker([1.0, 1.5, 2.0, 2.5])
    tracker.feed(0.0, 0.0)
    crossings = tracker.feed(2.0, 1.0)  # M from 0 to 2 between q = 0 and 1
    assert fired(crossings) == [0, 1, 2]
    assert np.allclose(times(crossings), [0.5, 0.75, 1.0])
    assert tracker.fired == 3


def test_the_first_observation_crosses_the_anchors_it_is_already_past_at_its_own_time():
    tracker = CrossingTracker([0.0, 1.0, 2.0, 3.0])
    crossings = tracker.feed(2.5, 4.0)
    assert fired(crossings) == [0, 1, 2]
    assert np.array_equal(times(crossings), [4.0, 4.0, 4.0])


def test_first_position_is_the_first_finite_observation():
    tracker = CrossingTracker([0.0, 1.0, 2.0, 3.0])
    assert np.isnan(tracker.first_position)
    tracker.feed(np.nan, 0.5)  # no position yet
    assert np.isnan(tracker.first_position)
    tracker.feed(2.5, 1.0)
    tracker.feed(2.9, 1.1)
    assert tracker.first_position == 2.5
    tracker.reset()
    assert np.isnan(tracker.first_position)


def test_moving_back_never_crosses_an_anchor_again():
    tracker = CrossingTracker([1.0, 2.0, 3.0])
    tracker.feed(0.0, 0.0)
    assert fired(tracker.feed(2.2, 1.0)) == [0, 1]
    assert tracker.feed(2.1, 1.1) == []  # a small step back
    assert tracker.feed(0.5, 1.2) == []  # a large one, as when the aligner corrects itself
    assert tracker.feed(1.5, 1.3) == []  # past anchor 1.0 again
    assert tracker.feed(2.2, 1.4) == []  # back at the old maximum
    # M rises from 2.2 at q = 1.4 to 3.2 at q = 1.5: anchor 3.0 at 1.48
    crossings = tracker.feed(3.2, 1.5)
    assert fired(crossings) == [2]
    assert crossings[0].time == pytest.approx(1.48)


def test_a_stall_crosses_nothing():
    q = np.arange(0.0, 3.0, TICK)
    tracker = CrossingTracker(ANCHORS)
    assert tracker.feed_many(np.stack([np.full_like(q, 0.3), q])) == []
    assert tracker.feed_many(np.empty((2, 0))) == []
    assert tracker.fired == 0 and tracker.running_max == 0.3


def test_observations_without_a_position_are_skipped():
    tracker = CrossingTracker([1.0])
    tracker.feed(0.0, 0.0)
    assert tracker.feed(np.nan, 0.5) == []
    crossings = tracker.feed(2.0, 1.0)  # interpolated from (0, 0), the last observation kept
    assert crossings[0].time == pytest.approx(0.5)


def test_query_times_must_not_decrease():
    tracker = CrossingTracker([1.0])
    tracker.feed(0.0, 1.0)
    tracker.feed(0.1, 1.0)  # equal is fine
    with pytest.raises(ValueError):
        tracker.feed(0.2, 0.9)
    with pytest.raises(ValueError):
        tracker.feed_many(np.zeros((3, 2)))


@pytest.mark.parametrize("q", [np.nan, np.inf])
def test_query_times_must_be_finite(q):
    tracker = CrossingTracker([1.0])
    tracker.feed(0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        tracker.feed(0.3, q)
    with pytest.raises(ValueError, match="finite"):
        tracker.feed(np.nan, q)  # even without a position
    crossings = tracker.feed(2.0, 1.0)  # the order check still holds after the rejection
    assert crossings[0].time == pytest.approx(0.5)
    with pytest.raises(ValueError, match="decrease"):
        tracker.feed(2.0, 0.5)


def test_reset_forgets_everything():
    tracker = CrossingTracker(ANCHORS)
    tracker.feed_many(line(1.0, duration=5.0))
    tracker.reset()
    assert tracker.fired == 0 and tracker.running_max == -np.inf
    assert np.all(np.isnan(tracker.times))
    assert fired(tracker.feed_many(line(1.0, duration=5.0)))[:2] == [0, 1]
