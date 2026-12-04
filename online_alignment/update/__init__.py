"""Update steps: turn an aligner's observations into the accompaniment's playback rate.

Each update step subclasses ``UpdateStep``: ``reset(start)`` once per performance, then
``step(t, new_observations, position) -> alpha`` once per tick. This is the interface the
accompaniment evaluation benchmark (``accompaniment_eval``) simulates; this package does not
depend on it.

Building blocks for anchor-based tempo models: ``merge_anchors`` and ``CrossingTracker``
(``anchors``), which finds when the soloist, as the aligner sees them, reaches each anchor;
and ``TargetLine`` (``target_line``), which steers the output onto a predicted soloist
trajectory. The ACCompanion's tempo models (``accompanion``: ``AccompanionR``,
``AccompanionMA``, ``AccompanionL``) are built from them. ``Clipped`` is the shared output
stage: it clips any update step's rate to [1 / alpha_max, alpha_max].
"""

from .accompanion import AccompanionL, AccompanionMA, AccompanionR
from .anchors import Crossing, CrossingTracker, g_min_from_jitter, merge_anchors
from .base import UpdateStep
from .constant import ConstantTempo
from .meet import MeetAligner
from .output import Clipped
from .target_line import Plan, TargetLine

__all__ = [
    "UpdateStep",
    "ConstantTempo",
    "MeetAligner",
    "Crossing",
    "CrossingTracker",
    "merge_anchors",
    "g_min_from_jitter",
    "Plan",
    "TargetLine",
    "AccompanionR",
    "AccompanionMA",
    "AccompanionL",
    "Clipped",
]
