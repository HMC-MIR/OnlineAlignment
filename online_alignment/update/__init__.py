"""Update steps: turn an aligner's observations into the accompaniment's playback rate.

Each update step subclasses ``UpdateStep``: ``reset(start)`` once per performance, then
``step(t, new_observations, position) -> alpha`` once per tick. This is the interface the
accompaniment evaluation benchmark (``accompaniment_eval``) simulates; this package does not
depend on it.
"""

from .base import UpdateStep
from .constant import ConstantTempo
from .meet import MeetAligner

__all__ = [
    "UpdateStep",
    "ConstantTempo",
    "MeetAligner",
]
