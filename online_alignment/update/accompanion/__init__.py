"""Tempo models from Cancino-Chacon et al., "The ACCompanion", IJCAI 2023 (arXiv:2304.12939),
appendix A, adapted to anchors and a time-stretched output. One module per model:
``reactive`` (R), ``moving_average`` (MA) and ``linear`` (L). Design notes: ``update/README.md``.
The original's own code, as a reference: ``original`` (needs scipy; not imported here).
"""

from .linear import AccompanionL
from .moving_average import AccompanionMA
from .reactive import AccompanionR

__all__ = ["AccompanionR", "AccompanionMA", "AccompanionL"]
