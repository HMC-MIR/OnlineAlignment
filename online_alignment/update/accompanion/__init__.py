"""Tempo models from Cancino-Chacon et al., "The ACCompanion", IJCAI 2023 (arXiv:2304.12939),
appendix A, adapted to anchors and a time-stretched output. One module per model:
``reactive`` (R) and ``moving_average`` (MA). Design notes: ``update/README.md``.
"""

from .moving_average import AccompanionMA
from .reactive import AccompanionR

__all__ = ["AccompanionR", "AccompanionMA"]
