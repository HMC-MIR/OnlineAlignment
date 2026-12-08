"""The original ACCompanion's tempo models, unchanged, as a reference for ours.

``tempo_models.py`` is copied unchanged from CPJKU/accompanion at commit 0b6141c
(``accompanion/accompanist/tempo_models.py``), under the Apache License 2.0 in ``LICENSE``
next to it; the rest of this package is MIT. It needs scipy: install the ``original`` extra.

``AccompanionOriginal`` runs one of its six models (``MODELS``: RSM, MASM, LSM, JADAMSM,
LTESM, KTSM) as an update step, on the same crossing tracker, target line and output stage
as our ports. The tests check our R, MA and L against RSM, MASM and LSM through it, and the
benchmark can run the models we haven't ported. It is not imported by
``online_alignment.update``.
"""

from .sync_step import MODELS, AccompanionOriginal, make_model

__all__ = ["AccompanionOriginal", "MODELS", "make_model"]
