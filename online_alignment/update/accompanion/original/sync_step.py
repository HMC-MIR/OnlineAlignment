"""The original ACCompanion's tempo models, run unchanged as update steps."""

# standard imports
import contextlib
import io
from typing import Any, Callable, Optional, Union

# library imports
import numpy as np

# custom imports
from ..reactive import CROSSING_FIELDS, AccompanionR
from . import tempo_models

MODELS = ("RSM", "MASM", "LSM", "JADAMSM", "LTESM", "KTSM")


def make_model(name: str, init_beat_period: float, seed: int = 1984, **kwargs) -> Any:
    """A new SyncModel from the original's `tempo_models.py`, at its defaults unless `kwargs`
    say otherwise.

    JADAMSM's random generators default to two created once, at import, and shared by every
    instance, so a run would depend on the runs before it: it gets two new ones seeded with
    `seed` (the original's seed by default). LTESM prints when built; that output is
    swallowed.
    """
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; expected one of {MODELS}")
    if name == "JADAMSM":
        kwargs.setdefault("rng_motor", np.random.RandomState(seed))
        kwargs.setdefault("rng_timekeeper", np.random.RandomState(seed))
    with contextlib.redirect_stdout(io.StringIO()):
        return getattr(tempo_models, name)(init_beat_period=init_beat_period, **kwargs)


class AccompanionOriginal(AccompanionR):
    """One of the original ACCompanion's tempo models (CPJKU/accompanion 0b6141c,
    `accompanion/accompanist/tempo_models.py`, copied unchanged into this subpackage), run as
    an update step on our crossing tracker, target line and logs.

    At the soloist's crossing of anchor n at query time s_n, the model is called as the
    original's accompanist calls it, with the performed onset s_n and the score onset
    a_n / score_unit, and returns (beat_period, est_onset). The line goes through
    (est_onset, a_n) with slope beat_period / score_unit, which is where the original
    schedules the accompaniment from: it plays beat n + 1 at est_onset + beat_period, so a
    phase correction (LSM's, LTESM's, JADAMSM's) reaches the output one crossing later.
    `TargetLine` steers the output onto the line, as for R. Wrap it in `Clipped`.

    Units. With score_unit = P, the reference's beat period (s), the model works in beats, so
    its defaults (gains per beat, LSM's 0.25-3 s per beat window, KTSM's variances) mean what
    they mean in the original. With score_unit = 1 they are taken per reference second.

    Three things in the original need handling; none changes a model's arithmetic:

    - `if self.prev_perf_onset:` treats an onset at 0.0 s as no onset, so every time passed
      to the model has `time_offset` added (and est_onset has it removed). The models are
      shift-invariant.
    - A crossing at the same instant as the previous one (the first observation past several
      anchors) has no interval to learn a tempo from: RSM would return a period of 0. With
      `resync_same_instant` (the default) it goes to the model's own `resync`, which moves the
      model to the onset without learning a tempo, as the original does after a fermata.
    - A period that is not finite and > 0 (JADAMSM's tempo update is unbounded) keeps the
      line's previous slope, and the crossing is logged as skipped.

    Args:
        anchors: reference times (s) at which to observe the soloist, strictly increasing.
        model: one of `MODELS`, built by `make_model` at the original's defaults, or a
            function init_beat_period -> a new SyncModel (for other settings).
        score_unit: reference seconds per score unit of the model (P: beats; 1: seconds).
        b0: the slope before the first crossing (query s per reference s); the model starts
            at a beat period of b0 * score_unit.
        h_min: the least time (s) to leave to reach a new target anchor (`TargetLine`).
        alpha_max: the output stage's limit; kept for `Clipped(m, m.alpha_max)`.
        time_offset: added to every time passed to the model (s).
        resync_same_instant: send a crossing at the same instant as the previous one to the
            model's `resync`.

    Logs: `tick_log` is R's. `crossing_log` has R's fields, with b_obs the last gap's tempo
    (for reference) and b_hat the line's slope after the crossing, plus the model's
    beat_period, est_onset (with the offset removed) and asynchrony, and whether the crossing
    was resynced; skipped: the line kept its previous slope.
    """

    _crossing_fields = CROSSING_FIELDS + ("beat_period", "est_onset", "asynchrony", "resynced")

    def __init__(
        self,
        anchors,
        model: Union[str, Callable[[float], Any]],
        score_unit: float = 1.0,
        b0: float = 1.0,
        h_min: float = 0.1,
        alpha_max: float = 2.0,
        time_offset: float = 1.0,
        resync_same_instant: bool = True,
    ):
        if not (np.isfinite(score_unit) and score_unit > 0):
            raise ValueError(f"score_unit must be finite and > 0, got {score_unit}")
        if isinstance(model, str):
            name = model
            make_model(name, 1.0)  # check the name now
            self.make: Callable[[float], Any] = lambda bp: make_model(name, bp)
        else:
            self.make = model
        self.score_unit, self.time_offset = float(score_unit), float(time_offset)
        self.resync_same_instant = bool(resync_same_instant)
        super().__init__(anchors, b0=b0, h_min=h_min, alpha_max=alpha_max)

    def reset(self, start) -> None:
        super().reset(start)
        with contextlib.redirect_stdout(io.StringIO()):
            self.model = self.make(self.b0 * self.score_unit)
        self._last_s: Optional[float] = None

    def _cross(self, n: int, s: float) -> None:
        """Call the model at the soloist's crossing of anchor n at query time s."""
        a_n = self.anchors[n]
        b_obs = np.nan
        if n > 0:
            b_obs = (s - self._soloist.times[n - 1]) / (a_n - self.anchors[n - 1])
        perf, score = s + self.time_offset, a_n / self.score_unit
        resynced = self.resync_same_instant and self._last_s is not None and s <= self._last_s
        if resynced:
            self.model.resync(perf, score)
            period, est = self.model.beat_period, perf
        else:
            period, est = self.model(perf, score)
        self._last_s = s
        slope = period / self.score_unit
        skipped = not (np.isfinite(slope) and slope > 0)
        if not skipped:
            self.b_hat = slope
        self.line.set(est - self.time_offset, a_n, self.b_hat)
        asynchrony = float(getattr(self.model, "asynchrony", np.nan))
        self._crossings.append(
            (n, s, b_obs, self.b_hat, skipped, period, est - self.time_offset, asynchrony, resynced)
        )

    @property
    def crossing_log(self) -> dict:
        log = super().crossing_log
        log["resynced"] = log["resynced"].astype(bool)
        return log
