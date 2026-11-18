"""A minimal copy of the accompaniment benchmark's simulator, for testing update steps."""

# library imports
import numpy as np

# custom imports
from online_alignment.constants import TICK


def simulate(update_step, observations, duration=30.0, start=(0.0, 0.0), tick=TICK):
    """Ticks t_k = t0 + k * tick from the start point (t0, r0); r_{k+1} = r_k + alpha_k * tick.

    Returns:
        output log: 2xN [reference; query] at the ticks.
    """
    t0, r0 = start
    times = t0 + tick * np.arange(int(np.floor((duration - t0) / tick)) + 1)
    available = np.searchsorted(observations[1], times, side="right")
    log = np.empty((2, len(times)))
    log[1] = times
    log[0, 0] = r0
    update_step.reset(start)
    seen = 0
    for k in range(len(times) - 1):
        alpha = update_step.step(times[k], observations[:, seen : available[k]], log[0, k])
        seen = available[k]
        assert isinstance(alpha, float) and alpha > 0
        log[0, k + 1] = log[0, k] + alpha * tick
    return log


def line(rate, lag=0.0, duration=30.0):
    """Observations every tick of a soloist at `rate` from (0, 0), `lag` s of reference behind."""
    t = np.arange(0.0, duration, TICK)
    return np.stack([np.maximum(rate * t - lag, 0), t])
