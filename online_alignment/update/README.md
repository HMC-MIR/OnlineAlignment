# Update steps: design notes

Notes on the anchor-based tempo models (the ACCompanion's R model and those built on it) and
their shared parts: what each does, and where it departs from the published method. The
interface itself is in `base.py`.

## Anchors and crossings (`anchors.py`)

An anchor is a reference time (s) at which a model observes the soloist: a beat, an onset, a
grid point. The anchors are chosen outside the model and passed to it.

`CrossingTracker` finds when the soloist, as the aligner sees them, first reaches each anchor.

- **One step is one observation.** The spec's per-step rules apply to each observation
  (r, q), "at query time q the aligner places the soloist at reference time r", not to each
  tick. When the aligner reports once per tick the two coincide.
- **Crossing times are interpolated in the observations' own query times.** The tracker
  follows the running maximum M of r. Anchor n is crossed by the first observation that
  brings M to a_n or beyond, at
  `q_prev + (q - q_prev) (a_n - M_prev) / (M - M_prev)`, where q_prev and M_prev are the
  previous observation's query time and M. This is the spec's formula with the observations'
  timestamps in place of the tick times (t - 1) T and t T.
- **Each anchor is crossed once, and crossing times never decrease.** The aligner moving back
  is ignored: after it corrects itself, the next anchor is crossed only once r passes the old
  maximum (see Deferred).
- **The first observation** crosses every anchor it is already at or past, at its own time;
  there is nothing before it to interpolate from.
- **Observations with a non-finite r are skipped.** Query times must not decrease.

`merge_anchors(anchors, g_min)` drops anchors closer than `g_min` to the last anchor kept, so of
close anchors the earliest survives. **`g_min` defaults to 0** (no merging): it should be set
from the aligner's measured timing jitter sigma, which we haven't measured yet.
`g_min_from_jitter(sigma, max_error=0.1)` gives the spec's value, sqrt(2) sigma / 0.1: the
shortest gap whose tempo estimate is within 10% when each crossing is off by sigma.

### Deferred

Both are in the spec and will be added later:

- **The forward-jump flag**: marking crossings made by a leap of more than `jump_threshold` in
  one observation, or several anchors crossed in one observation, so models can skip their
  tempo update. For now such crossings are ordinary, each at its interpolated time.
- **Backward correction**: after r drops more than `jump_threshold` below M, resetting M so
  that the anchors above it are crossed again.

## The target line (`target_line.py`)

`TargetLine` steers the output onto the soloist's predicted trajectory, a line through
(tau_ref, a_ref) with slope 1 / b_hat: l(tau) = a_ref + (tau - tau_ref) / b_hat. A model sets
the line; every tick, `plan(now, position)` aims the output at a target anchor a_m, to reach it
when the soloist is predicted to, at arrival(a_m) = tau_ref + b_hat (a_m - a_ref):
alpha = (a_m - position) / (arrival(a_m) - now). With no anchor left to aim at, alpha =
1 / b_hat. alpha is not clipped here; `h_min` must be > 0, so alpha is always finite and > 0.

- **The target is kept until it is reached (a deviation from the spec).** The spec re-chooses
  the target every tick: the first anchor above the output arriving at least `h_min` from now.
  Then in the last `h_min` before each target the output re-aims at the next anchor before
  arriving, and keeps only about h_min / (b_hat gap + h_min) of its offset per anchor: from
  0.5 s behind with 0.5 s gaps, about 100, 17 and 3 ms at the first three anchors, never
  landing on the line. Here `h_min` only applies when choosing a target, which happens when the
  line changes, the output passes the target, or the target's arrival passes without the
  output reaching it (when clipped). Unclipped, the output lands on the line at the target,
  overshooting by at most one tick: |alpha - 1 / b_hat| TICK, 11 ms from 0.5 s off in the
  tests, then under 0.5 ms.
- **While clipped, the requested alpha grows as a missed arrival nears** (to hundreds), since
  the output is still far from the target; it stays finite, and the clip absorbs it.
- `set` with an unchanged line keeps the target, so a model may set its line every tick.

## The ACCompanion's R (`accompanion/reactive.py`)

Cancino-Chacón et al., "The ACCompanion", IJCAI 2023, appendix A.1 (arXiv:2304.12939). At each
soloist onset n, R predicts the next from the last one and takes its tempo from the last gap
alone: o_{n+1} = o_n + b_n delta_n^score, b_{n+1} = delta_n^perf / delta_n^score. No smoothing,
no correction.

`AccompanionR` does the same at anchors: at the soloist's crossing of anchor n (s_n, from the
`CrossingTracker`), b_obs = (s_n - s_{n-1}) / (a_n - a_{n-1}) becomes b_hat, and the line through
(s_n, a_n) with slope 1 / b_hat is the prediction. The original reschedules its MIDI from the
soloist's last note; a time-stretched output can't jump, so `TargetLine` steers it onto the line
by an anchor ahead instead. The rate is not clipped: wrap the model in `Clipped`, the shared
output stage, which clips any update step to [1 / alpha_max, alpha_max] (default 2).

- **`g_min` is the guard switch.** The spec's separate `guarded` flag is folded into it:
  `g_min=None` (default) is the paper's R, with no merging and no clip on b_obs; `g_min=0`
  clips b_obs to [1 / alpha_max, alpha_max] without merging; `g_min > 0` also merges anchors
  closer than `g_min`. The default is therefore unguarded (the spec's was guarded).
- **The rate limits are symmetric** in ratio, [1 / alpha_max, alpha_max], in both `Clipped`
  and the guard (the spec had [0.75, 1.5]).
- **No tempo update is skipped for jumps** (the jump flag is deferred): every crossing after
  the first updates the tempo, including two anchors crossed in one observation, where b_obs is
  that observation's slope.
- **A b_obs that isn't > 0 is never used**, guarded or not: two anchors crossed at the same
  instant (as when the first observation is already past several) would make b_hat 0.
- **`paper_index_order`** (default False): False, the line through anchor n uses the b_obs
  measured there; True, as printed in the paper, it uses the previous b_hat.
- **Startup:** alpha = 1 / b0 before the first crossing; the line has slope b0 until the second.
  `reset(start)` ignores `start`. Cueing the start is out of scope.
- **Stalls are not handled:** with no crossing (a held note) the line keeps advancing and the
  output with it, at 1 / b_hat, R's characteristic failure; it shows in the logs.
- **Crossing times are interpolated**, so a crossing next to a tempo change or a stop measures
  a little of both sides: a stop exactly at an anchor reads as slightly slower tempo there.
- **Logs:** `tick_log` and `crossing_log` (numpy arrays, cleared by `reset`) hold the spec's
  fields. In `tick_log`, `b_hat` is the slope of the line the plan used, which with
  `paper_index_order` lags the model's own estimate by a crossing. The output's crossing of
  each anchor ("realized") comes from a second `CrossingTracker` fed the output's positions,
  exact because the output moves linearly between ticks; A = realized - s_tilde (+: late).
- **Not yet tested** (deferred with the features): the spec's forward-jump and
  backward-correction tests.

## The ACCompanion's MA (`accompanion/moving_average.py`)

Appendix A.2: R with the tempo smoothed, b_{n+1} = eta_MA b_n + (1 - eta_MA) tau_n.
`AccompanionMA` subclasses `AccompanionR` and overrides only its tempo update (`_tempo`):
at each crossing after the first, b_hat <- eta b_hat + (1 - eta) b_obs, from b_hat = b0.
Everything above for R applies unchanged.

- **`eta` defaults to 0.5; the paper gives no value.** eta = 0 is R; eta = 1 keeps b0.
- **With the guard on, b_obs is clipped before averaging**, so one bad gap moves b_hat by at
  most (1 - eta) of the clipped range.
- **A skipped crossing (b_obs not > 0) leaves b_hat alone**, as in R; it is not averaged in.
- **`paper_index_order`** works as in R: True draws the line through anchor n with the
  previous b_hat, as eq. (5) does with b_n.

## The ACCompanion's L (`accompanion/linear.py`)

Appendix A.3: an error-correcting model. With A_n = o_hat_n - o_n, the prediction error,
o_hat_{n+1} = o_hat_n + b_n delta_n^score - eta_o A_n, and b_{n+1} = b_n - eta_b A_n if
A_n < 0, b_n - 2 eta_b A_n otherwise. `AccompanionL` subclasses `AccompanionR` and replaces its
crossing update: at the soloist's crossing of anchor n at s_n, o_hat_n is the current line's
arrival at a_n, and the new line passes through (o_hat_n - eta_o A_n, a_n) with slope 1 / b_hat.
The prediction is no longer pinned to the soloist's last crossing, as in R and MA.

- **The first crossing starts the prediction:** o_hat_0 = s_0, so A_0 = 0 and b_hat stays b0.
- **The paper gives no values;** eta_o defaults to 0.5 (in [0, 1]) and eta_b to 0.1 (1/s,
  >= 0). eta_o = 1 with eta_b = 0 is R at a fixed tempo b0.
- **The guard clips b_hat**, not b_obs, which L does not use: with g_min set, b_hat is kept in
  [1 / alpha_max, alpha_max]. Unguarded, an update to b_hat <= 0 is skipped.
- **`paper_index_order`**: True draws the line with the previous b_hat, so it reaches a_{n+1}
  exactly at the paper's o_hat_{n+1} (eq. 7 uses b_n). False, the default, uses the updated one.
- **`crossing_log`** adds o_hat and A_pred = o_hat - s_tilde (+: the soloist early); b_obs is
  logged for reference only.

## The original ACCompanion's models (`accompanion/original/`)

A reference for our ports, not a port: `tempo_models.py` is the original's own code, copied
unchanged from CPJKU/accompanion at 0b6141c under the Apache License 2.0 (`LICENSE` next to
it). It needs scipy (the `original` extra), so `online_alignment.update` doesn't import it.
`AccompanionOriginal(anchors, model, score_unit)` runs one of its six models (RSM, MASM, LSM,
JADAMSM, LTESM, KTSM) as an update step, built at the original's defaults, on `AccompanionR`'s
tracker, target line, startup and logs.

- **The model is called as the original's accompanist calls it**, at each crossing, with the
  performed onset s_n and the score onset a_n / score_unit; it returns (beat_period,
  est_onset). The line goes through (est_onset, a_n) with slope beat_period / score_unit.
- **The original schedules before its phase correction.** It plays beat n + 1 at
  est_onset + beat_period, and est_onset is the prediction made before the error at beat n
  was corrected, so LSM's, LTESM's and JADAMSM's corrections reach the output one crossing
  later than in our L.
- **Units:** score_unit = P, the reference's beat period, puts the models in beats, where
  their defaults are meant (LSM's eta_t = 0.3 per beat and its 0.25-3 s per beat window);
  score_unit = 1 takes them per reference second.
- **Three workarounds, none changing a model's arithmetic:** every time is passed with
  `time_offset` (1 s) added, since the original reads an onset at 0.0 s as no onset; a
  crossing at the same instant as the previous one goes to the model's own `resync`; and a
  period that isn't finite and > 0 keeps the line's slope (logged as skipped). JADAMSM gets
  its own seeded random generators: its defaults are shared by every instance.
- **What the tests check** (`tests/core/update/accompanion/test_matches_original.py`): R and
  MA reproduce RSM and MASM; L at LSM's gains (eta_o = 0.7, eta_b = 0.3 / P) makes LSM's
  prediction, error and tempo at every crossing. All to rounding (about 1e-14 s).
