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
  there is nothing before it to interpolate from. That time is exact for an anchor at the
  observation's r, but the soloist passed the anchors before r earlier. The tracker keeps r as
  `first_position` so that models can tell the two apart.
- **Observations with a non-finite r are skipped.** Query times must be finite (a NaN would
  disable the order check and make the next crossing time NaN) and must not decrease.

`merge_anchors(anchors, g_min)` drops anchors closer than `g_min` to the last anchor kept, so of
close anchors the earliest survives. **`g_min` defaults to 0** (no merging): a value should
come from the aligner's measured timing jitter, which we haven't measured yet.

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
- **While clipped, the requested alpha grows as a missed arrival nears**, since the output is
  still far from the target: to 1e4 and beyond on random soloists (up to 4e6 with leaps). It
  stays finite, and the clip absorbs it. A model's `tick_log["alpha"]` is this request, not
  the applied rate: clip it to [1 / alpha_max, alpha_max] before averaging or plotting it.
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
- **`Clipped` raises on a rate that isn't finite**, naming the update step, rather than
  clipping it: `min(max(nan, lo), hi)` is NaN, which would only fail later, in the harness.
- **No tempo update is skipped for jumps** (the jump flag is deferred): every crossing after
  the first updates the tempo, including two anchors crossed in one observation, where b_obs is
  that observation's slope.
- **A b_obs that isn't > 0 is never used**, guarded or not: two anchors crossed at the same
  instant (two observations at the same query time) would make b_hat 0.
- **The first gap after a mid-gap start is not measured.** When the first observation is
  already past anchor a_K, short of a_{K+1}, a_K is crossed at that observation's time q0,
  later than the soloist passed it, so the gap to a_{K+1} would be measured short: b_obs is
  too small by the fraction of the gap already played (0.1 instead of 1 when 90% of it was),
  and the output would be asked for rates over 100. That gap's b_obs is NaN and the tempo is
  left alone; the next gap is measured as usual. A first observation exactly at a_K times
  a_K exactly, and that gap is measured. This happens whenever a performance starts mid-piece
  (most of the concerto benchmark's scenarios), not when it starts before the first anchor.
  We chose this over measuring that gap from the first observed position r0,
  (s_{K+1} - q0) / (a_{K+1} - r0), which loses nothing but divides by a_{K+1} - r0: when r0 is
  just short of a_{K+1}, aligner jitter would blow b_obs up, as with tiny anchor gaps.
- **`paper_index_order`** (default False): False, the line through anchor n uses the b_obs
  measured there; True, as printed in the paper, it uses the previous b_hat.
- **Startup:** alpha = 1 / b0 before the first crossing. The line has slope b0 until R measures
  its first gap, the one ending at the second anchor at or after the soloist's first observed
  position: the second crossing when the performance starts before the first anchor. With
  `paper_index_order`, which uses each b_obs one crossing later, it is one anchor later.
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

### Relation to the original code

The ACCompanion's own implementation (CPJKU/accompanion `0b6141c`,
`accompanion/accompanist/tempo_models.py`) has R as `ReactiveSyncModel` (RSM). RSM works on
performed onsets in seconds and score onsets in beats. Fed our crossings, s_n and a_n / u with
u reference seconds per beat, its beat period is u b_hat and its predicted onset is s_n, the
point our line goes through; we checked this to 1e-14 on steady, tempo-step, sinusoidal and
jittered soloists, with u = 0.5 and 1. Our default, `paper_index_order=False`, is the
original's order, not the paper's: RSM updates its beat period and then predicts with it.

The differences:

- **A b_obs that isn't > 0 is skipped.** RSM takes absolute IOIs, so two onsets at the same
  instant set its beat period to 0, and its prediction stops moving.
- **The first gap after a mid-gap start isn't measured.** RSM fed the same crossings measures
  it, from the first observation's time. The original never has such a gap, because it only
  sees onsets the soloist plays; it is our crossings that put one there.
- **An onset at time 0 counts.** RSM checks for a previous onset with
  `if self.prev_perf_onset:`, so after an onset at time 0 the next gap isn't measured.
- **The output is steered, not rescheduled** (`TargetLine`), and the guard (`g_min`) is ours.

## The ACCompanion's MA (`accompanion/moving_average.py`)

Appendix A.2: R with the tempo smoothed, b_{n+1} = eta_MA b_n + (1 - eta_MA) tau_n.
`AccompanionMA` subclasses `AccompanionR` and overrides only its tempo update (`_tempo`):
at each crossing where R would update its tempo, b_hat <- eta b_hat + (1 - eta) b_obs, from
b_hat = b0. Everything above for R applies unchanged.

- **`eta` defaults to 0.5; the paper gives no value.** eta = 0 is R; eta = 1 keeps b0.
- **With the guard on, b_obs is clipped before averaging**, so one bad gap moves b_hat by at
  most (1 - eta) of the clipped range.
- **A skipped crossing (b_obs not > 0) leaves b_hat alone**, as in R; it is not averaged in.
- **`paper_index_order`** works as in R: True draws the line through anchor n with the
  previous b_hat, as eq. (5) does with b_n.

### Relation to the original code

The original's MA is `MovingAverageSyncModel` (MASM); its `alpha` (default 0.5) is our eta.
Fed our crossings as RSM is above, its beat period is u b_hat and its predicted onset is s_n;
we checked this to 1e-14 on the same soloists, with eta = 0.5 and 0.8. The differences are
those listed for R, except that where RSM takes a b_obs of 0 outright, MASM averages it in:
two onsets at the same instant halve its beat period at alpha = 0.5. MA skips it, as R does.
One more is MA's own: MASM's `predict_onset=True` (a testing option, off by default) advances
the prediction from the last one by the old beat period instead of restarting it at the
onset. MA has no such option.

## The ACCompanion's L (`accompanion/linear.py`)

Appendix A.3: an error-correcting model. With A_n = o_hat_n - o_n, the prediction error,
o_hat_{n+1} = o_hat_n + b_n delta_n^score - eta_o A_n, and b_{n+1} = b_n - eta_b A_n if
A_n < 0, b_n - 2 eta_b A_n otherwise. `AccompanionL` subclasses `AccompanionR` and replaces its
crossing update: at the soloist's crossing of anchor n at s_n, o_hat_n is the prediction
line's arrival at a_n, and the new prediction line passes through (o_hat_n - eta_o A_n, a_n)
with slope 1 / b_hat. The output follows it (see `schedule`). The prediction is no longer
pinned to the soloist's last crossing, as in R and MA.

- **L resyncs wherever R learns nothing** (b_obs not > 0): at the first crossing, at the
  anchors the first observation is already past, at the first anchor after a mid-gap start,
  and at two anchors crossed at the same instant. There o_hat = s, so A_pred = 0, b_hat is
  kept, and the line is redrawn through (s, a_n), as the original's `resync` does after a
  fermata. Otherwise a performance starting mid-piece would read every anchor behind the first
  observation as the soloist early, and each would cut b_hat: from 10 s into a steady soloist,
  with anchors 0.5 s apart, to 0.0002, and a requested rate of 5,300. Fed our crossings, the
  original's LSM does the same until its tempo window (0.25 to 3 s per beat) stops it.
- **The defaults are the original code's**, since the paper gives no values: its
  `LinearSyncModel` has eta_p = 0.7 and eta_t = 0.3 per beat, which every config in its
  repository uses. Here eta_o = 0.7 and eta_b = 0.3 / P, with P (`beat_period`, reference
  seconds per beat) the median gap of the anchors unless given: right when the anchors are
  the beats, so pass it when they aren't (a grid, say). eta_o = 1 with eta_b = 0 is R at a
  fixed tempo b0.
- **A tempo update outside the original's window is skipped:** b_hat is kept unless
  0.25 < b_hat P <= 3 s per beat (`tempo_window`; None for none), as in the original. Without
  it, unguarded L can drive b_hat towards 0: the review's SOA runs reached b_hat = 0.0005, and
  requested rates up to 1e17.
- **eta_o = 0 never converges**, but is accepted, since the benchmark's L sweep includes it.
  With no onset correction only the tempo corrects the error, so L keeps overshooting: on a
  steady soloist at 1.2 from b0 = 1, the error swings by up to 0.38 s forever in the default
  order (the loop is marginally stable), grows past 2 s with `paper_index_order` (unstable),
  and with eta_b = 0 as well grows without bound, by 3 s every 15 s.
- **The guard clips b_hat**, not b_obs, which L uses only to decide when to resync: with g_min
  set, b_hat is kept in [1 / alpha_max, alpha_max], and the window applies to the clipped
  value. An update to b_hat <= 0 is always skipped.
- **`schedule`**: "corrected" (default) has the output follow the prediction line, through the
  corrected point (o_hat - eta_o A, a_n), as the paper's eq. 7 does. "accompanion" follows the
  line the original app schedules from, through (o_hat, a_n) at the same slope, so each
  correction reaches the output a crossing later. The predictions, errors and tempi are the
  same. On train_tiny with the oracle aligner, at the default gains, "accompanion" puts 80.3%
  of beats more than 50 ms off, against 72.9%.
- **`paper_index_order`**: True draws the line with the previous b_hat, so it reaches a_{n+1}
  exactly at the paper's o_hat_{n+1} (eq. 7 uses b_n). False, the default, uses the updated one.
- **`crossing_log`** adds o_hat and A_pred = o_hat - s_tilde (+: the soloist early). As in R,
  `skipped` marks the crossings where b_hat wasn't updated: resyncs, and updates outside the
  window or to b_hat <= 0.

### Relation to the original code

The original's L is `LinearSyncModel` (LSM). Its eta_p is our eta_o, and its eta_t, per beat,
is our eta_b times P. Fed our crossings, L makes LSM's prediction (o_hat is its est_onset),
error (A_pred, its asynchrony) and tempo (b_hat P, its beat period) at every crossing; we
checked this to 1e-14 on the soloists we used for R and MA, with P = 0.5 and 1. L's defaults,
window and order are LSM's (the next prediction uses the updated tempo), and with
`schedule="accompanion"` its output is the one the original app schedules. The differences:

- **L resyncs wherever R learns nothing** (above). LSM, fed our crossings, learns from them:
  after a mid-piece start each anchor crossed at once cuts its tempo, until its window stops it.
- **The schedule** defaults to the paper's, not the app's (above).
- **An onset at time 0 counts**, as in R.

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
  later than in our L, unless L is given `schedule="accompanion"`.
- **Units:** score_unit = P, the reference's beat period, puts the models in beats, where
  their defaults are meant (LSM's eta_t = 0.3 per beat and its 0.25-3 s per beat window);
  score_unit = 1 takes them per reference second.
- **Three workarounds, none changing a model's arithmetic:** every time is passed with
  `time_offset` (1 s) added, since the original reads an onset at 0.0 s as no onset; a
  crossing at the same instant as the previous one goes to the model's own `resync`; and a
  period that isn't finite and > 0 keeps the line's slope (logged as skipped). JADAMSM gets
  its own seeded random generators: its defaults are shared by every instance.
- **What the tests check** (`tests/core/update/accompanion/test_matches_original.py`): R and
  MA reproduce RSM and MASM; L at its defaults, which are LSM's, makes LSM's prediction,
  error and tempo at every crossing, and with `schedule="accompanion"` its output. All to
  rounding (about 1e-14 s).
