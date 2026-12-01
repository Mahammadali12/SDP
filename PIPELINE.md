# Pipeline: how a recording is captured, and how it is analysed

Two halves, two dirs, one job each.

- `linkband_capture/` — gets bytes off the band and onto disk. Never interprets them.
- `sessions/sub03-final-test/test/linkband_feature_analyzer_claude.py` — reads the CSVs back
  and produces candidate events and features. Never talks to the device.

---

# Part 1 — Capture (`linkband_capture/`)

## The flow, in one picture

```
band ──BLE notification──> transport.py ──(stream, bytes, host ns)──> record.py
                                                                       │
                                    ┌──────────────────────────────────┤
                                    │                                  │
                              proto.py                        writer.py
                       bytes → numbers (or reject)     3 CSVs + events.jsonl
                                                       + session.json, fsync 2 s
                                                                       │
                                                                  report.py
                                                          audit the session afterwards
```

## The six modules, in the order data hits them

| # | file | job | key detail |
|---|---|---|---|
| 1 | `__main__.py` → `cli.py` | three verbs: `scan`, `record`, `report` | no subcommand arguments beyond those three |
| 2 | `transport.py` | connect over BLE, subscribe to the 3 characteristics | the callback stamps every notification with `time.monotonic_ns()`; that is the only clock used for alignment |
| 3 | `proto.py` | bytes → sample dicts | 4-byte packet timestamp, then fixed-size frames: EEG 7 B (lead-off + two signed 24-bit), PPG 6 B (two unsigned 24-bit), ACC 6 B (three int16). A payload whose length is not a whole number of frames raises `ProtoError` and is **dropped, not decoded around** |
| 4 | `record.py` | the recording loop | one queue between BLE callbacks and the writer (the loop never filters, only dispatches), 1 Hz status line on stderr, stall detection after 5 s, reconnect with 1→10 s backoff, fsync every 2 s, Ctrl-C / `--duration` to stop |
| 5 | `writer.py` | append-only output | three CSVs written row by row, `events.jsonl` flushed per event, `session.json` rewritten at close |
| 6 | `report.py` | audit after the fact | counts packets (not rows) to measure gaps, loss over active time, and prints a PASS/FAIL verdict |

## What the capture side deliberately refuses to do

No filtering, no interpolation, no resampling, no outlier removal, no unit conversion for
PPG/ACC, no artifact rejection, no database. It is a recorder with a receipt.

That is the point: every cleaning decision lives downstream, where you can change it,
re-run it, and argue about it. The raw file stays the ground truth.

## What it writes

| file | one row per | columns that matter |
|---|---|---|
| `eeg.csv` | sample | `dev_ts_raw`, `host_monotonic_ns`, `packet_index`, `pos_in_packet`, `ch1_raw`, `ch2_raw`, `ch1_uv`, `ch2_uv`, `leadoff_ch*` |
| `ppg.csv` | sample | `red_raw`, `ir_raw` (no documented unit) |
| `acc.csv` | sample | `x_raw`, `y_raw`, `z_raw` (no documented unit) |
| `events.jsonl` | event | `connected`, `disconnected`, `reconnected`, `stream_stalled`, `proto_error`, `disk_error`, `marker` |
| `session.json` | session | nominal rates, sample counts, every disconnect, observed payload lengths |

Two facts about those columns that change how you read everything downstream:

1. **Every sample in one notification shares one `host_monotonic_ns`.** The device did not
   say when each sample happened. Within a packet, order is real; time is not.
2. **`dev_ts_raw` is a 32-bit counter at 32 768 Hz** — it wraps every 36.4 hours, its epoch
   is unknown, it goes backwards across a reconnect (measured: −218 s in `sub02`), and for
   PPG it is garbage. It is recorded for diagnosis and never used for alignment.

## The audit (`report`) in one paragraph

It rebuilds the packet boundaries from `packet_index`, measures inter-arrival time between
notifications rather than between rows, and calls anything longer than 3 × the nominal
packet period a gap. Loss is samples ÷ (active seconds × nominal rate). "Active" removes
logged disconnect windows. Then it checks monotonicity of the device clock, its drift
against the host clock, value ranges, how many samples sit exactly on the max/min, and a
glitch count (single-sample step > 100 × the channel's median step). Verdict rules are four:
no disconnects in ≥600 s runs, < 1 % loss per stream, device clock monotonic, and each
stream alive within 5 s of the end. Exit code 0 = PASS.

---

# Part 2 — Analysis

## Which file, and why this one

There is more than one analyser in the repo. This document explains:

> **`sessions/sub03-final-test/test/linkband_feature_analyzer_claude.py`** — 1509 lines.

It is the **only one that produced the current results** (`results/sub03-final-test-v2/`):
it is the only file in the repo that writes `pulse_windows.csv`, `respiration.csv`,
`summary.md` and `usable_both_pct_of_session`. The other two do not:

| file | why not the one |
|---|---|
| `sessions/sub03-final-test/test/linkband_feature_analyzer.py` (1227 lines) | earlier version, EEG + ACC only, **no PPG or respiration at all** |
| `eyes_state_analyzer/eyes_state_analyzer.py` + `_deepseek.py` | a different design (unsupervised 2-component Gaussian mixture on relative alpha); superseded, and its output dir is stale |

Both facts worth saying out loud: it is not a package, it has no tests, and it lives in a
*session* directory rather than in the repo root. That is a packaging problem, not an
algorithm problem, but it should be fixed before the pilot.

## Run it

```sh
.venv-lb/bin/python sessions/sub03-final-test/test/linkband_feature_analyzer_claude.py \
    sessions/sub03-final-test --out results/sub03-final-test-v2
```

Optional: `--labels labels.csv` (columns `start_s,end_s,label[,count]`) turns on the
validation section. Without it, the tool prints "validation unavailable" — which is the
current state of every session we have.

## What it does, step by step

### Step 0 — load
Reads `session.json`, `events.jsonl` and the three CSVs. Nothing is assumed about which
streams exist; a missing stream becomes an empty result, not a crash.

### Step 1 — rebuild a real timeline (`stream_timeline`)
The hardest part, because of the capture facts above.

- A "packet" is a **contiguous run of rows with the same `packet_index`**, not a group by
  `packet_index`. After a reconnect the index restarts and would otherwise merge two
  different packets.
- Device ticks are unwrapped once for a genuine 32-bit wrap, then divided by 32 768 → seconds.
- A **constant offset per segment** maps device seconds onto host seconds. Constant, because
  the device and host clocks drift by ~120 ppm — 0.1 s over 15 minutes — which is irrelevant
  inside one segment but fatal across the whole session.
- Each sample gets `t = packet_time + pos_in_packet × sample_period`, where `sample_period` is
  the median packet spacing divided by samples per packet, keeping only spacings within
  0.5–1.5 × nominal. That is how it recovers the real rate (EEG 249.83 Hz, PPG 49.65 Hz,
  **ACC 25.23 Hz, not the vendor's 30**).
- The stream is cut into separate segments wherever the device clock, the host clock, or a
  gap disagree by more than 3 s. Detectors never bridge a cut.

### Step 2 — put EEG on a regular grid (`prep_eeg`)
Per segment, per channel, samples are placed on an exact 250 Hz grid:

- A grid point is **repaired by interpolation** if a real sample is within 20 ms; otherwise it
  is marked as a gap and stays unfilled.
- Each sample is given a **reason code**: rail (|raw| ≥ 8 388 000), flat (0.5 s of identical
  values), glitch (single step > 8000 µV, widened by 300 ms), lead-off, gap, non-finite.
- Then three filters, all zero-phase Butterworth:

| filter | band | used for |
|---|---|---|
| main | 1–40 Hz | spectra, alpha |
| slow | 0.5–8 Hz | blink detection |
| EMG | 30–90 Hz | muscle detection |

### Step 3 — account for what is usable
At 10 Hz resolution it accumulates per channel: which samples are good. That produces the
numbers quoted in the summary — `usable both 84.6 % of the session`, and the reason
`sub02` scores **0.0 %** (11.8 % / 27.4 % of its samples sit on the ADC rail).

### Step 4 — EEG features (`eeg_windows`)
4-second windows every 2 seconds, each one requiring every sample in the window to be good
and the 1–40 Hz standard deviation under 60 µV. Welch (2 s segments, 50 % overlap) gives:

| feature | how |
|---|---|
| delta/theta/alpha/beta | band power ÷ 1–40 Hz total |
| `alpha_db` | alpha power vs a 1/f line fitted to log power outside 8–12 Hz — the "is alpha standing above the background" number |
| `alpha_peak_hz` | strongest bin in 8–12 Hz |
| `slope` | the 1/f exponent |

One honest note: the design document says "specparam 1/f removal". This is a two-line
log-log polynomial fit, not specparam. Simpler, faster, and defensible — but it is not the
method we told the supervisor we would use.

### Step 5 — blinks (`detect_blinks`)
Combines channels into one trace (both agree in sign → the smaller magnitude; only one valid
→ scaled down by 1.5), then `find_peaks` on both polarities with prominence above
**max(70 µV, 6 × robust SD)**, width 40–600 ms, and de-duplicates peaks closer than 0.3 s.
Output: time, amplitude, width, sign, which channels saw it.

### Step 6 — muscle bursts (`detect_muscle`)
30–90 Hz RMS in 0.5 s windows, compared against its own 60-second rolling median. A burst
is flagged when the value exceeds **max(4 × baseline, baseline + 2 µV)** for at least 1 s,
with gaps shorter than 1 s bridged. It reports which channel crossed and by what factor.

### Step 7 — movement (`detect_acc`)
Removes a 2-second rolling median (the slow gravity/pose component) and looks at the
leftover deviation. An event starts when any axis deviates by **≥ 768 raw counts**, then is
classified by peak deviation ÷ median |vector|:

| class | rule |
|---|---|
| `small_movement` | < 0.25 g-fraction |
| `large_movement` | ≥ 0.25 |
| `band_handling` | ≥ 1.0 **and** ≥ 3 s |

It also estimates tilt (angle to the pre-event baseline) and clusters events into "gesture
groups" by peak direction (cosine ≥ 0.85). These are descriptive labels, not recognised
gestures.

### Step 8 — pulse and respiration (`analyze_ppg`)
Band-pass 0.7–3.5 Hz on the IR channel, detect peaks on **whichever polarity produces more
peaks** (the sensor's sign is undocumented), refine each peak to sub-sample precision, then
reject implausible intervals: outside 0.4–1.6 s, or more than 25 % away from the 5-beat
rolling median. From the surviving beats:

- 10-second windows → heart rate (median **67.4 bpm** on `sub03`)
- 60-second windows → Welch on the beat-to-beat interval series, 0.04–0.4 Hz → respiration
  rate (median **8.1 breaths/min**), with `paced_like` when the peak sits in 0.07–0.13 Hz
  and holds ≥ 35 % of the power

### Step 9 — eye-state candidates (`eye_windows`)
15-second windows every 5 seconds, and it **abstains by default**:

```
unknown        if < 80 % of the window is usable, or movement, or muscle is present
open_likely    if ≥ 1 blink in the window
closed_likely  otherwise
```

Consecutive same-state windows are merged into intervals of at least 20 s, each reported
with its blink rate and median alpha. `closed_likely` means *no blinks*, not *eyes verified
closed* — a fixed stare produces the same signature. That is why the label says "likely".

### Step 10 — connection, labels, outputs
Connection events are turned into a disconnect list with real downtime, which is compared
against the recorder's own logged downtime field — the analyzer reports both, since they can
disagree. If `--labels` is given, it computes window-level accuracy, a majority-class
baseline, a confusion matrix, and an AUC for "alpha higher when closed" — the only code path
in the repo that measures correctness.

## Outputs

| file | content |
|---|---|
| `summary.md` | the human-readable version, with all caveats |
| `report.json` | the same, machine-readable |
| `timeline.csv` | every event on one clock: disconnects, unusable EEG, blinks, muscle, movement, eye intervals, markers |
| `windows_eeg.csv` | per 4 s window: band powers, alpha dB, slope, clean flags |
| `windows_eye.csv` | per 15 s window: usable fraction, blinks, motion, muscle, guess |
| `pulse.csv`, `pulse_windows.csv`, `respiration.csv`, `ppg_ac.csv` | beats, heart rate, IBI variability + respiration, raw AC envelope |
| `overview.png` | one figure: EEG with flags, blinks, ACC, pulse |

## Limits of this file, stated plainly

1. **Nothing here is a classifier.** No model, no probability, no trained weights. Every
   output is a threshold crossing, i.e. a candidate.
2. **Every threshold is a hand-picked default** (70 µV blinks, 768 counts ACC, 4–90 Hz
   muscle). None has been tuned against labelled data, because there is none.
3. **Overlapping windows.** 4 s windows every 2 s are not independent samples; any statistic
   over `windows_eeg.csv` must account for that, or it will be over-confident by roughly 2×.
4. **`accuracy` from `--labels` is window-level, not subject-level.** Reporting it as a
   performance number without the per-subject split would be exactly the leakage the
   supervisor warned about.
5. **PPG is exploratory.** At 50 Hz, IBI resolution is ~20 ms; RMSSD and SDNN from this
   file are coarse estimates, not HRV.
6. **The two substeps that assume the most**: the ACC gesture groups (a cosine-similarity
   cluster with an arbitrary 0.85 cut) and the "paced_like" respiration flag (a power
   fraction on a 60-beat window). Both are descriptive only.
7. **No tests.** Not one. The only tested code in this repo is the byte decoder.

## Where the value actually is

Steps 1–3. Rebuilding a usable timeline from packets that arrive with one timestamp each,
across reconnects, a wrapping counter and a 25 Hz accelerometer that the vendor calls 30 Hz,
is the part that took the work and the part every downstream number depends on. Steps 4–9
are textbook signal processing with thresholds that still need calibrating.
