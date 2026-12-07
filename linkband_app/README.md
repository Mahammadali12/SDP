# linkband_app: live dashboard (seminar demo)

A small local web app on top of `linkband_capture`. It streams from the band
(or replays a recorded session), and shows in the browser:

- live signals: EEG ch1/ch2 (1–40 Hz for display), PPG infrared, accelerometer
- a table of band powers (delta, theta, alpha, beta, gamma) per channel,
  absolute (µV²) and relative (% of 1–45 Hz)
- six indices from published formulas for the four states (calm, focus,
  stress, cognitive load), each with its source
- a recording mode with condition markers, and a table comparing recordings

It is a demo built in a few days, not a validated method. No signal-quality
work was done on purpose.

## Run

From the repo root, with the same venv as the capture tool:

```sh
uv pip install --python .venv-lb/bin/python -r requirements.txt   # adds fastapi + uvicorn
.venv-lb/bin/python -m linkband_app                                # http://127.0.0.1:8000
```

(or `python -m venv .venv && .venv/bin/pip install -r requirements.txt`.)

Open http://127.0.0.1:8000 and pick a source in the top bar:

| source | what it does |
|---|---|
| Replay a recorded session | plays `sessions/*/` or `recordings/*/` back at the original packet timing (1x, 2x, 5x), looping. No band needed. `sub03-final-test` is the clean one; `sub02_test` is the contact-failure session |
| Live band (Bluetooth) | type the name or address from `python -m linkband_capture scan` (e.g. `LXB-02630008`), then Start. Reconnects on its own. Close the vendor dashboard first |
| Mock band | the capture tool's synthetic band, for checking the app without hardware |

## Testing a team member

1. Put the band on, Start the live source, and wait until the EEG traces settle.
2. Optional: press **Baseline 30 s** (or 60 s) while the person sits still with
   eyes open. A progress bar counts down; it needs a running stream (it is real
   time, so a 5x replay still takes 30 s). After that each card shows the change
   from that person's own baseline, in baseline standard deviations.
3. Type the subject and press **Start recording**.
4. Press a marker button at the start of each block. Suggested protocol:
   1 min eyes open, 1 min eyes closed, 1 min mental arithmetic (count back from
   1000 by 7), 1 min relaxed breathing.
5. **Stop recording**. The session appears in **Compare recordings** with the
   mean of each index per block.

Each recording goes to `recordings/<name>/`:

- `eeg.csv`, `ppg.csv`, `acc.csv`, `events.jsonl`, `session.json` in the
  capture tool's exact raw format, so `python -m linkband_capture report
  recordings/<name>` and the replay mode both work on it. Markers are
  `marker` rows in `events.jsonl`.
- `features.csv`: one row per second: segment label, band powers per channel,
  all indices.
- `summary.json`: mean, SD and count of each index per marked block and overall.

To compare across the team, copy each other's `recordings/<name>/` folders into
your `recordings/` and press Refresh. Compare the **direction of change between
blocks** (does relative alpha go up with eyes closed for everyone? does theta/alpha
go up during arithmetic?) rather than raw values between people.

## The indices

Computed every second on the last analysis window (2, 4 or 8 s; default 4 s)
with Welch's method (2 s Hann segments, 50 % overlap, linear detrend).
ch1 is treated as left (Fp1) and ch2 as right (Fp2), as in the SDK docs; this
mapping has not been checked on our band.

| state | index | formula | source |
|---|---|---|---|
| Calm / relaxation | relative alpha | α / total(1–45 Hz), mean of channels | Klimesch W. (1999). EEG alpha and theta oscillations reflect cognitive and memory performance. *Brain Research Reviews* 29(2-3):169–195 |
| Focus / engagement | Engagement Index | β / (α + θ) | Pope A.T., Bogart E.H., Bartolome D.S. (1995). Biocybernetic system evaluates indices of operator engagement in automated task. *Biological Psychology* 40(1-2):187–195 |
| Stress | frontal alpha asymmetry | FAA = ln α(right) − ln α(left) | Coan J.A., Allen J.J.B. (2004). Frontal EEG asymmetry as a moderator and mediator of emotion. *Biological Psychology* 67(1-2):7–50 |
| Stress | beta/alpha ratio | β / α | Katmah R. et al. (2021). A review on mental stress assessment methods using EEG signals. *Sensors* 21(15):5043 |
| Cognitive load | theta/alpha ratio | θ / α | Holm A. et al. (2009). Estimating brain load from the EEG. *TheScientificWorldJOURNAL* 9:639–651 |
| Cognitive load | frontal theta | θ / total(1–45 Hz), mean of channels | Gevins A., Smith M.E., McEvoy L., Yu D. (1997). High-resolution EEG mapping of cortical activation related to working memory. *Cerebral Cortex* 7(4):374–385 |

The pulse estimate under the PPG plot is the dominant 0.7–3.5 Hz frequency of
the last 10 s. It is exploratory. No HRV is computed: 50 Hz PPG is too coarse.

Caveats to say out loud at the seminar:

- The band only has two forehead electrodes. Most of these formulas were
  published with more, or other, sites (Pope used Cz/Pz/P3/P4; Holm used Fz/Pz).
- Delta and theta at Fp1/Fp2 are dominated by blinks and eye movement. In
  `sub03-final-test`, delta is ~85–90 % of total power, so relative alpha
  and frontal theta are small numbers and move with eye activity.
- Nothing here has been checked against labelled data. These are per-person
  relative numbers, not states, scores or diagnoses.

## Sampling rate setting

The band streams EEG at 250 Hz, PPG at 50 Hz and ACC at ~25 Hz (measured; 30 Hz
nominal). The BLE protocol in `linkband_capture/proto.py`, taken from the vendor
SDK's `device.py`, has **no command to set the sampling rate**: the band starts
streaming when notifications are enabled, and the only writable characteristic
is an undocumented "start" write from the old vendor GUI. So the app's setting
changes the **analysis window** (2/4/8 s), not the device rate.

If the professor's SDK version (or last year's app) has a rate command, it
should be a GATT write. To add it: put the characteristic UUID and the bytes in
`proto.py`, write them in `BleTransport.connect()` in `transport.py` (next to
the existing `start_write`), and update `RATES` in `linkband_app/engine.py`.
Worth asking the professor for the exact UUID/bytes or last year's code. Whoever has the
vendor SDK checked out locally (`link_band_sdk/`, git-ignored here) can also search it:
`grep -rniE "sampl|rate|hz|write_gatt" link_band_sdk/python_core`.

## Files

```
linkband_app/
  __main__.py     python -m linkband_app [--host --port]
  server.py       FastAPI: REST controls + one WebSocket (5 updates/s)
  engine.py       sources (live/mock/replay), buffers, recording, summary
  dsp.py          band powers, the indices and their sources
  static/index.html   the whole dashboard (no build step, no CDN; works offline)
```

Simplifications: samples in the live buffer are treated as back to back at the
nominal rate (packet loss is ignored for display and features), and the device
clock is not used anywhere.
