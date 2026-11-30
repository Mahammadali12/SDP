# Eyes State Analyzer

An independent Python CLI application for exploratory analysis of Link Band 2.0 sessions.

## What it does

- Reads `eeg.csv`, `acc.csv`, and `session.json` from a recorded session directory.
- Estimates sample times from packet host timestamps and positions.
- Rejects windows crossing large packet gaps and flags saturated / flat EEG windows.
- Computes rolling EEG alpha (8–13 Hz), beta (13–30 Hz), relative alpha and beta/alpha features.
- Uses a two-component Gaussian mixture on log relative-alpha power to produce *candidate* high-alpha and low-alpha intervals.
- Compares alpha features across lower- and higher-motion windows as a basic H5 robustness diagnostic.
- Writes a machine-readable report and CSV outputs.

## Install

Python 3.10+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python eyes_state_analyzer.py /path/to/sessions/sub02_eyes
```

Optional output directory:

```bash
python eyes_state_analyzer.py /path/to/sessions/sub02_eyes --out ./results/sub02_eyes
```

## Outputs

- `candidate_events.csv` — merged candidate likely-eyes-open / likely-eyes-closed intervals.
- `window_features.csv` — one row per 4-second window, advanced by 1 second.
- `analysis_report.json` — model diagnostics, hypothesis checks and recording warnings.

## Important scientific limitations

This is an exploratory detector, not a validated eyes-state classifier.

1. The Link Band has two prefrontal channels. The classic eyes-closed alpha increase is strongest over posterior/occipital regions; it may be weak or absent here.
2. No ground-truth activity markers are present in the session files. An unsupervised two-cluster model cannot prove which cluster is eyes closed.
3. The code labels the higher-alpha cluster "likely eyes closed" only as a testable interpretation.
4. Host packet timestamps plus `pos_in_packet` provide approximate sample timing. Packet gaps are excluded; exact within-packet timing is not guaranteed by the capture format.
5. Motion and poor electrode contact can contaminate EEG. The accelerometer comparison is only a first-pass diagnostic.
6. H1 and H2 are inverse formulations of the same contrast; their evidence is not independent.
7. A recording with extensive saturation, lead-off, disconnections or too few valid windows may produce inconclusive results.

For proper validation, record a new calibration session with explicit, time-stamped markers (eyes open / eyes closed), ideally repeated several times in randomized order. Use those labels to calculate sensitivity, specificity, balanced accuracy and transition timing on held-out trials.
