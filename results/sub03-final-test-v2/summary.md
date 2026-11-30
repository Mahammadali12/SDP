# Session analysis: sub03-final-test

Duration 802.2 s. Times are session seconds (m:ss), aligned to host monotonic time.

## Data quality

- **eeg**: 192875 samples, effective rate 249.832 Hz, 85 segment(s), 84 clear packet gap(s), ~1.06% estimated lost.
- **ppg**: 39396 samples, effective rate 49.648 Hz, 2 segment(s), 1 clear packet gap(s), ~0.17% estimated lost.
- **acc**: 20070 samples, effective rate 25.233 Hz, 1 segment(s), 0 clear packet gap(s), ~0.0% estimated lost.
- EEG usable: both channels 679.0 s (84.6%), ch1 85.4%, ch2 84.7% of session; 1356 grid samples interpolated across short gaps.
- WARNING: eeg: approximately 1.06% estimated packet samples missing (clear gaps only).
- WARNING: EEG microvolt conversion is copied from the vendor formula and has not been independently calibrated.

## Connection

- No disconnect events recorded.

## Blinks and eye-state candidates

- 1 blink-like events (0.1/min over estimated usable time).
- 0:50.0-1:20.0: **closed_likely** (0.0 blinks/min; alpha dB ch1 1.9, ch2 0.7).
- 3:10.0-3:35.0: **closed_likely** (0.0 blinks/min; alpha dB ch1 0.9, ch2 1.1).
- 3:45.0-5:05.0: **closed_likely** (0.0 blinks/min; alpha dB ch1 0.4, ch2 -0.6).
- 5:45.0-6:40.0: **closed_likely** (0.0 blinks/min; alpha dB ch1 0.7, ch2 1.1).
- 6:45.0-7:40.0: **closed_likely** (0.0 blinks/min; alpha dB ch1 -0.6, ch2 -2.2).
- 9:40.0-12:35.0: **closed_likely** (0.0 blinks/min; alpha dB ch1 1.4, ch2 -0.4).
- 12:45.0-13:20.0: **closed_likely** (0.0 blinks/min; alpha dB ch1 2.6, ch2 -0.4).
- `closed_likely` means a long blink-free interval; it does not prove eyes were closed. It may also represent a fixed stare.

## Muscle bursts (30-90 Hz)

- 7:43.1-7:45.6: channels 1+2
- 7:50.6-7:53.6: channels 1+2
- 8:00.6-8:03.1: channels 1+2
- 8:10.3-8:12.3: channels 1+2
- 8:19.3-8:21.8: channels 1+2

## Movements (accelerometer)

- Gravity-dominant axis `x`; movement groups: {'G1': 3, 'G2': 5, 'G3': 6, 'G4': 1}
- 0:12.8-0:12.8: small_movement G1, peak 768 counts, main axis x, tilt estimate 3 deg.
- 0:16.3-0:16.3: small_movement G2, peak 768 counts, main axis z, tilt estimate 3 deg.
- 0:34.1-0:35.0: small_movement G3, peak 1024 counts, main axis x, tilt estimate 4 deg.
- 0:45.5-0:45.5: small_movement G4, peak 768 counts, main axis y, tilt estimate 3 deg.
- 3:07.2-3:07.2: small_movement G1, peak 768 counts, main axis x, tilt estimate 5 deg.
- 5:23.8-5:23.8: small_movement G2, peak 1024 counts, main axis z, tilt estimate 4 deg.
- 6:42.8-6:42.8: small_movement G2, peak 768 counts, main axis z, tilt estimate 3 deg.
- 8:31.4-8:32.0: small_movement G3, peak 2816 counts, main axis y, tilt estimate 16 deg.
- 8:44.2-8:46.8: small_movement G3, peak 3584 counts, main axis y, tilt estimate 21 deg.
- 8:59.6-9:01.5: small_movement G3, peak 2048 counts, main axis y, tilt estimate 23 deg.
- 9:12.3-9:12.3: small_movement G2, peak 768 counts, main axis z, tilt estimate 2 deg.
- 9:15.8-9:17.5: small_movement G3, peak 2304 counts, main axis y, tilt estimate 25 deg.
- 9:30.6-9:31.6: small_movement G3, peak 1792 counts, main axis y, tilt estimate 17 deg.
- 9:35.7-9:35.7: small_movement G2, peak 768 counts, main axis z, tilt estimate 3 deg.
- 12:39.5-12:39.5: small_movement G1, peak 768 counts, main axis x, tilt estimate 2 deg.

## Pulse

- Pulse estimate: median 67.4 bpm (range 60.9-86.1); red/IR AC ratio 1.41.
- Paced-breathing-like candidate windows (0.07-0.13 Hz): 13.
- Median respiration spectral peak: 8.1 breaths/min.
- PPG is approximately 50 Hz: IBI resolution is roughly 20 ms; RMSSD/SDNN are coarse estimates. Treat pulse rate and respiration peak as exploratory.

## Caveats

- All detections are heuristic signal candidates, not validated classifiers or medical measurements.
- Blink-free intervals do not prove eye closure; open/closed candidate labels are intentionally conservative.
- EEG microvolt scale comes from the vendor conversion formula and needs calibration against a known signal.
- ACC alone cannot prove that the band was removed, replaced, or deliberately handled.
- PPG-derived IBI variability is low-resolution at approximately 50 Hz and should be treated as exploratory.
- Manually timed labels are approximate; --tol expands event matching and --margin excludes block edges.
