# LinkBand analysis report

- Observed session span: 795.71 seconds
- Observed session span: 13.26 minutes
- EEG samples: 15428
- PPG samples: 2812
- ACC samples: 1336
- EEG segments: 7714
- PPG segments: 1406
- ACC segments: 668

## EEG usable time

### ch1_uv
- usable_seconds: 795.3379516601562
- usable_percent_of_observed_span: 99.95373127982984
- usable_samples: 15424
- total_samples: 15428
### ch2_uv
- usable_seconds: 795.0938110351562
- usable_percent_of_observed_span: 99.92304901906911
- usable_samples: 15420
- total_samples: 15428
### both_channels
- usable_samples: 15420
- total_samples: 15428
- usable_percent_of_samples: 99.94814622763806

## Blink candidates

- Channel 1: 0
- Channel 2: 0
- Bilateral pairs: 0

## Timeline event counts

- connection_connected: 1
- connection_session_start: 1
- eeg_step_glitch: 6

## Interpretation limits

- This analyzer extracts signal features, not emotions.
- Two frontal EEG channels do not establish meditation depth.
- High alpha is not proof of relaxation or eyes-closed state.
- PPG-derived HRV is sensitive to motion and signal quality.
- No activity labels are inferred from the planned protocol.