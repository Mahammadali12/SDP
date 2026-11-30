# Link Band report: sub03-final-test

- Observed span: 795.77 seconds
- EEG: 192875 samples at 249.83 Hz
- PPG: 39396 samples at 49.65 Hz
- ACC: 20070 samples at 25.23 Hz

## Usable EEG time
- ch1: 769.15s / 795.77s (96.7%), n=192120/192875
- ch2: 764.88s / 795.77s (96.1%), n=191055/192875
- both: 764.28s / 795.77s (96.0%), n=190904/192875

## Detectors
- Bilateral blink candidates: n=1
- ACC movement intervals: n=48
- Muscle bursts: n=85

## Validation
Unavailable: no usable labels supplied.

## Interpretation limitations
- Eye-state outputs are threshold-based signal estimates.
- Unknown is returned when quality fails or channel evidence disagrees.
- Detected events are signal candidates, not confirmed physical actions.
- PPG is time-aligned but no heart-rate/HRV detector is implemented.
- ACC events do not by themselves prove band removal or replacement.
