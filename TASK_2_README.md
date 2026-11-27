# Task 2 — Signal processing, features and virtual intervention

## Goal
Convert noisy synthetic EMG into useful numerical features and define an explicitly hypothetical frequency-response input to the muscle model.

## Files
- `signal_processing.py`: `filter_emg(signal, fs)`.
- `feature_extraction.py`: `extract_features(signal, fs)` and `FEATURES`.
- `therapy_model.py`: `calculate_therapy_effect(frequency, effectiveness, therapy_status)` and `virtual_sound()`.
- `Signal_Processing.ipynb`, `Feature_Extraction.ipynb`, `Virtual_Therapy.ipynb`: educational notebooks.
- `pipeline.py`: `process(df)` generates offline filtered samples and feature rows.

## Filtering and windows
The notch uses `iirnotch(50, 30, fs)` (50 Hz, Q=30) followed by `lfilter`. A Butterworth bandpass uses `butter(4,[25,380], ..., output='sos')` and `sosfilt`. This is a fourth-order Butterworth prototype (eighth-order bandpass overall). The Nyquist frequency is 400 Hz at 800 Hz sampling. The filtering is causal within each window, not zero-phase.

A one-second window contains 800 samples. It advances by 200 samples (0.25 s), leaving 75% overlap. Each complete 160 s session yields 637 windows. For features, the code filters each trailing window separately. The exported filtered trace concatenates the last 200 samples from each filtered segment/window, so it is not a single continuous filter-state pass. Filter resets are a limitation.

## Features
For filtered samples x[n] and Welch PSD bins p[k] at frequency f[k]:

| Feature | Calculation | Interpretation in this model |
|---|---|---|
| RMS | sqrt(mean(x²)) | Signal magnitude; increases with modeled fatigue |
| MAV | mean(abs(x)) | Average absolute amplitude |
| MNF | sum(f*p)/sum(p) | Power-weighted mean frequency |
| MDF | frequency at half cumulative PSD | Median spectral frequency |

Welch uses up to 400 samples per segment. MDF is interpolated using cumulative PSD bins. RMS/MAV have arbitrary amplitude units; MNF/MDF are in Hz. These trends are built into the generator and are not unique biomarkers of psychological stress.

`data/filtered_emg.csv.gz` preserves the raw schema with filtered emg values. `data/features.csv` contains session_id, time, rms, mav, mnf, mdf, load, label. The label is taken from the last sample of each window. Only the four EMG features enter the classifier.

## Hypothetical frequency response
```text
E = clip(A,-0.9,1) * exp(-0.5*((f-100)/45)^2)  if active
E = 0                                            otherwise
```
A is assumed numerical effectiveness; f is a virtual frequency in Hz. The peak at 100 Hz and width 45 Hz were chosen by design, not estimated from measurements. E multiplies the natural recovery coefficient through `(1+E)` in Task 1. Positive E speeds modeled recovery, zero leaves it unchanged, negative slows it. The `virtual_sound()` helper returns a numerical sine wave; the integrated controller uses E, not the waveform, and no sound is played.

## Scientific context
The existing main README lists literature on stress-related trapezius activity and mechanical vibration/DOMS. Mechanical vibration and airborne sound are distinct, and evidence about exercise soreness cannot validate this stress-fatigue model or its response curve. No physical exposure or clinical protocol is provided.

## Outputs and interpretation
`therapy_scenarios.csv` compares negative, zero and positive assumptions. `frequency_results.csv` and `plots/frequency_response.png`, `plots/frequency_recovery.png` show the 13-frequency sweep. A lower recovery time near 100 Hz follows from the predefined response, not discovery of a therapeutic frequency. See `RESULTS.md` for actual values.
