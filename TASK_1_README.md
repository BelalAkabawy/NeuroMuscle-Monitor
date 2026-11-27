# Task 1 — Mathematical muscle model and synthetic EMG

## Goal
Represent stress-related muscle tension and fatigue numerically, then generate artificial surface EMG (sEMG) signals. The upper trapezius is a conceptual reference, not a measured subject. Stress is an input, not something detected by this system.

## Files and functions
| File | Purpose |
|---|---|
| `muscle_model.py` | `update_muscle_state(fatigue, load, contraction, therapy_effect, dt, stress=0.7)` advances fatigue; `label_state(f)` generates ground truth. |
| `emg_generator.py` | `generate_emg(fatigue, load, duration, fs, rng)` generates a synthetic signal segment. |
| `Muscle_Model.ipynb`, `EMG_Simulation.ipynb` | Educational entry points. |
| `pipeline.py` | `generate_dataset()` creates the offline training dataset; `experiments()` creates the original plots. |

## Mathematical model
Let S be simulated stress (0–1), L secondary load (0, 11, 18 or 25 kg), C the simulated contraction flag, F fatigue (0–1), and E the assumed intervention effect.

```text
T = clip(0.85*S + 0.15*(L/25)*C, 0, 1)
a = 0.045*T
b = 0.035*(1-T)*(1+E)
dF/dt = a*(1-F) - b*F
F_next = clip(F + 0.25*(a*(1-F)-b*F), 0, 1)
```

The first term accumulates fatigue; the second removes it. The weights make stress the primary driver by design. Recovery starts after 80 simulated seconds, with S=0.05 and L=0. The offline sessions include another 80 seconds of recovery. The nonzero residual stress permits a nonzero equilibrium fatigue. All constants and thresholds are illustrative, not fitted to human data.

| Label | Synthetic ground truth |
|---|---|
| 0 — Normal | F < 0.30 |
| 1 — Moderate | 0.30 ≤ F < 0.60 |
| 2 — High | F ≥ 0.60 |

## EMG generation
1. Generate Gaussian noise and bandpass-filter it around a fatigue-dependent center `145 - 75*F` Hz (lower edge center−45, upper edge center+65, limited to 25–380 Hz).
2. Normalize the segment by its standard deviation.
3. Scale its amplitude by `0.35 + 0.65*F + 0.03*L/25`.
4. Add Gaussian noise (standard deviation 0.08) and a 50 Hz sinusoid (amplitude 0.12).
5. Apply session gain in the caller.

Thus higher simulated fatigue increases amplitude and shifts spectral content downward by construction. Amplitudes are arbitrary units. Each 0.25 s segment has 200 samples at 800 Hz. Filter states and sinusoid time restart each segment, which can introduce boundary artifacts.

## Dataset
30 synthetic sessions, 160 s each, 128,000 samples per session, 3,840,000 total samples. The generator varies load, stress (nominal 0.35, 0.65, 0.95 plus random variation), initial fatigue (0–0.12) and gain (0.8–1.2). Dataset seed: 2026. No intervention is applied during offline data generation.

`data/raw_emg.csv.gz`: session_id, time, emg, load, stress, fatigue_level, label. The stress column is an extra simulation field. Pandas can open gzip CSV directly.

## How to explain the plots
- `plots/load.png`: shows modeled fatigue under different secondary loads with high stress. Load differences are a consequence of the equation, not measured lifting results.
- `plots/emg.png`: original example signals and spectra for fatigue values 0.1, 0.45, 0.85. These illustrate the generator assumptions.

## Handoff to Task 2
Use the saved raw dataset for offline filtering and feature extraction. For online simulation, pass segments from `generate_emg()` to the rolling buffer in `controller.py`. Do not give ground-truth fatigue or labels to the classifier as features.
