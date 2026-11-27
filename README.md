# Closed-loop stress-related muscle fatigue simulation

Educational proof of concept, not a medical device. Upper trapezius is the conceptual muscle. Psychological stress is the primary simulated driver; optional loads 0, 11, 18, 25 kg are abstract secondary conditions, not a lifting protocol. No sound is played. Numerical frequency and effectiveness values are arbitrary, not therapeutic recommendations.

## Colab
Upload this ZIP to Colab, extract it in `/content`, and run `cd` into `stress_emg`. Alternatively extract the ZIP in Drive and set the notebook working directory accordingly. Run `!pip install -r requirements.txt` and restart the runtime if requested. Run `%run dashboard.py` to start the browser demo using the included trained model and saved results. The dashboard uses Gradio 6 launch parameters. Only run `!python pipeline.py` if you intend to regenerate data and retrain; this overwrites some saved baseline outputs. The later comparison tables are archived results. Retrain before using a serialized model if your scikit-learn version differs. Never load untrusted pickle files. CSV data are gzip compressed for transfer and pandas reads them directly.

## Methods
Let S be simulated psychological stress in [0,1], L the secondary load, C the contraction flag. T = clip(0.85 S + 0.15 (L/25) C, 0, 1). F is a synthetic fatigue index. dF/dt = 0.045 T (1-F) - 0.035 (1-T)(1+E) F. Euler step 0.25 s with clipping. Stress declines to 0.05 after 80 s. Coefficients are illustrative, not fitted. Labels: F < .30 normal; .30 <= F < .60 moderate; otherwise high. EMG uses colored random noise, fatigue-dependent amplitude and spectral shifts, session gain and stress variations, noise and 50 Hz interference. Amplitude is arbitrary, not measured voltage. The model assumes fatigue-related spectral changes; these are not specific to psychological stress. EMG is generated in 0.25 s blocks; boundary artifacts and idealized relationships limit realism.

800 Hz sampling; notch Q=30; fourth-order Butterworth bandpass 25–380 Hz; causal filtering of each trailing 1 s window, repeated every .25 s. RMS, MAV, mean and median PSD frequency (Welch). Training uses only these four features; neither load, stress, fatigue index nor label is an input. Session-grouped holdout prevents overlapping windows of the same session crossing the train/test split. Synthetic performance is not clinical accuracy.

Virtual response E = effectiveness * exp(-0.5*((frequency-100)/45)^2) when enabled, otherwise zero. This curve is arbitrary, not evidence of a preferred frequency. A negative response slows modeled recovery. The final controller supports natural, stress and recovery modes. In an allowed phase it activates after four consecutive high predictions; stops after four normal predictions or 40 simulated seconds and locks for the run. Adaptive recovery mode additionally compares two six-second means of the uncalibrated severity score (0.5 P(moderate) + P(high)) after at least 12 active seconds; it stops if improvement is below 0.05. Phase gating is based on simulated time. The first 0.75 seconds are window warm-up. Dashboard runs faster than real time. Natural comparison uses identical stress/load inputs without hypothetical intervention. No human exposure or treatment guidance.

## Literature and limits
- Psychological stress and trapezius EMG: https://pubmed.ncbi.nlm.nih.gov/16250795/ — supports association with muscle tension, not a validated fatigue equation.
- Workplace stressors and muscle activity, systematic review: https://pmc.ncbi.nlm.nih.gov/articles/PMC3828497/ — supports relevance of neck/shoulder muscle activity.
- Acute psychosocial stress and cervical muscle activity: https://pubmed.ncbi.nlm.nih.gov/23800438/ — upper trapezius activity increased with stress.
- Vibration and delayed-onset muscle soreness: https://pmc.ncbi.nlm.nih.gov/articles/PMC6384495/ — mechanical vibration and exercise soreness are distinct from airborne sound and psychological stress. Does not validate the hypothetical frequency response.
- Physical therapy interventions for DOMS: https://pubmed.ncbi.nlm.nih.gov/34365084/ — low-quality evidence for some interventions, not proof of sound therapy.

Future work requires appropriately supervised experimental validation, artifact handling, calibrated signals, independent subjects, and ethics review before clinical claims. No physical therapy or sensor integration is implemented.

## Final results and provenance
The supplied model records scikit-learn 1.6.1; other exact Colab dependency versions were not captured. The requirements file pins that known version and selects Gradio 6; it is not a full environment lock. The final report documents the original phase-gated controller (adaptive=False), adaptive controller, 13-frequency sweep and 120-run robustness experiment. Historical pipeline plots/data may predate the final controller; use the named comparison CSVs for final quantitative results. controller_previous.py and dashboard_previous.py are historical source snapshots. The standalone update_controller wrapper is not the phase-aware integration entry point; use run_simulation or simulate_steps. The dashboard was demonstrated in Colab, but this cleaned archive has not been end-to-end rerun. Public Gradio links are temporary.


## Team documentation — recommended reading order

- [Task 1: Muscle model and EMG](TASK_1_README.md)
- [Task 2: Processing, features and hypothetical intervention](TASK_2_README.md)
- [Task 3: ML, controller and dashboard](TASK_3_README.md)
- [Results and figure guide](RESULTS.md)
- [Demo and discussion guide](DEMO_GUIDE.md)

The documentation explains the supplied implementation and archived results. It does not modify the model, report, code or experiment outputs.
