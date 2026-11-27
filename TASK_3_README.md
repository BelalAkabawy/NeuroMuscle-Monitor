# Task 3 — Machine learning, feedback controller and dashboard

## Machine learning
`pipeline.py: train(df)` uses a Random Forest with 120 trees, min_samples_leaf=4, class_weight='balanced', random_state=12 and n_jobs=-1. `GroupShuffleSplit(test_size=.25, random_state=12)` separates whole session IDs: 22 training and 8 testing sessions, 14,014 and 5,096 windows respectively. No session overlap. The four inputs are rms, mav, mnf, mdf; no label, true fatigue, stress or load enters the classifier. Results are saved to `metrics.json`, `fatigue_model.pkl`, `classification_report.csv`, `confusion_matrix.csv` and `feature_importance.csv`. Use the included model for the demo; no retraining is necessary.

## Closed-loop operation (`controller.py`)
`simulate_steps(config)` is a generator; `run_simulation(config)` collects its rows into a DataFrame. Each step advances the fatigue model and the no-effect baseline, generates a 200-sample segment, retains the latest 800 samples, filters and extracts features, predicts class probabilities, and updates the controller. The first 0.75 s are window warm-up. The next step applies the newly selected intervention state. `therapy_active` is the new decision; `therapy_applied` describes the preceding integration interval. Use the latter for duration counts.

| Mode | Allowed virtual intervention |
|---|---|
| natural | Never |
| stress | Before 80 s |
| recovery | From 80 s onward |

Original phase-gated logic: activate after four consecutive High predictions; stop after four Normal predictions or 40 active simulated seconds, or when leaving the allowed phase. A recovery/maximum-duration stop locks activation for the run. Four predictions occur at 0.25 s intervals, with overlapping windows. The stop decision uses the predicted class, not ground truth.

Adaptive recovery logic additionally uses `predict_proba()` and the score `0.5*P(Moderate)+P(High)`. After at least 12 active seconds and 48 scores, compare the mean of the previous 24 scores with the mean of the latest 24. Stop and lock if previous minus recent is below 0.05. This is a heuristic for insufficient progress, not a causal detector of adverse effects; the score is not a calibrated physical fatigue index. The additional rule applies only in recovery mode. `adaptive=False` reproduces the phase-gated comparison controller. The standalone two-argument `update_controller()` wrapper is not the phase-aware entry point.

## Example offline test
Run from the project directory using the supplied trusted model:
```python
from controller import run_simulation
r = run_simulation(dict(stress=.9, load=0, frequency=100,
                        effectiveness=.7, recovery=80,
                        mode='recovery', adaptive=True, seed=42))
print(r.tail(1))
print(r.therapy_applied.sum() * .25)
```
All parameters refer only to numerical simulation.

## Dashboard (`dashboard.py`, `Dashboard.ipynb`)
Gradio provides the interface and Plotly renders graphs. The `start()` generator updates the interface every eight steps (about two simulated seconds) and creates a CSV at completion. It uses seed 42. The four tabs are Live Monitoring, Machine Learning, Research Experiments, and About & Limitations. The ML tab displays saved metrics (headline numbers are fixed to the archived results). The research tab loads archived experiment CSVs and plots. The controller log records phase changes, activation and stop reasons. Stop cancels the ongoing generator and Reset clears outputs; these are simulation controls, not physical safety controls. The interface runs faster than real time; its clock is simulated time.

`plots/dashboard_full.png` documents the demonstrated interface. `controller_previous.py` and `dashboard_previous.py` are historical snapshots, not the normal entry points. `Closed_Loop_Controller.ipynb` and `Model_Training.ipynb` are supporting notebooks. See the main README for Colab setup and `DEMO_GUIDE.md` for presentation steps.

## Limitations
The classifier is tested on independent synthetic sessions generated from the same equations. The adaptive rule has not been validated against humans, and the robustness experiment varies seeds at fixed stress/load/frequency. One positive-response run stopped for insufficient progress. No physical sensor or intervention is implemented.
