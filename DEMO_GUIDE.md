# Demo and discussion guide

## Before presenting
Upload the documented ZIP to a new Colab notebook. Use the supplied trained model. Run these cells separately (adjust the upload filename if needed):
```python
!unzip -o /content/NeuroMuscle_Submission_Documented.zip -d /content
%cd /content/stress_emg
!pip install -r requirements.txt
```
```python
%run dashboard.py
```
Restart the runtime if package installation requires it, then return to the project directory. Open the generated Gradio URL. It is public and temporary; do not enter personal or medical data. Do not rerun `pipeline.py` for the presentation because it retrains and overwrites baseline outputs. The cleaned archive has not been rerun end to end.

## Suggested presentation split (three members)
1. Task 1: introduce the problem, stress-driven fatigue model and synthetic EMG. Explain why the sensor is replaced by simulation.
2. Task 2: explain notch/bandpass filters, rolling windows, four features and the hypothetical frequency response.
3. Task 3: explain session-grouped training, controller feedback, adaptive rule and dashboard. Present the quantitative results and limitations together.

## Live demo sequence
- Open Live Monitoring. Run recovery mode with Adaptive controller, stress 0.9, load 0, virtual frequency 100, assumed effectiveness 0.7 and recovery duration 80 s. These are numerical inputs only. Observe the stress phase, then the recovery phase.
- Explain the green modeled fatigue, dashed orange natural baseline, purple predicted severity, and separate on/off activity trace. The purple score is not ground truth.
- In the archived seed-42 demo, activation was at 80.75 s, stop at 103.00 s, duration 22.25 s, final modeled fatigue around 0.077, and stop reason Recovery detected. The dashboard screenshot shows these values. Recovery threshold crossing at 17.75 s after stress is a different metric from controller stop time.
- Show raw/filtered EMG, PSD and feature progression. RMS/MAV rise and MNF/MDF fall during modeled fatigue, with opposite trends during recovery.
- Open Machine Learning: 90.09% independent synthetic test accuracy and 94.03% High recall. Show confusion matrix and feature importance.
- Open Research Experiments: compare natural/stress/recovery, response sweep and 120-run robustness results. Use `RESULTS.md` for the exact summary and caveats.
- Show About & Limitations. Explain CSV export and temporary hosting. Verify download, Stop and Reset before the actual presentation; their full behavior was not independently verified in the cleaned archive.

## Questions you may be asked
**Why psychological stress?** It can be associated with increased muscle activity; our stress-to-fatigue equation is an illustrative assumption, not a validated human relationship.

**Why Random Forest?** It is a practical nonlinear classifier for a small tabular feature set. We did not compare competing algorithms, so we cannot claim it is optimal.

**Why divide by session?** Overlapping windows from the same session are correlated. Keeping whole sessions apart avoids that specific leakage mechanism.

**Why 800 Hz?** The Nyquist limit is 400 Hz, above the chosen 380 Hz bandpass edge. This is a design specification.

**Why 100 Hz?** The Gaussian response was centered there by assumption; the sweep checks the model, not a biological optimum.

**What makes the loop closed?** The controller changes the modeled state through E, new EMG is generated from that state, and new ML predictions drive subsequent decisions.

**What makes it adaptive?** It monitors the trend of a probability-based severity score and can stop early for insufficient progress. It does not train online or identify the cause of poor recovery.

**Did it work?** The demonstrated simulation ran to completion and the saved tests support a software proof of concept. No clinical efficacy, human accuracy or physical device safety has been established.

**What comes next?** Supervised experimental validation, independent subjects, calibrated measurements and ethics review would be needed before real-world medical claims.
