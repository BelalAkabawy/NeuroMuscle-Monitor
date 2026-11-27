# Results — archived simulation experiments

All values below come from saved project results. They are not clinical outcomes. Recovery time means simulated seconds after the 80 s stress phase until F first reaches 0.30 or lower. The threshold is arbitrary. Activation duration counts applied 0.25 s intervals.

## Independent synthetic ML test
Accuracy 90.09%; macro F1 89.85%; weighted F1 90.18%; 8 held-out sessions and 5,096 windows. The 22 training sessions share no IDs with test sessions.

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | .9729 | .8958 | .9328 | 2284 |
| Moderate | .8465 | .8865 | .8660 | 1841 |
| High | .8573 | .9403 | .8969 | 971 |

Confusion matrix (rows actual, columns predicted):

| | Normal | Moderate | High |
|---|---:|---:|---:|
| Normal | 2046 | 238 | 0 |
| Moderate | 57 | 1632 | 152 |
| High | 0 | 58 | 913 |

Moderate has the lowest F1; errors occur between adjacent classes. High recall is important for triggering the simulated controller, but does not guarantee detection in a real system. Impurity-based feature importance: MNF 51.30%, MDF 26.06%, RMS 15.20%, MAV 7.44%. Frequency features account for 77.36% of this importance measure; correlated features and generator assumptions limit interpretation.

## Intervention strategy (seed 42, original phase-gated controller)
| Mode | Peak F | Final F | Recovery s | Active s |
|---|---:|---:|---:|---:|
| Natural | .7826 | .0963 | 30.75 | 0 |
| Stress | .7306 | .0933 | 28.50 | 40 |
| Recovery | .7826 | .0769 | 17.75 | 22.25 |

The recovery strategy reduced modeled recovery time by 42.28% relative to natural recovery; the stress strategy reduced peak fatigue. This is an effect of the assumed equations and controller, not evidence of treatment efficacy. The per-run classification accuracy in this CSV is not the independent test accuracy.

## Effectiveness and frequency experiments
| Assumed effectiveness | Final F | Recovery s | Active s |
|---|---:|---:|---:|
| -0.5 | .1433 | 51.75 | 40 |
| 0 | .0963 | 30.75 | 36.75 |
| +0.7 | .0769 | 17.75 | 22.25 |

The zero-effect state can be active but has no mathematical effect. The original controller reaches the maximum duration under the adverse assumption. The 13-point sweep from 20 to 260 Hz in 20 Hz steps has its shortest time (17.75 s) at the predefined center 100 Hz. At 20/180 Hz the time is 26.75 s; at 260 Hz it is 30.50 s. This is a check of the hypothetical response function, not a frequency recommendation.

## Adaptive comparison and robustness
At seed 42, the adverse case activation fell from 40 to 31.75 s and recovery time from 51.75 to 47.25 s. Zero-effect activation fell from 36.75 to 22.50 s. The positive case was unchanged.

120 runs = 20 seeds × 3 assumed effects × 2 controllers. Each row below summarizes 20 runs. Conditions: stress .9, load 0, frequency 100, recovery 80 s, recovery mode. Mean ± sample SD:

| Effect | Controller | Recovery (s) | Final F | Active (s) |
|---|---|---:|---:|---:|
| -0.5 | Original | 51.750 ± 0 | .1433 ± 0 | 40 ± 0 |
| -0.5 | Adaptive | 38.638 ± 3.581 | .1107 ± .0081 | 15.538 ± 6.748 |
| 0 | Original | 30.750 ± 0 | .0963 ± 0 | 32.263 ± 2.987 |
| 0 | Adaptive | 30.750 ± 0 | .0963 ± 0 | 22.238 ± 2.159 |
| +0.7 | Original | 17.875 ± .559 | .0788 ± .0014 | 19.588 ± 1.904 |
| +0.7 | Adaptive | 17.875 ± .559 | .0789 ± .0014 | 19.475 ± 1.883 |

Adverse activation fell 61.16%; adverse recovery time fell 25.34%; zero-effect activation fell 31.07%. Positive mean recovery time was identical. Adaptive stopped for insufficient progress in all 20 adverse and all 20 zero-effect runs, and in 1 of 20 positive runs; the remaining 19 positive runs stopped on predicted recovery. Original stopped at the maximum in all adverse runs and on predicted recovery in all zero/positive runs. The zero SD for some metrics reflects the deterministic underlying model with fixed conditions, not universal robustness. Seed variation is limited to synthetic stochastic inputs; this is not an independent clinical validation.

## Where to find each result
| File | Meaning |
|---|---|
| `metrics.json`, `classification_report.csv`, `confusion_matrix.csv` | Independent synthetic test metrics |
| `feature_importance.csv` | Random Forest impurity importances |
| `intervention_comparison.csv` | Three strategies |
| `therapy_scenarios.csv` | Three effect assumptions |
| `frequency_results.csv` | Frequency sweep |
| `controller_comparison.csv` | Single-seed controller comparison |
| `robustness_results.csv`, `robustness_summary.csv` | All runs and aggregated metrics |
| `plots/confusion_matrix_final.png`, `plots/feature_importance.png` | Classifier plots |
| `plots/frequency_response.png`, `plots/frequency_recovery.png` | Assumed response and recovery time |
| `plots/controller_comparison.png`, `plots/robustness.png` | Controller comparison and activation-duration distributions |
| `plots/load.png`, `plots/emg.png`, `plots/recovery.png` | Historical pipeline figures; recovery plot predates final controller |
| `plots/dashboard_full.png` | Actual dashboard screenshots stitched together |

Use the named final comparison CSVs instead of treating older `data/loop_*.csv` or `data/scenarios.csv` as results of the final controller.
