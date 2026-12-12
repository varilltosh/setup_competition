# Eval report: REGRESSION_baseline_20M

- Policy: `artifacts/baseline_20M` (model sha256[:16] 2ead3b5781d39903)
- Reference: `motions/dance_g1_14s.npz` (13.97 s, sha256[:16] c7b0af8b381f9bc4)
- Git: 4b5a673 (dirty)  |  DR set: dr_v1  |  base seed 1000
- Command: `.venv/bin/python eval/evaluate.py --policy artifacts/baseline_20M --name REGRESSION_baseline_20M --workers 14`
- Wall time: 23 s, 330 episodes

**HEADLINE competition score (dr / start_zero): 0.471**  (accuracy 0.579, smoothness 0.233, completion 0.493; success 0.270)

| condition | protocol | episodes | success | completion | Eg_mpbpe_mm | Empbpe_mm | Empjpe_mrad | Evel_rad_s | jerk_rms | jerk_ref_rms | act_rate_rms | ref_vel_rms | torque_ratio_max | torque_sat_frac | accuracy | smoothness | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nominal | start_zero | 100 | 1.000 | 1.000 | 511.0 | 49.6 | 60.6 | 0.785 | 5369.8 | 1294.0 | 2.224 | 1.530 | 1.000 | 0.0769 | 0.638 | 0.464 | 0.685 |
| nominal | grid | 65 | 1.000 | 1.000 | 349.9 | 45.7 | 56.3 | 0.760 | 4937.0 | 1337.0 | 2.124 | 1.534 | 1.000 | 0.0736 | 0.660 | 0.497 | 0.704 |
| dr | start_zero | 100 | 0.270 | 0.493 | 432.5 | 58.8 | 76.2 | 1.333 | 13056.4 | 1247.9 | 4.067 | 1.503 | 1.000 | 0.1509 | 0.579 | 0.233 | 0.471 |
| dr | grid | 65 | 0.492 | 0.669 | 389.6 | 59.0 | 75.0 | 1.322 | 12591.4 | 1326.1 | 3.990 | 1.541 | 1.000 | 0.1463 | 0.580 | 0.246 | 0.519 |

## Falls per second of the clip (all protocols)

| second | nominal | dr |
|---|---|---|
| 0 | 0 | 7 |
| 1 | 0 | 13 |
| 2 | 0 | 14 |
| 3 | 0 | 13 |
| 4 | 0 | 11 |
| 5 | 0 | 4 |
| 6 | 0 | 10 |
| 7 | 0 | 6 |
| 8 | 0 | 5 |
| 9 | 0 | 6 |
| 10 | 0 | 8 |
| 11 | 0 | 4 |
| 12 | 0 | 4 |
| 13 | 0 | 1 |

## Grid: success per start time

| start s | nominal | dr |
|---|---|---|
| 0 | 5/5 | 0/5 |
| 1 | 5/5 | 2/5 |
| 2 | 5/5 | 2/5 |
| 3 | 5/5 | 3/5 |
| 4 | 5/5 | 3/5 |
| 5 | 5/5 | 1/5 |
| 6 | 5/5 | 1/5 |
| 7 | 5/5 | 2/5 |
| 8 | 5/5 | 4/5 |
| 9 | 5/5 | 3/5 |
| 10 | 5/5 | 2/5 |
| 11 | 5/5 | 4/5 |
| 12 | 5/5 | 5/5 |

## Most torque-saturated joints (fraction of substeps at >= 99% of force limit)

| condition | protocol | top-5 joints |
|---|---|---|
| nominal | start_zero | right_shoulder_roll 1.00, right_shoulder_pitch 0.23, left_shoulder_roll 0.18, left_wrist_yaw 0.14, left_wrist_pitch 0.13 |
| nominal | grid | right_shoulder_roll 1.00, right_shoulder_pitch 0.25, left_shoulder_roll 0.14, left_wrist_yaw 0.13, left_wrist_pitch 0.12 |
| dr | start_zero | right_shoulder_roll 1.00, left_wrist_pitch 0.41, left_wrist_yaw 0.37, right_wrist_pitch 0.36, right_shoulder_pitch 0.32 |
| dr | grid | right_shoulder_roll 0.99, left_wrist_pitch 0.39, right_shoulder_pitch 0.37, left_wrist_yaw 0.36, right_wrist_pitch 0.34 |

Definitions, DR ranges and score normalizations: see docstring of `eval/evaluate.py`.
