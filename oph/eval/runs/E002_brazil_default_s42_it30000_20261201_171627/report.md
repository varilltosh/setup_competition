# Eval report: E002_brazil_default_s42_it30000

- Policy: `artifacts/E002_brazil_default_s42_it30000` (model sha256[:16] ca0e93feb18aafc7)
- Reference: `motions/brazil_g1_gmr_clean.npz` (19.62 s, sha256[:16] 6d2bf1159d70a1c4)
- Git: 3aaf18b  |  DR set: dr_v1  |  base seed 1000
- Command: `/home/skuba/miniforge3/envs/mjlab/bin/python eval/evaluate.py --policy artifacts/E002_brazil_default_s42_it30000 --name E002_brazil_default_s42_it30000 --workers 14`
- Wall time: 21 s, 390 episodes

**HEADLINE competition score (dr / start_zero): 0.638**  (accuracy 0.668, smoothness 0.456, completion 0.762; success 0.690)

| condition | protocol | episodes | success | completion | Eg_mpbpe_mm | Empbpe_mm | Empjpe_mrad | Evel_rad_s | jerk_rms | jerk_ref_rms | act_rate_rms | ref_vel_rms | torque_ratio_max | torque_sat_frac | accuracy | smoothness | score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nominal | start_zero | 100 | 1.000 | 1.000 | 98.0 | 22.5 | 65.7 | 0.451 | 879.2 | 784.3 | 2.473 | 1.780 | 0.806 | 0.0000 | 0.722 | 0.806 | 0.813 |
| nominal | grid | 95 | 1.000 | 1.000 | 72.9 | 21.3 | 62.4 | 0.425 | 908.9 | 653.9 | 2.486 | 1.715 | 1.000 | 0.0000 | 0.734 | 0.705 | 0.793 |
| dr | start_zero | 100 | 0.690 | 0.762 | 126.0 | 30.1 | 77.8 | 0.649 | 1678.1 | 820.6 | 4.188 | 1.775 | 1.000 | 0.0005 | 0.668 | 0.456 | 0.638 |
| dr | grid | 95 | 0.811 | 0.886 | 135.0 | 30.0 | 75.1 | 0.648 | 1660.5 | 660.5 | 4.255 | 1.731 | 1.000 | 0.0006 | 0.674 | 0.402 | 0.659 |

## Falls per second of the clip (all protocols)

| second | nominal | dr |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 0 | 3 |
| 2 | 0 | 8 |
| 3 | 0 | 12 |
| 4 | 0 | 4 |
| 5 | 0 | 2 |
| 6 | 0 | 1 |
| 7 | 0 | 2 |
| 8 | 0 | 0 |
| 9 | 0 | 2 |
| 10 | 0 | 1 |
| 11 | 0 | 2 |
| 12 | 0 | 1 |
| 13 | 0 | 1 |
| 14 | 0 | 0 |
| 15 | 0 | 1 |
| 16 | 0 | 4 |
| 17 | 0 | 2 |
| 18 | 0 | 3 |
| 19 | 0 | 0 |

## Grid: success per start time

| start s | nominal | dr |
|---|---|---|
| 0 | 5/5 | 5/5 |
| 1 | 5/5 | 4/5 |
| 2 | 5/5 | 4/5 |
| 3 | 5/5 | 5/5 |
| 4 | 5/5 | 4/5 |
| 5 | 5/5 | 4/5 |
| 6 | 5/5 | 3/5 |
| 7 | 5/5 | 4/5 |
| 8 | 5/5 | 4/5 |
| 9 | 5/5 | 4/5 |
| 10 | 5/5 | 2/5 |
| 11 | 5/5 | 5/5 |
| 12 | 5/5 | 4/5 |
| 13 | 5/5 | 3/5 |
| 14 | 5/5 | 3/5 |
| 15 | 5/5 | 4/5 |
| 16 | 5/5 | 5/5 |
| 17 | 5/5 | 5/5 |
| 18 | 5/5 | 5/5 |

## Most torque-saturated joints (fraction of substeps at >= 99% of force limit)

| condition | protocol | top-5 joints |
|---|---|---|
| nominal | start_zero | left_hip_pitch 0.00, left_hip_roll 0.00, left_hip_yaw 0.00, left_knee 0.00, left_ankle_pitch 0.00 |
| nominal | grid | right_wrist_yaw 0.00, left_wrist_yaw 0.00, left_wrist_pitch 0.00, left_hip_pitch 0.00, left_ankle_pitch 0.00 |
| dr | start_zero | left_ankle_pitch 0.00, right_hip_pitch 0.00, right_ankle_pitch 0.00, left_hip_pitch 0.00, waist_roll 0.00 |
| dr | grid | right_ankle_pitch 0.00, waist_roll 0.00, right_hip_pitch 0.00, left_ankle_pitch 0.00, left_hip_pitch 0.00 |

Definitions, DR ranges and score normalizations: see docstring of `eval/evaluate.py`.
