# Feasibility check: `motions/dance_g1_gmr_clean.npz`

Command: `.venv/bin/python ref/check.py motions/dance_g1_gmr_clean.npz`  
1554 frames @ 50 fps = 31.06 s; video offset 1.00 s (video time = clip time - offset)

## Summary

- Supported frames: 1216/1554; flight (no foot within 15 mm of floor): 338
- ZMP outside support polygon: 72.5% of supported frames; CoM outside: 56.8%
- Max joint speed ratio: 0.833 (left_knee); frames with any joint > 80% of limit: 1
- Min joint-limit margin: 0.000 rad (left_knee)
- Self-collision: 65 frames, 390 contacts
- Risky seconds (any flag except LIMIT): 29/32

Top-10 risky seconds (by risk score):

| second | video s | risk | flags |
|---|---|---|---|
| 6 | 5.0 | 2.96 | ZMP COM VEL LIMIT FLIGHT |
| 10 | 9.0 | 2.178 | ZMP COM LIMIT SELFCOL FLIGHT |
| 4 | 3.0 | 2.071 | ZMP COM LIMIT SELFCOL FLIGHT |
| 11 | 10.0 | 2.071 | ZMP COM LIMIT SELFCOL FLIGHT |
| 19 | 18.0 | 2.04 | ZMP COM LIMIT SELFCOL FLIGHT |
| 12 | 11.0 | 2.0 | ZMP COM LIMIT FLIGHT |
| 16 | 15.0 | 2.0 | ZMP COM LIMIT FLIGHT |
| 17 | 16.0 | 2.0 | ZMP COM LIMIT FLIGHT |
| 9 | 8.0 | 1.968 | ZMP COM LIMIT FLIGHT |
| 5 | 4.0 | 1.931 | ZMP COM LIMIT FLIGHT |

Joints within 0.02 rad of a limit (fraction of frames, > 1%):

- right_ankle_roll: 67.1%
- left_ankle_roll: 49.2%
- waist_pitch: 3.9%

Top self-collision pairs (contacts over all frames):

- left_wrist_yaw_link / right_wrist_yaw_link: 181
- left_wrist_yaw_link / right_wrist_pitch_link: 122
- left_wrist_pitch_link / right_wrist_yaw_link: 57
- left_wrist_pitch_link / right_wrist_pitch_link: 26
- left_wrist_yaw_link / right_wrist_roll_link: 4

## Per second

| second | video_s | supported_frames | flight_frames | zmp_out_frac | com_out_frac | zmp_margin_min_cm | max_vel_ratio | max_vel_joint | min_limit_margin_rad | min_margin_joint | selfcol_frames | flags | risk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -1.0 | 50 | 0 | 0.0 | 0.0 | 2.7 | 0.047 | right_shoulder_yaw | 0.0 | left_ankle_roll | 0 | LIMIT | 0.0 |
| 1 | 0.0 | 50 | 0 | 0.38 | 0.16 | -44.3 | 0.24 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP LIMIT | 0.54 |
| 2 | 1.0 | 21 | 29 | 0.762 | 0.667 | -60.3 | 0.641 | left_knee | 0.0 | left_ankle_roll | 17 | ZMP COM LIMIT SELFCOL FLIGHT | 1.769 |
| 3 | 2.0 | 36 | 14 | 0.806 | 0.694 | -47.1 | 0.595 | left_knee | 0.0 | left_ankle_roll | 14 | ZMP COM LIMIT SELFCOL FLIGHT | 1.78 |
| 4 | 3.0 | 34 | 16 | 1.0 | 0.971 | -47.8 | 0.545 | right_knee | 0.0 | right_ankle_roll | 5 | ZMP COM LIMIT SELFCOL FLIGHT | 2.071 |
| 5 | 4.0 | 29 | 21 | 1.0 | 0.931 | -58.9 | 0.548 | right_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.931 |
| 6 | 5.0 | 25 | 25 | 1.0 | 0.96 | -50.7 | 0.833 | left_knee | 0.0 | left_knee | 0 | ZMP COM VEL LIMIT FLIGHT | 2.96 |
| 7 | 6.0 | 33 | 17 | 1.0 | 0.879 | -40.4 | 0.786 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.879 |
| 8 | 7.0 | 44 | 6 | 0.955 | 0.955 | -46.9 | 0.745 | right_knee | 0.012 | right_ankle_roll | 1 | ZMP COM LIMIT SELFCOL FLIGHT | 1.929 |
| 9 | 8.0 | 31 | 19 | 0.968 | 1.0 | -50.6 | 0.433 | right_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.968 |
| 10 | 9.0 | 33 | 17 | 1.0 | 0.818 | -46.8 | 0.539 | left_knee | 0.0 | left_ankle_roll | 18 | ZMP COM LIMIT SELFCOL FLIGHT | 2.178 |
| 11 | 10.0 | 35 | 15 | 1.0 | 0.971 | -55.0 | 0.538 | right_knee | 0.0 | right_knee | 5 | ZMP COM LIMIT SELFCOL FLIGHT | 2.071 |
| 12 | 11.0 | 28 | 22 | 1.0 | 1.0 | -39.7 | 0.769 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 2.0 |
| 13 | 12.0 | 43 | 7 | 0.907 | 0.767 | -36.7 | 0.503 | right_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.674 |
| 14 | 13.0 | 50 | 0 | 0.36 | 0.06 | -12.7 | 0.241 | right_knee | 0.0 | left_ankle_roll | 0 | ZMP LIMIT | 0.42 |
| 15 | 14.0 | 39 | 11 | 0.641 | 0.385 | -77.1 | 0.33 | left_elbow | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.026 |
| 16 | 15.0 | 17 | 33 | 1.0 | 1.0 | -87.9 | 0.205 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 2.0 |
| 17 | 16.0 | 34 | 16 | 1.0 | 1.0 | -53.2 | 0.269 | right_knee | 0.0 | right_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 2.0 |
| 18 | 17.0 | 35 | 15 | 0.886 | 0.657 | -60.6 | 0.729 | left_knee | 0.0 | left_ankle_roll | 3 | ZMP COM LIMIT SELFCOL FLIGHT | 1.603 |
| 19 | 18.0 | 42 | 8 | 1.0 | 1.0 | -69.5 | 0.575 | left_knee | 0.0 | left_ankle_roll | 2 | ZMP COM LIMIT SELFCOL FLIGHT | 2.04 |
| 20 | 19.0 | 35 | 15 | 1.0 | 0.829 | -44.8 | 0.526 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.829 |
| 21 | 20.0 | 32 | 18 | 0.844 | 0.625 | -44.5 | 0.488 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.469 |
| 22 | 21.0 | 40 | 10 | 0.725 | 0.125 | -33.7 | 0.55 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP LIMIT FLIGHT | 0.85 |
| 23 | 22.0 | 46 | 4 | 0.522 | 0.13 | -28.1 | 0.418 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP LIMIT FLIGHT | 0.652 |
| 24 | 23.0 | 50 | 0 | 0.6 | 0.6 | -27.7 | 0.302 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.2 |
| 25 | 24.0 | 50 | 0 | 0.7 | 0.28 | -25.7 | 0.572 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 0.98 |
| 26 | 25.0 | 50 | 0 | 0.48 | 0.0 | -13.2 | 0.225 | left_elbow | 0.0 | left_ankle_roll | 0 | ZMP LIMIT | 0.48 |
| 27 | 26.0 | 50 | 0 | 1.0 | 0.86 | -50.3 | 0.377 | right_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.86 |
| 28 | 27.0 | 50 | 0 | 0.6 | 0.34 | -31.7 | 0.574 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 0.94 |
| 29 | 28.0 | 50 | 0 | 0.78 | 0.76 | -27.2 | 0.074 | right_shoulder_pitch | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.54 |
| 30 | 29.0 | 50 | 0 | 0.0 | 0.0 | 4.6 | 0.035 | right_shoulder_pitch | 0.0 | left_ankle_roll | 0 | LIMIT | 0.0 |
| 31 | 30.0 | 4 | 0 | 0.0 | 0.0 | 5.7 | 0.0 | left_ankle_pitch | 0.0 | right_ankle_roll | 0 | LIMIT | 0.0 |

Thresholds: support_h 0.015 m, zmp/com frac 0.2, vel frac 0.8, limit margin 0.02 rad. Velocity limits from `/home/skuba/hmr/GMR/assets/unitree_g1/g1_custom_collision_29dof.urdf`.
