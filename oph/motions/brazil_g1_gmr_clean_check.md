# Feasibility check: `motions/brazil_g1_gmr_clean.npz`

Command: `.venv/bin/python ref/check.py motions/brazil_g1_gmr_clean.npz`  
982 frames @ 50 fps = 19.62 s; video offset 1.00 s (video time = clip time - offset)

## Summary

- Supported frames: 935/982; flight (no foot within 15 mm of floor): 47
- ZMP outside support polygon: 75.4% of supported frames; CoM outside: 54.2%
- Max joint speed ratio: 0.751 (right_knee); frames with any joint > 80% of limit: 0
- Min joint-limit margin: 0.000 rad (left_knee)
- Self-collision: 59 frames, 431 contacts
- Risky seconds (any flag except LIMIT): 18/20

Top-10 risky seconds (by risk score):

| second | video s | risk | flags |
|---|---|---|---|
| 16 | 15.0 | 1.97 | ZMP COM FLIGHT |
| 0 | -1.0 | 1.964 | ZMP COM FLIGHT |
| 15 | 14.0 | 1.896 | ZMP COM FLIGHT |
| 12 | 11.0 | 1.82 | ZMP COM LIMIT SELFCOL |
| 10 | 9.0 | 1.781 | ZMP COM LIMIT SELFCOL FLIGHT |
| 14 | 13.0 | 1.776 | ZMP COM LIMIT FLIGHT |
| 2 | 1.0 | 1.7 | ZMP COM |
| 1 | 0.0 | 1.68 | ZMP COM SELFCOL |
| 4 | 3.0 | 1.66 | ZMP COM LIMIT SELFCOL |
| 13 | 12.0 | 1.64 | ZMP COM LIMIT |

Joints within 0.02 rad of a limit (fraction of frames, > 1%):

- left_ankle_roll: 14.1%
- right_ankle_roll: 11.3%

Top self-collision pairs (contacts over all frames):

- left_wrist_pitch_link / right_elbow_link: 37
- left_shoulder_roll_link / torso_link: 36
- right_wrist_yaw_link / torso_link: 29
- left_wrist_yaw_link / right_wrist_pitch_link: 27
- left_wrist_pitch_link / right_wrist_roll_link: 26
- left_hip_roll_link / left_wrist_pitch_link: 24
- left_wrist_yaw_link / right_wrist_yaw_link: 24
- left_wrist_roll_link / right_elbow_link: 23

## Per second

| second | video_s | supported_frames | flight_frames | zmp_out_frac | com_out_frac | zmp_margin_min_cm | max_vel_ratio | max_vel_joint | min_limit_margin_rad | min_margin_joint | selfcol_frames | flags | risk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -1.0 | 28 | 22 | 0.964 | 1.0 | -16.8 | 0.109 | right_knee | 0.033 | right_knee | 0 | ZMP COM FLIGHT | 1.964 |
| 1 | 0.0 | 50 | 0 | 0.86 | 0.68 | -37.7 | 0.603 | right_knee | 0.117 | right_ankle_roll | 7 | ZMP COM SELFCOL | 1.68 |
| 2 | 1.0 | 50 | 0 | 0.92 | 0.78 | -77.2 | 0.39 | left_knee | 0.055 | left_ankle_roll | 0 | ZMP COM | 1.7 |
| 3 | 2.0 | 50 | 0 | 0.66 | 0.16 | -32.2 | 0.424 | left_elbow | 0.0 | left_ankle_roll | 6 | ZMP LIMIT SELFCOL | 0.94 |
| 4 | 3.0 | 50 | 0 | 0.88 | 0.72 | -37.1 | 0.286 | left_knee | 0.0 | left_ankle_roll | 3 | ZMP COM LIMIT SELFCOL | 1.66 |
| 5 | 4.0 | 50 | 0 | 0.9 | 0.34 | -62.7 | 0.425 | right_shoulder_pitch | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.24 |
| 6 | 5.0 | 50 | 0 | 0.82 | 0.44 | -44.0 | 0.364 | left_knee | 0.0 | left_ankle_roll | 6 | ZMP COM LIMIT SELFCOL | 1.38 |
| 7 | 6.0 | 50 | 0 | 0.7 | 0.46 | -40.4 | 0.312 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.16 |
| 8 | 7.0 | 50 | 0 | 0.62 | 0.22 | -34.1 | 0.466 | right_shoulder_yaw | 0.0 | left_ankle_roll | 9 | ZMP COM LIMIT SELFCOL | 1.02 |
| 9 | 8.0 | 50 | 0 | 0.94 | 0.54 | -48.2 | 0.387 | left_knee | 0.0 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.48 |
| 10 | 9.0 | 48 | 2 | 0.938 | 0.583 | -43.8 | 0.356 | right_knee | 0.0 | left_ankle_roll | 13 | ZMP COM LIMIT SELFCOL FLIGHT | 1.781 |
| 11 | 10.0 | 49 | 1 | 0.939 | 0.49 | -55.3 | 0.309 | right_wrist_yaw | 0.001 | left_knee | 6 | ZMP COM LIMIT SELFCOL FLIGHT | 1.549 |
| 12 | 11.0 | 50 | 0 | 0.84 | 0.8 | -66.6 | 0.524 | right_knee | 0.0 | left_ankle_roll | 9 | ZMP COM LIMIT SELFCOL | 1.82 |
| 13 | 12.0 | 50 | 0 | 0.88 | 0.76 | -65.4 | 0.723 | right_knee | 0.0 | right_knee | 0 | ZMP COM LIMIT | 1.64 |
| 14 | 13.0 | 49 | 1 | 0.857 | 0.918 | -54.0 | 0.741 | left_knee | 0.0 | left_knee | 0 | ZMP COM LIMIT FLIGHT | 1.776 |
| 15 | 14.0 | 48 | 2 | 0.958 | 0.938 | -36.2 | 0.581 | left_knee | 0.034 | left_knee | 0 | ZMP COM FLIGHT | 1.896 |
| 16 | 15.0 | 33 | 17 | 0.97 | 1.0 | -46.3 | 0.751 | right_knee | 0.022 | left_ankle_pitch | 0 | ZMP COM FLIGHT | 1.97 |
| 17 | 16.0 | 48 | 2 | 0.333 | 0.188 | -32.1 | 0.354 | right_knee | 0.059 | right_knee | 0 | ZMP FLIGHT | 0.521 |
| 18 | 17.0 | 50 | 0 | 0.0 | 0.0 | 4.8 | 0.102 | right_knee | 0.081 | right_knee | 0 |  | 0.0 |
| 19 | 18.0 | 32 | 0 | 0.0 | 0.0 | 4.9 | 0.002 | right_shoulder_yaw | 0.186 | left_ankle_roll | 0 |  | 0.0 |

Thresholds: support_h 0.015 m, zmp/com frac 0.2, vel frac 0.8, limit margin 0.02 rad. Velocity limits from `/home/skuba/hmr/GMR/assets/unitree_g1/g1_custom_collision_29dof.urdf`.
