# Feasibility check: `motions/dance_g1_14s.npz`

Command: `.venv/bin/python ref/check.py motions/dance_g1_14s.npz`  
420 frames @ 30 fps = 13.97 s; video offset 0.00 s (video time = clip time - offset)

## Summary

- Supported frames: 420/420; flight (no foot within 15 mm of floor): 0
- ZMP outside support polygon: 86.0% of supported frames; CoM outside: 78.1%
- Max joint speed ratio: 0.681 (left_elbow); frames with any joint > 80% of limit: 0
- Min joint-limit margin: -0.039 rad (left_shoulder_roll)
- Self-collision: 267 frames, 1521 contacts
- Risky seconds (any flag except LIMIT): 14/14

Top-10 risky seconds (by risk score):

| second | video s | risk | flags |
|---|---|---|---|
| 8 | 8.0 | 2.867 | ZMP COM SELFCOL |
| 3 | 3.0 | 2.8 | ZMP COM SELFCOL |
| 2 | 2.0 | 2.7 | ZMP COM SELFCOL |
| 5 | 5.0 | 2.633 | ZMP COM SELFCOL |
| 1 | 1.0 | 2.467 | ZMP COM SELFCOL |
| 6 | 6.0 | 2.4 | ZMP COM SELFCOL |
| 9 | 9.0 | 2.4 | ZMP COM SELFCOL |
| 10 | 10.0 | 2.333 | ZMP COM SELFCOL |
| 11 | 11.0 | 2.2 | ZMP COM SELFCOL |
| 4 | 4.0 | 2.133 | ZMP COM SELFCOL |

Joints within 0.02 rad of a limit (fraction of frames, > 1%):


Top self-collision pairs (contacts over all frames):

- right_shoulder_yaw_link / torso_link: 825
- left_shoulder_yaw_link / torso_link: 245
- right_shoulder_roll_link / torso_link: 172
- right_elbow_link / torso_link: 140
- left_hip_roll_link / left_wrist_yaw_link: 33
- left_hip_roll_link / left_wrist_pitch_link: 31
- left_shoulder_roll_link / torso_link: 19
- left_elbow_link / torso_link: 15

## Per second

| second | video_s | supported_frames | flight_frames | zmp_out_frac | com_out_frac | zmp_margin_min_cm | max_vel_ratio | max_vel_joint | min_limit_margin_rad | min_margin_joint | selfcol_frames | flags | risk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 30 | 0 | 0.9 | 0.967 | -15.6 | 0.117 | right_knee | 0.169 | right_ankle_roll | 0 | ZMP COM | 1.867 |
| 1 | 1.0 | 30 | 0 | 0.833 | 0.8 | -45.5 | 0.403 | left_knee | 0.099 | right_ankle_roll | 25 | ZMP COM SELFCOL | 2.467 |
| 2 | 2.0 | 30 | 0 | 0.9 | 0.8 | -29.2 | 0.505 | left_knee | 0.107 | right_ankle_roll | 30 | ZMP COM SELFCOL | 2.7 |
| 3 | 3.0 | 30 | 0 | 0.933 | 0.867 | -37.5 | 0.388 | left_knee | 0.068 | right_ankle_roll | 30 | ZMP COM SELFCOL | 2.8 |
| 4 | 4.0 | 30 | 0 | 0.833 | 0.767 | -49.7 | 0.351 | left_knee | 0.079 | right_ankle_roll | 16 | ZMP COM SELFCOL | 2.133 |
| 5 | 5.0 | 30 | 0 | 0.967 | 0.867 | -44.6 | 0.425 | left_knee | 0.085 | waist_pitch | 24 | ZMP COM SELFCOL | 2.633 |
| 6 | 6.0 | 30 | 0 | 0.967 | 0.833 | -40.3 | 0.397 | left_knee | 0.074 | waist_pitch | 18 | ZMP COM SELFCOL | 2.4 |
| 7 | 7.0 | 30 | 0 | 0.867 | 0.7 | -26.8 | 0.427 | right_knee | 0.03 | left_shoulder_roll | 14 | ZMP COM SELFCOL | 2.033 |
| 8 | 8.0 | 30 | 0 | 1.0 | 0.867 | -43.8 | 0.419 | left_knee | 0.07 | right_ankle_roll | 30 | ZMP COM SELFCOL | 2.867 |
| 9 | 9.0 | 30 | 0 | 0.733 | 0.667 | -35.9 | 0.352 | left_knee | 0.092 | right_ankle_roll | 30 | ZMP COM SELFCOL | 2.4 |
| 10 | 10.0 | 30 | 0 | 0.733 | 0.767 | -38.6 | 0.378 | right_knee | 0.088 | right_ankle_roll | 25 | ZMP COM SELFCOL | 2.333 |
| 11 | 11.0 | 30 | 0 | 0.8 | 0.833 | -40.9 | 0.311 | left_knee | 0.047 | right_ankle_roll | 17 | ZMP COM SELFCOL | 2.2 |
| 12 | 12.0 | 30 | 0 | 0.933 | 0.833 | -24.9 | 0.241 | left_shoulder_roll | -0.039 | left_shoulder_roll | 8 | ZMP COM LIMIT SELFCOL | 2.033 |
| 13 | 13.0 | 30 | 0 | 0.633 | 0.367 | -19.0 | 0.681 | left_elbow | 0.052 | left_shoulder_roll | 0 | ZMP COM | 1.0 |

Thresholds: support_h 0.015 m, zmp/com frac 0.2, vel frac 0.8, limit margin 0.02 rad. Velocity limits from `/home/skuba/hmr/GMR/assets/unitree_g1/g1_custom_collision_29dof.urdf`.
