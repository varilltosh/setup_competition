# Feasibility check: `motions/dance_g1.npz`

Command: `.venv/bin/python ref/check.py motions/dance_g1.npz`  
844 frames @ 30 fps = 28.10 s; video offset 0.00 s (video time = clip time - offset)

## Summary

- Supported frames: 844/844; flight (no foot within 15 mm of floor): 0
- ZMP outside support polygon: 83.9% of supported frames; CoM outside: 80.3%
- Max joint speed ratio: 0.504 (left_knee); frames with any joint > 80% of limit: 0
- Min joint-limit margin: -0.028 rad (left_ankle_pitch)
- Self-collision: 437 frames, 2474 contacts
- Risky seconds (any flag except LIMIT): 29/29

Top-10 risky seconds (by risk score):

| second | video s | risk | flags |
|---|---|---|---|
| 3 | 3.0 | 2.867 | ZMP COM LIMIT SELFCOL |
| 8 | 8.0 | 2.867 | ZMP COM LIMIT SELFCOL |
| 20 | 20.0 | 2.867 | ZMP COM SELFCOL |
| 18 | 18.0 | 2.767 | ZMP COM SELFCOL |
| 19 | 19.0 | 2.7 | ZMP COM SELFCOL |
| 5 | 5.0 | 2.633 | ZMP COM SELFCOL |
| 2 | 2.0 | 2.533 | ZMP COM SELFCOL |
| 1 | 1.0 | 2.5 | ZMP COM SELFCOL |
| 6 | 6.0 | 2.467 | ZMP COM SELFCOL |
| 10 | 10.0 | 2.433 | ZMP COM SELFCOL |

Joints within 0.02 rad of a limit (fraction of frames, > 1%):

- left_ankle_roll: 20.9%
- right_ankle_roll: 7.3%
- left_ankle_pitch: 1.5%

Top self-collision pairs (contacts over all frames):

- right_shoulder_yaw_link / torso_link: 1265
- left_shoulder_yaw_link / torso_link: 468
- right_shoulder_roll_link / torso_link: 249
- right_elbow_link / torso_link: 191
- left_hip_roll_link / left_wrist_yaw_link: 100
- left_hip_roll_link / left_wrist_pitch_link: 62
- left_hip_pitch_link / left_wrist_pitch_link: 29
- left_elbow_link / torso_link: 25

## Per second

| second | video_s | supported_frames | flight_frames | zmp_out_frac | com_out_frac | zmp_margin_min_cm | max_vel_ratio | max_vel_joint | min_limit_margin_rad | min_margin_joint | selfcol_frames | flags | risk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 30 | 0 | 0.833 | 1.0 | -10.2 | 0.112 | right_knee | 0.104 | left_ankle_roll | 0 | ZMP COM | 1.833 |
| 1 | 1.0 | 30 | 0 | 0.867 | 0.8 | -51.5 | 0.428 | left_knee | 0.029 | right_ankle_roll | 25 | ZMP COM SELFCOL | 2.5 |
| 2 | 2.0 | 30 | 0 | 0.767 | 0.767 | -29.4 | 0.504 | left_knee | 0.046 | right_ankle_roll | 30 | ZMP COM SELFCOL | 2.533 |
| 3 | 3.0 | 30 | 0 | 0.967 | 0.9 | -42.9 | 0.385 | right_knee | 0.016 | right_ankle_roll | 30 | ZMP COM LIMIT SELFCOL | 2.867 |
| 4 | 4.0 | 30 | 0 | 0.933 | 0.8 | -51.7 | 0.358 | left_knee | -0.004 | right_ankle_roll | 16 | ZMP COM LIMIT SELFCOL | 2.267 |
| 5 | 5.0 | 30 | 0 | 0.967 | 0.867 | -48.7 | 0.414 | left_knee | 0.038 | right_ankle_roll | 24 | ZMP COM SELFCOL | 2.633 |
| 6 | 6.0 | 30 | 0 | 1.0 | 0.867 | -48.0 | 0.401 | left_knee | 0.033 | waist_pitch | 18 | ZMP COM SELFCOL | 2.467 |
| 7 | 7.0 | 30 | 0 | 0.9 | 0.767 | -30.6 | 0.46 | right_knee | 0.013 | left_shoulder_roll | 14 | ZMP COM LIMIT SELFCOL | 2.133 |
| 8 | 8.0 | 30 | 0 | 0.967 | 0.9 | -53.1 | 0.432 | left_knee | 0.012 | right_ankle_roll | 30 | ZMP COM LIMIT SELFCOL | 2.867 |
| 9 | 9.0 | 30 | 0 | 0.733 | 0.667 | -43.3 | 0.362 | left_knee | 0.009 | left_ankle_roll | 30 | ZMP COM LIMIT SELFCOL | 2.4 |
| 10 | 10.0 | 30 | 0 | 0.833 | 0.8 | -42.8 | 0.404 | right_knee | 0.025 | right_ankle_roll | 24 | ZMP COM SELFCOL | 2.433 |
| 11 | 11.0 | 30 | 0 | 0.8 | 0.867 | -44.0 | 0.325 | right_knee | 0.006 | right_ankle_roll | 17 | ZMP COM LIMIT SELFCOL | 2.233 |
| 12 | 12.0 | 30 | 0 | 0.967 | 0.867 | -28.2 | 0.243 | left_shoulder_pitch | 0.037 | left_ankle_roll | 9 | ZMP COM SELFCOL | 2.133 |
| 13 | 13.0 | 30 | 0 | 0.433 | 0.233 | -16.7 | 0.349 | left_shoulder_pitch | -0.012 | left_shoulder_roll | 0 | ZMP COM LIMIT | 0.667 |
| 14 | 14.0 | 30 | 0 | 0.833 | 0.9 | -48.8 | 0.401 | left_shoulder_roll | -0.017 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.733 |
| 15 | 15.0 | 30 | 0 | 0.867 | 0.9 | -44.1 | 0.131 | left_knee | -0.017 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.767 |
| 16 | 16.0 | 30 | 0 | 0.967 | 0.867 | -30.8 | 0.168 | left_elbow | -0.008 | left_ankle_roll | 15 | ZMP COM LIMIT SELFCOL | 2.333 |
| 17 | 17.0 | 30 | 0 | 0.667 | 0.9 | -26.8 | 0.305 | left_knee | 0.081 | left_ankle_roll | 23 | ZMP COM SELFCOL | 2.333 |
| 18 | 18.0 | 30 | 0 | 0.967 | 0.8 | -51.9 | 0.359 | left_knee | 0.077 | left_ankle_roll | 30 | ZMP COM SELFCOL | 2.767 |
| 19 | 19.0 | 30 | 0 | 0.867 | 0.833 | -45.8 | 0.319 | right_knee | 0.062 | left_ankle_roll | 30 | ZMP COM SELFCOL | 2.7 |
| 20 | 20.0 | 30 | 0 | 0.967 | 0.933 | -35.0 | 0.361 | right_knee | 0.061 | right_ankle_roll | 29 | ZMP COM SELFCOL | 2.867 |
| 21 | 21.0 | 30 | 0 | 1.0 | 0.933 | -53.3 | 0.18 | right_knee | -0.003 | left_ankle_roll | 13 | ZMP COM LIMIT SELFCOL | 2.367 |
| 22 | 22.0 | 30 | 0 | 0.9 | 0.867 | -39.8 | 0.158 | right_knee | -0.001 | left_ankle_roll | 8 | ZMP COM LIMIT SELFCOL | 2.033 |
| 23 | 23.0 | 30 | 0 | 0.8 | 0.733 | -41.8 | 0.083 | right_knee | -0.001 | left_ankle_roll | 0 | ZMP COM LIMIT | 1.533 |
| 24 | 24.0 | 30 | 0 | 0.667 | 0.7 | -36.1 | 0.169 | right_hip_roll | -0.024 | left_ankle_pitch | 9 | ZMP COM LIMIT SELFCOL | 1.667 |
| 25 | 25.0 | 30 | 0 | 0.733 | 0.767 | -61.2 | 0.157 | right_hip_roll | -0.028 | left_ankle_pitch | 6 | ZMP COM LIMIT SELFCOL | 1.7 |
| 26 | 26.0 | 30 | 0 | 0.733 | 0.633 | -48.3 | 0.173 | right_hip_pitch | -0.005 | right_ankle_roll | 0 | ZMP COM LIMIT | 1.367 |
| 27 | 27.0 | 30 | 0 | 0.6 | 0.667 | -24.1 | 0.217 | left_elbow | -0.004 | right_ankle_roll | 3 | ZMP COM LIMIT SELFCOL | 1.367 |
| 28 | 28.0 | 4 | 0 | 0.5 | 0.5 | -21.3 | 0.119 | left_knee | 0.099 | left_ankle_roll | 4 | ZMP COM SELFCOL | 2.0 |

Thresholds: support_h 0.015 m, zmp/com frac 0.2, vel frac 0.8, limit margin 0.02 rad. Velocity limits from `/home/skuba/hmr/GMR/assets/unitree_g1/g1_custom_collision_29dof.urdf`.
