# Feasibility check: `motions/dance_g1_gmr_raw50.npz`

Command: `.venv/bin/python ref/check.py motions/dance_g1_gmr_raw50.npz`  
1404 frames @ 50 fps = 28.06 s; video offset 0.00 s (video time = clip time - offset)

## Summary

- Supported frames: 70/1404; flight (no foot within 15 mm of floor): 1334
- ZMP outside support polygon: 98.6% of supported frames; CoM outside: 100.0%
- Max joint speed ratio: 0.630 (left_knee); frames with any joint > 80% of limit: 0
- Min joint-limit margin: -0.000 rad (right_ankle_roll)
- Self-collision: 65 frames, 397 contacts
- Risky seconds (any flag except LIMIT): 29/29

Top-10 risky seconds (by risk score):

| second | video s | risk | flags |
|---|---|---|---|
| 3 | 3.0 | 2.06 | ZMP COM LIMIT SELFCOL FLIGHT |
| 7 | 7.0 | 2.02 | ZMP COM LIMIT SELFCOL FLIGHT |
| 4 | 4.0 | 2.0 | ZMP COM LIMIT FLIGHT |
| 5 | 5.0 | 2.0 | ZMP COM LIMIT FLIGHT |
| 8 | 8.0 | 1.933 | ZMP COM LIMIT FLIGHT |
| 1 | 1.0 | 0.36 | LIMIT SELFCOL FLIGHT |
| 9 | 9.0 | 0.36 | LIMIT SELFCOL FLIGHT |
| 2 | 2.0 | 0.3 | LIMIT SELFCOL FLIGHT |
| 10 | 10.0 | 0.1 | LIMIT SELFCOL FLIGHT |
| 17 | 17.0 | 0.06 | LIMIT SELFCOL FLIGHT |

Joints within 0.02 rad of a limit (fraction of frames, > 1%):

- right_ankle_roll: 50.5%
- left_ankle_roll: 9.9%
- waist_pitch: 4.1%

Top self-collision pairs (contacts over all frames):

- left_wrist_yaw_link / right_wrist_yaw_link: 173
- left_wrist_yaw_link / right_wrist_pitch_link: 124
- left_wrist_pitch_link / right_wrist_yaw_link: 63
- left_wrist_pitch_link / right_wrist_pitch_link: 33
- left_wrist_yaw_link / right_wrist_roll_link: 4

## Per second

| second | video_s | supported_frames | flight_frames | zmp_out_frac | com_out_frac | zmp_margin_min_cm | max_vel_ratio | max_vel_joint | min_limit_margin_rad | min_margin_joint | selfcol_frames | flags | risk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0 | 50 | 0.0 | 0.0 |  | 0.184 | right_knee | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 1 | 1.0 | 0 | 50 | 0.0 | 0.0 |  | 0.63 | left_knee | 0.0 | right_ankle_roll | 18 | LIMIT SELFCOL FLIGHT | 0.36 |
| 2 | 2.0 | 0 | 50 | 0.0 | 0.0 |  | 0.537 | left_knee | 0.0 | right_ankle_roll | 15 | LIMIT SELFCOL FLIGHT | 0.3 |
| 3 | 3.0 | 13 | 37 | 1.0 | 1.0 | -33.6 | 0.478 | right_knee | 0.0 | right_ankle_roll | 3 | ZMP COM LIMIT SELFCOL FLIGHT | 2.06 |
| 4 | 4.0 | 13 | 37 | 1.0 | 1.0 | -46.5 | 0.476 | right_knee | 0.0 | right_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 2.0 |
| 5 | 5.0 | 22 | 28 | 1.0 | 1.0 | -42.1 | 0.563 | left_knee | 0.0 | right_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 2.0 |
| 6 | 6.0 | 0 | 50 | 0.0 | 0.0 |  | 0.586 | right_knee | 0.007 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 7 | 7.0 | 7 | 43 | 1.0 | 1.0 | -29.7 | 0.622 | right_knee | 0.001 | right_ankle_roll | 1 | ZMP COM LIMIT SELFCOL FLIGHT | 2.02 |
| 8 | 8.0 | 15 | 35 | 0.933 | 1.0 | -39.0 | 0.443 | right_knee | 0.0 | right_ankle_roll | 0 | ZMP COM LIMIT FLIGHT | 1.933 |
| 9 | 9.0 | 0 | 50 | 0.0 | 0.0 |  | 0.394 | left_knee | 0.0 | right_ankle_roll | 18 | LIMIT SELFCOL FLIGHT | 0.36 |
| 10 | 10.0 | 0 | 50 | 0.0 | 0.0 |  | 0.378 | right_knee | 0.0 | right_ankle_roll | 5 | LIMIT SELFCOL FLIGHT | 0.1 |
| 11 | 11.0 | 0 | 50 | 0.0 | 0.0 |  | 0.443 | right_knee | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 12 | 12.0 | 0 | 50 | 0.0 | 0.0 |  | 0.512 | left_wrist_yaw | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 13 | 13.0 | 0 | 50 | 0.0 | 0.0 |  | 0.299 | left_elbow | 0.008 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 14 | 14.0 | 0 | 50 | 0.0 | 0.0 |  | 0.433 | left_elbow | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 15 | 15.0 | 0 | 50 | 0.0 | 0.0 |  | 0.237 | right_knee | -0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 16 | 16.0 | 0 | 50 | 0.0 | 0.0 |  | 0.257 | left_elbow | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 17 | 17.0 | 0 | 50 | 0.0 | 0.0 |  | 0.5 | left_knee | 0.0 | right_ankle_roll | 3 | LIMIT SELFCOL FLIGHT | 0.06 |
| 18 | 18.0 | 0 | 50 | 0.0 | 0.0 |  | 0.484 | left_knee | 0.0 | right_ankle_roll | 2 | LIMIT SELFCOL FLIGHT | 0.04 |
| 19 | 19.0 | 0 | 50 | 0.0 | 0.0 |  | 0.391 | left_ankle_pitch | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 20 | 20.0 | 0 | 50 | 0.0 | 0.0 |  | 0.414 | right_knee | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 21 | 21.0 | 0 | 50 | 0.0 | 0.0 |  | 0.37 | left_knee | 0.0 | left_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 22 | 22.0 | 0 | 50 | 0.0 | 0.0 |  | 0.183 | left_knee | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 23 | 23.0 | 0 | 50 | 0.0 | 0.0 |  | 0.122 | right_knee | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 24 | 24.0 | 0 | 50 | 0.0 | 0.0 |  | 0.233 | left_knee | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 25 | 25.0 | 0 | 50 | 0.0 | 0.0 |  | 0.239 | left_elbow | 0.0 | waist_pitch | 0 | LIMIT FLIGHT | 0.0 |
| 26 | 26.0 | 0 | 50 | 0.0 | 0.0 |  | 0.232 | left_elbow | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 27 | 27.0 | 0 | 50 | 0.0 | 0.0 |  | 0.349 | right_elbow | 0.0 | right_ankle_roll | 0 | LIMIT FLIGHT | 0.0 |
| 28 | 28.0 | 0 | 4 | 0.0 | 0.0 |  | 0.085 | right_shoulder_pitch | 0.053 | right_ankle_roll | 0 | FLIGHT | 0.0 |

Thresholds: support_h 0.015 m, zmp/com frac 0.2, vel frac 0.8, limit margin 0.02 rad. Velocity limits from `/home/skuba/hmr/GMR/assets/unitree_g1/g1_custom_collision_29dof.urdf`.
