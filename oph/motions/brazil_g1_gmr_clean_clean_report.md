# Clean report: motions/brazil_g1_gmr_clean.npz

Input: `motions/brazil_g1_gmr_raw50.npz`  
Command: `.venv/bin/python ref/clean.py motions/brazil_g1_gmr_raw50.npz --out motions/brazil_g1_gmr_clean.npz`

| stat | before | after |
|---|---|---|
| frames | 832 | 982 |
| seconds | 16.620 | 19.620 |
| sole_h_median_mm | 51.759 | 1.743 |
| sole_h_max_mm | 94.262 | 33.797 |
| penetration_frames | 14 | 0 |
| pelvis_z_min | 0.726 | 0.719 |
| pelvis_z_max | 0.867 | 0.822 |
| jerk_rms | 2192.422 | 783.876 |
| self_collision_contacts | 437 | 431 |
| foot_slide_in_contact_m_s | - | 0.025 |

Step details:
```
{
 "input": "motions/brazil_g1_gmr_raw50.npz",
 "spikes": {
  "spike_frames_replaced": 7,
  "spike_events": 2
 },
 "ground": {
  "ground_offset_min": -0.013666296208884314,
  "ground_offset_max": 0.09720236845811596,
  "sole_h_median_before": 0.05174286044406086,
  "provisional_no_contact_frames": 116
 },
 "blends": {
  "lead_in_frames": 50,
  "settle_frames": 75,
  "hold_frames": 25
 },
 "contacts": {
  "left_frac": 0.6038696537678208,
  "right_frac": 0.7158859470468432,
  "no_contact_frames": 110,
  "slide_before_lock_m_s": 0.08532548512104833
 },
 "footlock": {
  "lock_frames": 941,
  "ik_unconverged_leg_frames": 233,
  "ik_err_max": 0.04356283663156475,
  "ik_err_mean": 0.0038367492422697043
 },
 "joint_samples_clipped_to_range": 96,
 "penetration": {
  "penetration_frames_fixed": 376,
  "penetration_max_mm": 15.689336736742204
 }
}
```

Parameters:
```
{
 "inp": "motions/brazil_g1_gmr_raw50.npz",
 "out": "motions/brazil_g1_gmr_clean.npz",
 "no_spikes": false,
 "spike_z": 8.0,
 "spike_floor": 0.1,
 "no_filter": false,
 "cutoff": 7.0,
 "no_blends": false,
 "lead_in": 1.0,
 "settle": 1.5,
 "hold": 0.5,
 "no_ground": false,
 "ground_win": 0.4,
 "no_footlock": false,
 "contact_h": 0.03,
 "contact_v": 0.3,
 "min_seg": 0.1,
 "lock_blend": 0.1
}
```
