# Clean report: motions/dance_g1_gmr_clean.npz

Input: `motions/dance_g1_gmr_raw50.npz`  
Command: `.venv/bin/python ref/clean.py motions/dance_g1_gmr_raw50.npz --out motions/dance_g1_gmr_clean.npz`

| stat | before | after |
|---|---|---|
| frames | 1404 | 1554 |
| seconds | 28.060 | 31.060 |
| sole_h_median_mm | 126.988 | 5.523 |
| sole_h_max_mm | 234.039 | 68.741 |
| penetration_frames | 24 | 0 |
| pelvis_z_min | 0.735 | 0.642 |
| pelvis_z_max | 1.043 | 0.881 |
| jerk_rms | 2210.325 | 820.681 |
| self_collision_contacts | 397 | 390 |
| foot_slide_in_contact_m_s | - | 0.033 |

Step details:
```
{
 "input": "motions/dance_g1_gmr_raw50.npz",
 "spikes": {
  "spike_frames_replaced": 5,
  "spike_events": 1
 },
 "ground": {
  "ground_offset_min": -0.0030609449076207124,
  "ground_offset_max": 0.23611779543933054,
  "sole_h_median_before": 0.12667789882925592,
  "provisional_no_contact_frames": 690
 },
 "blends": {
  "lead_in_frames": 50,
  "settle_frames": 75,
  "hold_frames": 25
 },
 "contacts": {
  "left_frac": 0.4594594594594595,
  "right_frac": 0.5115830115830116,
  "no_contact_frames": 631,
  "slide_before_lock_m_s": 0.08205019467916781
 },
 "footlock": {
  "lock_frames": 1105,
  "ik_unconverged_leg_frames": 486,
  "ik_err_max": 0.05241316225307882,
  "ik_err_mean": 0.006468121763415584
 },
 "joint_samples_clipped_to_range": 758,
 "penetration": {
  "penetration_frames_fixed": 775,
  "penetration_max_mm": 26.71877942403426
 }
}
```

Parameters:
```
{
 "inp": "motions/dance_g1_gmr_raw50.npz",
 "out": "motions/dance_g1_gmr_clean.npz",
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
