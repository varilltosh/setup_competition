"""
Per-frame problem flags for a reference motion (shown on the editor timeline, saved as quality.json).

Flag            rule (thresholds in THRESH, all per frame)
  foot_slide      a foot whose sole is within 2 cm of its standing height moves > 0.30 m/s horizontally
                  (0.30: raw monocular retargets skate a lot, median ~0.34 m/s on dance_g1_14s; a lower value
                  flags nearly every frame and stops pointing at the worst segments)
  penetration     any robot geom penetrates the floor deeper than 1 cm (MuJoCo contact distance)
  joint_limit     any joint within 0.02 rad of its MJCF range limit
  jump            joint speed > 12 rad/s on any joint, or root speed > 3 m/s (frame-to-frame discontinuity)
  low_visibility  mean MediaPipe visibility of the 12 limb landmarks < 0.5 (only when a pose file is given)
"""
import numpy as np
import mujoco

THRESH = dict(contact_h=0.02, slide_speed=0.30, penetration=0.01, limit_margin=0.02,
              jump_joint_speed=12.0, jump_root_speed=3.0, visibility=0.5)
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
LIMB_LANDMARKS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def _ranges(idx):
    """[1,2,3,7,8] -> [[1,3],[7,8]] (inclusive frame ranges, compact for JSON)."""
    out = []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = int(i)
        else:
            out.append([int(i), int(i)])
    return out


def quality_flags(model, qpos, fps, visibility=None):
    qpos = np.asarray(qpos, np.float64)
    T = len(qpos)
    data = mujoco.MjData(model)
    robot_root = model.body_rootid[model.body("pelvis").id]
    floor_ids = {i for i in range(model.ngeom) if model.body_rootid[model.geom_bodyid[i]] != robot_root}
    key = model.key("stand").id if model.nkey else None
    if key is not None:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_kinematics(model, data)
    feet = [model.body(f).id for f in FEET]
    stand_h = np.array([data.xpos[f][2] for f in feet])
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    limited = model.jnt_limited[1:].astype(bool)

    foot_pos = np.zeros((T, 2, 3))
    pen = np.zeros(T)
    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)
        foot_pos[t] = data.xpos[feet]
        worst = 0.0
        for c in data.contact[:data.ncon]:
            if c.geom1 in floor_ids or c.geom2 in floor_ids:
                worst = min(worst, float(c.dist))
        pen[t] = -worst

    dt = 1.0 / fps
    foot_v = np.zeros((T, 2))
    if T > 1:
        foot_v[1:] = np.linalg.norm(np.diff(foot_pos[:, :, :2], axis=0), axis=2) / dt
    near = foot_pos[:, :, 2] - stand_h[None] < THRESH["contact_h"]
    slide = np.any(near & (foot_v > THRESH["slide_speed"]), axis=1)

    q = qpos[:, 7:]
    margin = np.minimum(q - lo, hi - q)
    margin[:, ~limited] = np.inf
    at_limit = np.any(margin < THRESH["limit_margin"], axis=1)

    jspeed = np.zeros(T)
    rspeed = np.zeros(T)
    if T > 1:
        jspeed[1:] = np.abs(np.diff(q, axis=0)).max(axis=1) / dt
        rspeed[1:] = np.linalg.norm(np.diff(qpos[:, :3], axis=0), axis=1) / dt
    jump = (jspeed > THRESH["jump_joint_speed"]) | (rspeed > THRESH["jump_root_speed"])

    flags = dict(foot_slide=slide, penetration=pen > THRESH["penetration"], joint_limit=at_limit, jump=jump)
    vis_frame = None
    if visibility is not None:
        v = np.asarray(visibility)[:, LIMB_LANDMARKS].mean(axis=1)
        if len(v) != T:      # pose and motion at different rates: resample by time
            v = np.interp(np.arange(T) / T, np.arange(len(v)) / len(v), v)
        vis_frame = v
        flags["low_visibility"] = v < THRESH["visibility"]

    jnames = [model.joint(i + 1).name for i in range(model.njnt - 1)]
    limit_joints = {}
    for j in np.where(np.any(margin < THRESH["limit_margin"], axis=0))[0]:
        limit_joints[jnames[j]] = int(np.sum(margin[:, j] < THRESH["limit_margin"]))
    return dict(
        frames=T, fps=float(fps), thresholds=THRESH,
        flags={k: _ranges(np.where(v)[0]) for k, v in flags.items()},
        counts={k: int(np.sum(v)) for k, v in flags.items()},
        limit_joints=limit_joints,
        series=dict(max_penetration_m=np.round(pen, 4).tolist(),
                    max_joint_speed=np.round(jspeed, 3).tolist(),
                    foot_speed_l=np.round(foot_v[:, 0], 3).tolist(),
                    foot_speed_r=np.round(foot_v[:, 1], 3).tolist(),
                    visibility=None if vis_frame is None else np.round(vis_frame, 3).tolist()),
    )
