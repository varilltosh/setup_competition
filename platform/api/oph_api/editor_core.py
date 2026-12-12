"""
Server side of the pose-correction editor (Pipeline 2), on the same menagerie G1 model the motions use:
IK re-solve for dragged end-effectors, smoothing (Savitzky-Golay, as motions.py), left/right mirror, floor fit,
validation (static balance, open-loop playback, per-frame flags) and saving corrected versions.
"""
import os
import json
import tempfile
import functools

import numpy as np

from oph_paths import setup_headless_gl

setup_headless_gl()
import mujoco  # noqa: E402
import motions as M  # noqa: E402

LEFT_RIGHT_NEGATE = ("hip_roll", "hip_yaw", "ankle_roll", "shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw")
WAIST_NEGATE = ("waist_yaw_joint", "waist_roll_joint")


@functools.lru_cache(maxsize=1)
def model():
    return mujoco.MjModel.from_xml_path(M.SCENE)


def joint_names():
    m = model()
    return [m.joint(i).name for i in range(1, m.njnt)]


def as_qpos(q):
    q = np.asarray(q, dtype=np.float64)
    m = model()
    if q.ndim != 2 or q.shape[1] != m.nq:
        raise ValueError(f"qpos must be (T, {m.nq}), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("qpos contains NaN/inf")
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    return q


def ik_frame(q, targets, pinned=(), iters=60, move_root=False, target_w=1.0, pin_w=0.6):
    """q: (nq,) pose. targets: {body: [x, y, z] world}. pinned: bodies that keep their current world position.
    Damped least squares (as motions.solve_ik), joint limits respected. Root stays fixed unless move_root."""
    m = model()
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    pins = {b: d.body(b).xpos.copy() for b in pinned if b not in targets}
    jac = np.zeros((3, m.nv))
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    cols = slice(0, m.nv) if move_root else slice(6, m.nv)
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        rows, errs = [], []
        for b, tgt in list(targets.items()) + list(pins.items()):
            w = target_w if b in targets else pin_w
            bid = m.body(b).id
            mujoco.mj_jacBody(m, d, jac, None, bid)
            rows.append(w * jac[:, cols].copy())
            errs.append(w * (np.asarray(tgt, float) - d.xpos[bid]))
        J, e = np.vstack(rows), np.concatenate(errs)
        n = J.shape[1]
        dq_c = np.linalg.solve(J.T @ J + 1e-2 * np.eye(n), J.T @ e)
        dq = np.zeros(m.nv)
        dq[cols] = dq_c
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
        d.qpos[7:] = np.clip(d.qpos[7:], lo, hi)
        if np.linalg.norm(e) < 1e-4:
            break
    mujoco.mj_kinematics(m, d)
    err = {b: float(np.linalg.norm(np.asarray(t, float) - d.body(b).xpos)) for b, t in targets.items()}
    return d.qpos.copy(), err


def body_positions(q, bodies):
    m = model()
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    return {b: d.body(b).xpos.tolist() for b in bodies}


def smooth(q, window=9, order=3, start=0, end=None):
    from scipy.signal import savgol_filter
    q = as_qpos(q).copy()
    end = len(q) - 1 if end is None else int(end)
    a, b = max(0, int(start)), min(len(q) - 1, end)
    seg = q[a:b + 1]
    w = int(window) | 1
    if len(seg) < w:
        raise ValueError(f"range has {len(seg)} frames, smoothing window is {w}")
    order = min(int(order), w - 1)
    seg[:, 7:] = savgol_filter(seg[:, 7:], w, order, axis=0)
    seg[:, 3:7] = savgol_filter(seg[:, 3:7], w, order, axis=0)
    seg[:, 0:3] = savgol_filter(seg[:, 0:3], w, order, axis=0)
    seg[:, 3:7] /= np.linalg.norm(seg[:, 3:7], axis=1, keepdims=True)
    q[a:b + 1] = seg
    return q


def mirror(q, start=0, end=None):
    """Mirror left <-> right (reflection through the robot's sagittal plane = world XZ plane)."""
    q = as_qpos(q).copy()
    names = joint_names()
    idx = {n: 7 + i for i, n in enumerate(names)}
    end = len(q) - 1 if end is None else int(end)
    seg = q[int(start):end + 1].copy()
    out = seg.copy()
    for n, i in idx.items():
        if n.startswith("left_"):
            j = idx["right_" + n[5:]]
            sign = -1.0 if any(k in n for k in LEFT_RIGHT_NEGATE) else 1.0
            out[:, i], out[:, j] = sign * seg[:, j], sign * seg[:, i]
        elif n in WAIST_NEGATE:
            out[:, i] = -seg[:, i]
    out[:, 1] = -seg[:, 1]                        # root y
    out[:, 4] = -seg[:, 4]                        # quat (w, x, y, z) reflected through XZ: (w, -x, y, -z)
    out[:, 6] = -seg[:, 6]
    lo, hi = model().jnt_range[1:, 0], model().jnt_range[1:, 1]
    out[:, 7:] = np.clip(out[:, 7:], lo, hi)
    q[int(start):end + 1] = out
    return q


def refloor(q, fps):
    return M.floor_and_velocities(model(), q, fps)


def flags(q, fps, visibility=None):
    from oph_quality import quality_flags
    return quality_flags(model(), as_qpos(q), fps, visibility)


def validate(q, fps, visibility=None):
    q = as_qpos(q)
    m = model()
    _, qvel = M.floor_and_velocities(m, q, fps, floor=False)
    res = dict(static_balance=M.static_balance_test(m, q))
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m.npz")
        np.savez(p, qpos=q, qvel=qvel, fps=fps)
        mot = M.Motion(p)
        fell = M.open_loop_test(m, mot)
    res["open_loop"] = dict(survived=fell is None, fell_at_s=fell, duration_s=(len(q) - 1) / fps)
    res["flags"] = flags(q, fps, visibility)
    res["feet_width"] = {k: v for k, v in M.feet_width_report(m, q).items() if k != "per_frame"}
    return res


def skeleton_overlay(q, pose_file, stance_scale=1.0):
    """MediaPipe skeleton rescaled to robot bones (the IK targets of motions.py), anchored at the robot's mid-hip of
    each frame -> (T, 12, 3) world points for the editor overlay. None if frame counts differ."""
    raw = np.load(pose_file)
    human = M.mp_to_mujoco(raw["poses"])
    if len(human) != len(q):
        return None
    m = model()
    B = M.robot_bone_lengths(m)
    d = mujoco.MjData(m)
    names = [n for n, _, _ in M.KEYPOINTS]
    out = np.zeros((len(q), len(names), 3))
    for t in range(len(q)):
        d.qpos[:] = q[t]
        mujoco.mj_kinematics(m, d)
        anchor = (d.body("left_hip_pitch_link").xpos + d.body("right_hip_pitch_link").xpos) / 2
        T = M.rescale_skeleton(human[t], B, stance_scale)
        out[t] = [anchor + T[n] for n in names]
    return dict(names=names, points=np.round(out, 4).tolist(),
                bones=[["l_hip", "r_hip"], ["l_shoulder", "r_shoulder"], ["l_hip", "l_shoulder"],
                       ["r_hip", "r_shoulder"], ["l_hip", "l_knee"], ["l_knee", "l_ankle"], ["r_hip", "r_knee"],
                       ["r_knee", "r_ankle"], ["l_shoulder", "l_elbow"], ["l_elbow", "l_wrist"],
                       ["r_shoulder", "r_elbow"], ["r_elbow", "r_wrist"]])


def save_corrected(folder, q, fps, video_offset_s=0.0, note="", edits=None, refloor_=False, source=None):
    from oph_motion_io import save_motion, next_version_path, file_sha256
    q = as_qpos(q)
    q, qvel = M.floor_and_velocities(model(), q, fps, floor=refloor_)
    path, v = next_version_path(folder)
    meta = dict(version=v, note=note, source=source, refloored=refloor_, edits=edits or [])
    save_motion(path, q, qvel, fps, video_offset_s=float(video_offset_s), edit_meta=meta)
    latest = os.path.join(folder, "motion_corrected.npz")
    save_motion(latest, q, qvel, fps, video_offset_s=float(video_offset_s), edit_meta=meta)
    fl = flags(q, fps)
    with open(path.replace(".npz", ".json"), "w") as f:
        json.dump(dict(meta, sha256=file_sha256(path), frames=len(q), fps=fps, flags=fl["counts"]), f, indent=1)
    return dict(path=path, version=v, latest=latest, flags=fl["counts"])
