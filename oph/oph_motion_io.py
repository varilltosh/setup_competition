"""
File schemas of the pipeline and their validation (used by the platform API, the workers and the tests).

  pose   (video_to_pose.py)   poses (T,33,3) MediaPipe world landmarks [m], fps (scalar > 0),
                              optional visibility (T,33) in [0,1], video (str)
  motion (motions.py, training reference; the schema SB3 env, mjlab conversion and evaluation read)
                              qpos (T,36) = [root xyz, root quat wxyz, 29 joints], qvel (T,35), fps (scalar > 0),
                              optional video_offset_s, stance_scale, contacts (T,2), source, clean_params, edit_meta
  mjlab_motion (unitree_rl_mjlab csv_to_npz, what mjlab trains on)
                              joint_pos (T,29), joint_vel (T,29), body_pos_w (T,B,3), body_quat_w (T,B,4),
                              body_lin_vel_w (T,B,3), body_ang_vel_w (T,B,3), fps

validate_npz(path) -> (kind, info) or raises SchemaError with every problem listed.
"""
import io
import os
import re
import json

import numpy as np

NQ, NV, NJ, N_LANDMARKS = 36, 35, 29, 33


class SchemaError(ValueError):
    def __init__(self, problems, kind=None):
        self.problems = list(problems)
        self.kind = kind
        super().__init__("; ".join(self.problems))


def _scalar(v):
    a = np.asarray(v)
    return float(a.reshape(-1)[0]) if a.size >= 1 else float("nan")


def detect_kind(keys):
    keys = set(keys)
    if "qpos" in keys:
        return "motion"
    if "poses" in keys:
        return "pose"
    if "joint_pos" in keys and "body_pos_w" in keys:
        return "mjlab_motion"
    return None


def validate_arrays(d, expect=None):
    """d: mapping name -> array. expect: None (auto) or 'pose'/'motion'/'mjlab_motion'. Returns (kind, info)."""
    kind = detect_kind(d.keys())
    p = []
    if kind is None:
        raise SchemaError([f"unknown file: keys {sorted(d.keys())}; expected a pose file (poses, fps), "
                           f"a motion file (qpos, qvel, fps) or an mjlab motion (joint_pos, body_pos_w, ...)"])
    if expect and kind != expect:
        raise SchemaError([f"expected a {expect} file but this looks like a {kind} file (keys {sorted(d.keys())})"], kind)
    if "fps" not in d:
        p.append("missing key 'fps'")
        fps = float("nan")
    else:
        fps = _scalar(d["fps"])
        if not np.isfinite(fps) or fps <= 0 or fps > 1000:
            p.append(f"fps must be a positive number, got {fps}")
    info = dict(kind=kind, fps=fps)

    def arr(name, ndim, tail):
        if name not in d:
            p.append(f"missing key '{name}'")
            return None
        a = np.asarray(d[name])
        if a.dtype.kind not in "fiu":
            p.append(f"'{name}' must be numeric, got dtype {a.dtype}")
            return None
        if a.ndim != ndim or tuple(a.shape[1:]) != tuple(tail):
            want = "(T, " + ", ".join(str(t) for t in tail) + ")"
            p.append(f"'{name}' must have shape {want}, got {a.shape}")
            return None
        if not np.all(np.isfinite(a)):
            p.append(f"'{name}' contains NaN/inf")
        return a

    if kind == "pose":
        P = arr("poses", 3, (N_LANDMARKS, 3))
        if P is not None:
            info["frames"] = int(P.shape[0])
            if P.shape[0] < 2:
                p.append("need at least 2 frames")
        if "visibility" in d:
            V = arr("visibility", 2, (N_LANDMARKS,))
            if V is not None and P is not None and V.shape[0] != P.shape[0]:
                p.append(f"visibility has {V.shape[0]} frames, poses {P.shape[0]}")
    elif kind == "motion":
        Q = arr("qpos", 2, (NQ,))
        V = arr("qvel", 2, (NV,))
        if Q is not None:
            info["frames"] = int(Q.shape[0])
            if Q.shape[0] < 2:
                p.append("need at least 2 frames")
            qn = np.linalg.norm(Q[:, 3:7], axis=1)
            if np.any(np.abs(qn - 1.0) > 1e-3):
                p.append(f"root quaternion qpos[:,3:7] not unit length (max |norm-1| = {np.abs(qn - 1).max():.3g})")
            if np.any(Q[:, 2] < 0.2) or np.any(Q[:, 2] > 2.0):
                p.append(f"pelvis height qpos[:,2] out of range 0.2..2.0 m ({Q[:, 2].min():.2f}..{Q[:, 2].max():.2f})")
        if Q is not None and V is not None and Q.shape[0] != V.shape[0]:
            p.append(f"qpos has {Q.shape[0]} frames, qvel {V.shape[0]}")
        if "contacts" in d:
            C = np.asarray(d["contacts"])
            if Q is not None and (C.ndim != 2 or C.shape[0] != Q.shape[0]):
                p.append(f"'contacts' must be (T, 2), got {C.shape}")
        if "video_offset_s" in d:
            info["video_offset_s"] = _scalar(d["video_offset_s"])
    else:
        J = arr("joint_pos", 2, (NJ,))
        arr("joint_vel", 2, (NJ,))
        BP = np.asarray(d.get("body_pos_w", np.zeros((0, 0, 3))))
        if BP.ndim != 3 or BP.shape[-1] != 3:
            p.append(f"'body_pos_w' must be (T, B, 3), got {BP.shape}")
        else:
            arr("body_quat_w", 3, (BP.shape[1], 4))
            for k in ("body_lin_vel_w", "body_ang_vel_w"):
                arr(k, 3, (BP.shape[1], 3))
        if J is not None:
            info["frames"] = int(J.shape[0])
    if p:
        raise SchemaError(p, kind)
    if np.isfinite(fps) and info.get("frames"):
        info["duration_s"] = (info["frames"] - 1) / fps
    return kind, info


def load_npz(path_or_bytes):
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes
    try:
        with np.load(src, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except ValueError as e:      # object arrays need pickle: refuse, uploads are untrusted
        raise SchemaError([f"file contains Python objects (pickle) which are not accepted: {e}"])
    except Exception as e:
        raise SchemaError([f"not a readable .npz file: {e}"])


def validate_npz(path_or_bytes, expect=None):
    return validate_arrays(load_npz(path_or_bytes), expect)


def save_motion(path, qpos, qvel, fps, **extra):
    """Write a training-schema motion (validated first). Extra keys: scalars, arrays or dicts (stored as JSON)."""
    out = dict(qpos=np.asarray(qpos, np.float64), qvel=np.asarray(qvel, np.float64), fps=float(fps))
    for k, v in extra.items():
        if v is None:
            continue
        out[k] = json.dumps(v) if isinstance(v, (dict, list)) and not _is_numeric_list(v) else v
    validate_arrays(out, "motion")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return path


def _is_numeric_list(v):
    try:
        return np.asarray(v).dtype.kind in "fiub"
    except Exception:
        return False


def next_version_path(folder, stem="motion_corrected"):
    """motion_corrected_v1.npz, _v2, ... (never overwrites)."""
    n = 0
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            m = re.fullmatch(rf"{stem}_v(\d+)\.npz", f)
            if m:
                n = max(n, int(m.group(1)))
    return os.path.join(folder, f"{stem}_v{n + 1}.npz"), n + 1


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
