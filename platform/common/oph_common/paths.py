"""
Project folder layout on the data volume (every backend service mounts it at /data):

  /data/projects/<pid>/
      input/video.<ext>, video_norm.mp4
      poses/pose.npz, pose_check.mp4
      motions/motion_raw.npz, quality.json, preview.mp4,
              motion_corrected.npz (latest), motion_corrected_v<N>.npz (+ .json edit notes), draft.json,
              uploaded_<name>.npz, mjlab/<name>.npz
      policies/<name>/policy.onnx, policy.json        (uploaded policies)
      train/<run_id>/config.json, logs/, checkpoints/ (mjlab) or sb3/ (SB3), exports/<ckpt>/, motion_mjlab.npz,
                     policy.onnx, policy.json, parity.md (final export)
      eval/<eval_id>/report.json, report.md, episodes.csv, dr_breakdown.md, videos/*.mp4
  /data/jobs/<job_id>/log.txt, metrics.jsonl
  /data/uploads/<upload_id>.part (+ .json)
"""
import os
import re

from . import config

SAFE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def project_dir(pid, *parts):
    if not SAFE.match(pid):
        raise ValueError("bad project id")
    return os.path.join(config.DATA_ROOT, "projects", pid, *parts)


def safe_join(base, rel):
    """Join a user-supplied relative path below base; refuses traversal (.., absolute, symlink escape)."""
    p = os.path.realpath(os.path.join(base, rel))
    b = os.path.realpath(base)
    if p != b and not p.startswith(b + os.sep):
        raise ValueError("path outside the project")
    return p


def safe_name(name):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name or "").strip("._")[:100]
    if not name:
        raise ValueError("empty name")
    return name


def uploads_dir():
    d = os.path.join(config.DATA_ROOT, "uploads")
    os.makedirs(d, exist_ok=True)
    return d
