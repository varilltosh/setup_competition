"""Pipeline 1 jobs (queue "extract", or "extract_gvhmr" for the GVHMR+GMR backend in its own image): video -> pose ->
motion_raw (oph_extract.run_extract), and retarget of an
uploaded pose file (pose.npz from MediaPipe) -> motion_raw."""
import os
import json

import numpy as np

from oph_common import paths, s3sync


def run_extract(ctx, job):
    p = job["params"]
    pid = job["project_id"]
    proj = paths.project_dir(pid)
    video = paths.safe_join(proj, p["video"])
    from oph_extract import run_extract as extract
    res = extract(video, proj, start_s=p.get("start_s"), end_s=p.get("end_s"), fps=float(p.get("fps", 50)),
                  stance_scale=float(p.get("stance_scale", 1.0)), backend=p.get("backend", "mediapipe"),
                  backend_options=dict(moving_cam=bool(p.get("moving_cam")), f_mm=p.get("f_mm")),
                  progress=lambda pct, stage: (ctx.check_cancel(), ctx.progress(pct, stage)), log=ctx.log)
    q = res["quality"]
    s3sync.upload([res["motion"], os.path.join(proj, "motions", "quality.json")], pid, "motions", ctx.log)
    files = dict(motion="motions/motion_raw.npz", pose="poses/pose.npz", pose_check="poses/pose_check.mp4",
                 preview="motions/preview.mp4", video_norm="input/video_norm.mp4", quality="motions/quality.json")
    return dict({k: v for k, v in files.items() if os.path.exists(os.path.join(proj, v))},
                summary=dict(frames=q["flags"]["frames"], flags=q["flags"]["counts"],
                             static_balance=f"{q['static_balance']['ok']}/{q['static_balance']['n']}",
                             open_loop=q["open_loop"], feet_width_median_m=q["feet_width"]["median_m"]),
                seconds=res["seconds"])


def run_retarget(ctx, job):
    """Uploaded pose file (validated by the API) -> motions/motion_raw.npz + quality.json (+ preview if a video exists)."""
    import mujoco
    import motions as M
    from oph_quality import quality_flags
    from oph_motion_io import save_motion, file_sha256
    p = job["params"]
    pid = job["project_id"]
    proj = paths.project_dir(pid)
    pose = paths.safe_join(proj, p["pose"])
    ctx.log(f"retargeting uploaded pose file {p['pose']} (stance scale {p.get('stance_scale', 1.0)})")
    qpos, qvel, fps, human, B = M.retarget(pose, stance_scale=float(p.get("stance_scale", 1.0)),
                                           progress=lambda d, t: (ctx.check_cancel(), ctx.progress(80 * d / t, "retarget")),
                                           log=ctx.log)
    out = os.path.join(proj, "motions", "motion_raw.npz")
    save_motion(out, qpos, qvel, fps, video_offset_s=0.0, stance_scale=float(p.get("stance_scale", 1.0)),
                source=dict(pose=p["pose"], pose_sha256=file_sha256(pose), backend="uploaded pose"))
    model = mujoco.MjModel.from_xml_path(M.SCENE)
    vis = np.load(pose)
    rep = dict(source=dict(pose=p["pose"]), feet_width=M.feet_width_report(model, qpos),
               limb_direction_match=M.check_quality(model, qpos, human, B),
               static_balance=M.static_balance_test(model, qpos),
               flags=quality_flags(model, qpos, fps, vis["visibility"] if "visibility" in vis.files else None))
    fell = M.open_loop_test(model, M.Motion(out))
    rep["open_loop"] = dict(survived=fell is None, fell_at_s=fell, duration_s=(len(qpos) - 1) / fps)
    with open(os.path.join(proj, "motions", "quality.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    ctx.progress(90, "preview")
    video = os.path.join(proj, "input", "video_norm.mp4")
    from oph_render import render_panels, VideoPanel, MotionPanel
    render_panels(os.path.join(proj, "motions", "preview.mp4"),
                  [VideoPanel(video if os.path.exists(video) else None, 0.0, "dancer"),
                   MotionPanel(qpos, fps, model, "G1 reference")], (len(qpos) - 1) / fps, fps=min(30.0, fps))
    return dict(motion="motions/motion_raw.npz", quality="motions/quality.json", preview="motions/preview.mp4")
