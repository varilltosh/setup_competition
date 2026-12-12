"""
Pipeline 1: video -> pose -> G1 reference motion, as one function (used by the extract worker and the smoke test).

  run_extract(video, out_dir, start_s=None, end_s=None, fps=50, stance_scale=1.0, backend="mediapipe")

Writes into out_dir (the project folder layout of the platform):
  input/video_norm.mp4      H.264, even dims, constant fps, trimmed
  poses/pose.npz            (T,33,3) MediaPipe world landmarks + visibility + fps
  poses/pose_check.mp4      skeleton overlay
  motions/motion_raw.npz    qpos, qvel, fps, video_offset_s, stance_scale, source
  motions/quality.json      reports of motions.py (limb match, feet width, static balance, open loop) + per-frame flags
  motions/preview.mp4       dancer | robot (headless)

Pose backends (BACKENDS): "mediapipe" (default, what the repo code uses) and "gvhmr_gmr" (STUB, see below).

CLI:  python oph_extract.py --video data/dancevideo_14s.mp4 --out /tmp/proj [--fps 50] [--stance-scale 1.0]
"""
import os
import json
import time
import shutil
import subprocess

import numpy as np

from oph_paths import setup_headless_gl

setup_headless_gl()


# ===============================================================
# Pose backends
# ===============================================================
class PoseBackend:
    """Interface. produces = "pose" (MediaPipe-like landmarks, retargeted by motions.retarget) or "motion" (the backend
    retargets itself and returns qpos/qvel/fps for the menagerie G1)."""
    name = "base"
    produces = "pose"

    @classmethod
    def available(cls):
        return True, ""

    def extract(self, video, pose_out, check_out, progress=None, log=print):
        raise NotImplementedError


class MediaPipeBackend(PoseBackend):
    name = "mediapipe"
    produces = "pose"

    @classmethod
    def available(cls):
        try:
            import mediapipe  # noqa: F401
            return True, ""
        except ImportError as e:
            return False, f"mediapipe not installed in this image ({e})"

    def extract(self, video, pose_out, check_out, progress=None, log=print):
        from video_to_pose import extract_poses
        return extract_poses(video, pose_out, check_out, progress=progress, log=log)


class GvhmrGmrBackend(PoseBackend):
    """STUB / NOT IMPLEMENTED: GVHMR (zju3dv/GVHMR, world-grounded SMPL-X from video) + GMR (YanjieZe/GMR, SMPL-X ->
    Unitree G1 retargeting). This is how the E002 references (motions/*_gmr_*.npz) were made outside this repo.
    It is not wired up because GVHMR needs the SMPL/SMPL-X body models, which require a registration and cannot be
    downloaded at image build time.
    To add it: build an image with GVHMR@ee960bb + GMR@25f56db, mount the body models at $SMPLX_MODELS_DIR, run
    GVHMR demo -> SMPL-X params, GMR -> G1 qpos at 50 fps, then return qpos/qvel/fps here (produces = "motion")."""
    name = "gvhmr_gmr"
    produces = "motion"

    @classmethod
    def available(cls):
        return False, ("GVHMR+GMR backend is a stub: needs SMPL-X body models (registration) and a GVHMR image; "
                       "use the mediapipe backend")

    def extract(self, video, pose_out, check_out, progress=None, log=print):
        raise NotImplementedError(self.available()[1])


BACKENDS = {b.name: b for b in (MediaPipeBackend, GvhmrGmrBackend)}


def backends_info():
    return {n: dict(available=b.available()[0], reason=b.available()[1], produces=b.produces)
            for n, b in BACKENDS.items()}


# ===============================================================
# Video normalisation
# ===============================================================
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_video(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path} (unsupported codec or not a video)")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = dict(fps=float(fps), frames=n, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                duration_s=float(n / fps) if fps else 0.0)
    cap.release()
    return info


def normalize_video(src, dst, fps=50.0, start_s=None, end_s=None):
    """H.264 (yuv420p), even width/height, constant fps, optional trim [start_s, end_s). Same idea as video_utils.to_h264,
    plus trim and constant frame rate (MediaPipe timing assumes a constant rate)."""
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error"]
    if start_s:
        cmd += ["-ss", f"{float(start_s):.3f}"]
    cmd += ["-i", src]
    if end_s:
        cmd += ["-t", f"{float(end_s) - float(start_s or 0.0):.3f}"]
    cmd += ["-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-vf", f"fps={float(fps):g},scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-movflags", "+faststart", dst]
    subprocess.run(cmd, check=True)
    return probe_video(dst)


# ===============================================================
# The pipeline
# ===============================================================
class _Stages:
    """Maps per-stage progress to one 0..100 number."""
    WEIGHTS = [("normalize", 5), ("pose", 45), ("retarget", 30), ("reports", 8), ("preview", 12)]

    def __init__(self, cb):
        self.cb = cb
        self.base = {}
        acc = 0
        for n, w in self.WEIGHTS:
            self.base[n] = (acc, w)
            acc += w

    def __call__(self, stage):
        b, w = self.base[stage]

        def f(done, total):
            if self.cb:
                self.cb(min(100.0, b + w * (done / max(total, 1))), stage)
        return f


def run_extract(video, out_dir, start_s=None, end_s=None, fps=50.0, stance_scale=1.0, backend="mediapipe",
                progress=None, log=print, preview=True):
    import mujoco
    import motions as M
    from oph_quality import quality_flags
    from oph_motion_io import save_motion, file_sha256
    from oph_render import render_panels, VideoPanel, MotionPanel

    t0 = time.time()
    st = _Stages(progress)
    B = BACKENDS.get(backend)
    if B is None:
        raise ValueError(f"unknown backend {backend!r}; choose from {list(BACKENDS)}")
    ok, why = B.available()
    if not ok:
        raise RuntimeError(why)
    d_in, d_pose, d_mot = (os.path.join(out_dir, x) for x in ("input", "poses", "motions"))
    for d in (d_in, d_pose, d_mot):
        os.makedirs(d, exist_ok=True)

    log(f"[1/5] normalising video (fps {fps:g}, trim {start_s}..{end_s})")
    st("normalize")(0, 1)
    src_info = probe_video(video)
    norm = os.path.join(d_in, "video_norm.mp4")
    vinfo = normalize_video(video, norm, fps, start_s, end_s)
    if vinfo["frames"] < 10:
        raise RuntimeError(f"video too short after trimming ({vinfo['frames']} frames)")
    st("normalize")(1, 1)
    log(f"      source {src_info['width']}x{src_info['height']} {src_info['fps']:.2f} fps {src_info['duration_s']:.1f} s"
        f" -> {vinfo['width']}x{vinfo['height']} {vinfo['fps']:.2f} fps, {vinfo['frames']} frames")

    log(f"[2/5] pose estimation ({B.name})")
    pose_file = os.path.join(d_pose, "pose.npz")
    pose_stats = B().extract(norm, pose_file, os.path.join(d_pose, "pose_check.mp4"), progress=st("pose"), log=log)

    log(f"[3/5] retargeting to G1 (stance scale {stance_scale})")
    qpos, qvel, mfps, human, Bones = M.retarget(pose_file, stance_scale=stance_scale, progress=st("retarget"), log=log)
    raw = os.path.join(d_mot, "motion_raw.npz")
    source = dict(video=os.path.relpath(norm, out_dir), video_sha256=file_sha256(norm), backend=B.name,
                  trim=[start_s, end_s], fps=fps, stance_scale=stance_scale)
    save_motion(raw, qpos, qvel, mfps, video_offset_s=0.0, stance_scale=float(stance_scale), source=source)
    log(f"      saved {raw}: qpos {qpos.shape}, {mfps:.1f} fps")

    log("[4/5] quality reports")
    model = mujoco.MjModel.from_xml_path(M.SCENE)
    rep = dict(frames=int(len(qpos)), fps=float(mfps), source=source, pose=pose_stats, bone_lengths_m={k: round(v, 4) for k, v in Bones.items()},
               pelvis_height_m=[float(qpos[:, 2].min()), float(qpos[:, 2].max())])
    rep["feet_width"] = M.feet_width_report(model, qpos)
    st("reports")(1, 4)
    rep["limb_direction_match"] = M.check_quality(model, qpos, human, Bones)
    st("reports")(2, 4)
    rep["static_balance"] = M.static_balance_test(model, qpos)
    fell = M.open_loop_test(model, M.Motion(raw))
    dur = (len(qpos) - 1) / mfps
    rep["open_loop"] = dict(survived=fell is None, fell_at_s=fell, duration_s=dur)
    log("Open-loop playback: " + (f"survived all {dur:.1f} s" if fell is None else f"FELL after {fell:.2f} s of {dur:.1f} s"))
    st("reports")(3, 4)
    vis = np.load(pose_file)["visibility"]
    rep["flags"] = quality_flags(model, qpos, mfps, vis)
    st("reports")(4, 4)
    log("      per-frame flags: " + ", ".join(f"{k} {v}" for k, v in rep["flags"]["counts"].items()))
    with open(os.path.join(d_mot, "quality.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)

    if preview:
        log("[5/5] rendering preview (dancer | robot)")
        render_panels(os.path.join(d_mot, "preview.mp4"),
                      [VideoPanel(norm, 0.0, "dancer"), MotionPanel(qpos, mfps, model, "G1 reference")],
                      dur, fps=min(30.0, mfps), progress=st("preview"))
    if progress:
        progress(100.0, "done")
    log(f"done in {time.time() - t0:.0f} s")
    return dict(motion=raw, pose=pose_file, quality=rep, video=norm, seconds=time.time() - t0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Pipeline 1: video -> pose.npz -> motion_raw.npz + reports + preview")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True, help="project folder (input/, poses/, motions/ are created)")
    ap.add_argument("--start", type=float, default=None, help="trim start [s]")
    ap.add_argument("--end", type=float, default=None, help="trim end [s]")
    ap.add_argument("--fps", type=float, default=50.0, help="constant frame rate of the normalised video/motion")
    ap.add_argument("--stance-scale", type=float, default=1.0, help="as motions.py --stance-scale")
    ap.add_argument("--backend", default="mediapipe", choices=list(BACKENDS))
    ap.add_argument("--no-preview", action="store_true")
    a = ap.parse_args()
    r = run_extract(a.video, a.out, a.start, a.end, a.fps, a.stance_scale, a.backend,
                    progress=lambda p, s: None, preview=not a.no_preview)
    print(json.dumps({k: v for k, v in r.items() if k != "quality"}, indent=1))
