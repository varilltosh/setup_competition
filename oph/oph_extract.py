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

Pose backends (BACKENDS): "mediapipe" (default, what the repo code uses) and "gvhmr_gmr" (worker-gvhmr image only).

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
    """GVHMR (zju3dv/GVHMR @ee960bb: world-grounded SMPL-X from video) + GMR (YanjieZe/GMR @25f56db: SMPL-X ->
    Unitree G1). This is how the E002 references (motions/*_gmr_*.npz) were made. Only available in the worker-gvhmr
    image (compose profile "gvhmr", NVIDIA GPU): GVHMR and GMR each run in their own Python env as subprocesses
    (tools/gvhmr_predict.py, tools/gmr_retarget.py) and this class resamples GMR's 30 fps output to the target fps.
    options: moving_cam (bool, estimate camera rotation with GVHMR's SimpleVO), f_mm (focal length, full-frame mm)."""
    name = "gvhmr_gmr"
    produces = "motion"
    CHECKPOINTS = ("gvhmr/gvhmr_siga24_release.ckpt", "body_models/smplx/SMPLX_NEUTRAL.npz")

    @classmethod
    def available(cls):
        home, gpy, mpy = (os.environ.get(k, "") for k in ("GVHMR_HOME", "GVHMR_PYTHON", "GMR_PYTHON"))
        if not (home and os.path.exists(gpy) and os.path.exists(mpy)):
            return False, "only in the worker-gvhmr image (set COMPOSE_PROFILES=gvhmr in .env; needs an NVIDIA GPU)"
        missing = [c for c in cls.CHECKPOINTS if not os.path.exists(os.path.join(home, "inputs", "checkpoints", c))]
        if missing:
            return False, f"GVHMR checkpoints missing in the image: {missing}"
        return True, ""

    @staticmethod
    def _run(cmd, cwd, log, on_line):
        """Run a step, stream its output to the job log, kill it if the job is cancelled (on_line raises)."""
        log("      $ " + " ".join(cmd))
        p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             env=dict(os.environ, PYTHONPATH="", PYTHONNOUSERSITE="1"))
        tail = []
        try:
            for line in p.stdout:
                line = line.rstrip()
                if not line:
                    continue
                tail = (tail + [line])[-30:]
                if not line.startswith("PROGRESS"):
                    log("      " + line[-400:])
                on_line(line)
            if p.wait() != 0:
                raise RuntimeError(f"{os.path.basename(cmd[1])} failed (exit {p.returncode}):\n" + "\n".join(tail[-12:]))
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def extract(self, video, work_dir, fps, progress=None, retarget_progress=None, log=print, options=None):
        """video (normalised) -> dict(qpos (T,36) at fps, fps, stats). work_dir is wiped (GVHMR caches by folder)."""
        o = options or {}
        home = os.environ["GVHMR_HOME"]
        tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
        shutil.rmtree(work_dir, ignore_errors=True)
        os.makedirs(work_dir)
        v30 = os.path.join(work_dir, "video_30fps.mp4")       # GVHMR treats every frame as 1/30 s
        normalize_video(video, v30, 30.0)
        prog = progress or (lambda d, t: None)
        prog(1, 10)
        steps = {"preprocess": 2, "predict": 8}
        cmd = [os.environ["GVHMR_PYTHON"], os.path.join(tools, "gvhmr_predict.py"), "--video", v30,
               "--out-dir", os.path.join(work_dir, "gvhmr")]
        if o.get("moving_cam"):
            cmd.append("--moving-cam")
        if o.get("f_mm"):
            cmd += ["--f-mm", str(int(o["f_mm"]))]
        self._run(cmd, home, log, lambda ln: ln.startswith("STAGE ") and prog(steps.get(ln.split()[1], 5), 10))
        prog(10, 10)
        pred = os.path.join(work_dir, "gvhmr", "hmr4d_results.pt")
        g1 = os.path.join(work_dir, "g1_30fps.npz")
        rprog = retarget_progress or (lambda d, t: None)

        def on_gmr(ln):
            if ln.startswith("PROGRESS "):
                d, t = ln.split()[1:3]
                rprog(int(d), int(t))
        self._run([os.environ["GMR_PYTHON"], os.path.join(tools, "gmr_retarget.py"), "--pred", pred, "--out", g1],
                  os.environ.get("GMR_HOME", home), log, on_gmr)
        z = np.load(g1)
        qpos = resample_qpos(z["qpos"], float(z["fps"]), fps)
        return dict(qpos=qpos, fps=float(fps),
                    stats=dict(backend=self.name, frames_30fps=int(len(z["qpos"])), frames=int(len(qpos)),
                               human_height_m=round(float(z["human_height_m"]), 3),
                               moving_cam=bool(o.get("moving_cam")), f_mm=o.get("f_mm")))


def resample_qpos(qpos, src_fps, dst_fps):
    """(T,36) qpos [xyz, quat wxyz, joints] from src_fps to dst_fps: linear for positions/joints, slerp for the root."""
    from scipy.spatial.transform import Rotation, Slerp
    n = len(qpos)
    t_src = np.arange(n) / src_fps
    t_dst = np.arange(0.0, t_src[-1] + 1e-9, 1.0 / dst_fps)
    out = np.empty((len(t_dst), qpos.shape[1]))
    for j in [0, 1, 2] + list(range(7, qpos.shape[1])):
        out[:, j] = np.interp(t_dst, t_src, qpos[:, j])
    rot = Rotation.from_quat(qpos[:, [4, 5, 6, 3]])          # wxyz -> xyzw
    out[:, [4, 5, 6, 3]] = Slerp(t_src, rot)(t_dst).as_quat()
    return out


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
                progress=None, log=print, preview=True, backend_options=None):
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

    pose_file = os.path.join(d_pose, "pose.npz")
    model = mujoco.MjModel.from_xml_path(M.SCENE)
    if B.produces == "motion":                     # the backend retargets itself (GVHMR + GMR)
        log(f"[2/5] human motion estimation ({B.name})")
        for f in (pose_file, os.path.join(d_pose, "pose_check.mp4")):   # a MediaPipe result of an earlier run
            if os.path.exists(f):                                          # would not match this motion
                os.remove(f)
        res = B().extract(norm, os.path.join(out_dir, "work", B.name), fps, progress=st("pose"),
                          retarget_progress=st("retarget"), log=log, options=backend_options)
        log("[3/5] G1 motion from GMR (already on the ground: GVHMR is world-grounded), velocities by finite differences")
        # floor=False: motions.py's floor step (made for MediaPipe) would sink GMR motions ~6 cm into the floor
        qpos, qvel = M.floor_and_velocities(model, res["qpos"], res["fps"], floor=False)
        mfps, human, Bones, pose_stats = res["fps"], None, None, res["stats"]
        stance_scale = 1.0
    else:
        log(f"[2/5] pose estimation ({B.name})")
        pose_stats = B().extract(norm, pose_file, os.path.join(d_pose, "pose_check.mp4"), progress=st("pose"), log=log)
        log(f"[3/5] retargeting to G1 (stance scale {stance_scale})")
        qpos, qvel, mfps, human, Bones = M.retarget(pose_file, stance_scale=stance_scale, progress=st("retarget"),
                                                    log=log)
    raw = os.path.join(d_mot, "motion_raw.npz")
    source = dict(video=os.path.relpath(norm, out_dir), video_sha256=file_sha256(norm), backend=B.name,
                  trim=[start_s, end_s], fps=fps, stance_scale=stance_scale, options=backend_options or {})
    save_motion(raw, qpos, qvel, mfps, video_offset_s=0.0, stance_scale=float(stance_scale), source=source)
    log(f"      saved {raw}: qpos {qpos.shape}, {mfps:.1f} fps")

    log("[4/5] quality reports")
    rep = dict(frames=int(len(qpos)), fps=float(mfps), source=source, pose=pose_stats,
               bone_lengths_m={k: round(v, 4) for k, v in Bones.items()} if Bones else None,
               pelvis_height_m=[float(qpos[:, 2].min()), float(qpos[:, 2].max())])
    rep["feet_width"] = M.feet_width_report(model, qpos)
    st("reports")(1, 4)
    # limb match compares against the MediaPipe skeleton; GVHMR/GMR has none (GMR's own IK is the retarget)
    rep["limb_direction_match"] = M.check_quality(model, qpos, human, Bones) if human is not None else None
    st("reports")(2, 4)
    rep["static_balance"] = M.static_balance_test(model, qpos)
    fell = M.open_loop_test(model, M.Motion(raw))
    dur = (len(qpos) - 1) / mfps
    rep["open_loop"] = dict(survived=fell is None, fell_at_s=fell, duration_s=dur)
    log("Open-loop playback: " + (f"survived all {dur:.1f} s" if fell is None else f"FELL after {fell:.2f} s of {dur:.1f} s"))
    st("reports")(3, 4)
    vis = np.load(pose_file)["visibility"] if human is not None else None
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
    return dict(motion=raw, pose=pose_file if os.path.exists(pose_file) else None, quality=rep, video=norm,
                seconds=time.time() - t0)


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
    ap.add_argument("--moving-cam", action="store_true", help="gvhmr_gmr: the camera moves (GVHMR SimpleVO)")
    ap.add_argument("--f-mm", type=int, default=None, help="gvhmr_gmr: full-frame focal length in mm")
    a = ap.parse_args()
    r = run_extract(a.video, a.out, a.start, a.end, a.fps, a.stance_scale, a.backend,
                    progress=lambda p, s: None, preview=not a.no_preview,
                    backend_options=dict(moving_cam=a.moving_cam, f_mm=a.f_mm))
    print(json.dumps({k: v for k, v in r.items() if k != "quality"}, indent=1))
