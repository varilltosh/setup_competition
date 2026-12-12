"""
Headless side-by-side videos (no window, no mujoco.viewer): dancer | robot | reference ...

  render_panels(out, panels, duration, fps)    panels = [VideoPanel(...), MotionPanel(...), ...]

Every panel is asked for its frame at clip time t, so panels with different frame rates stay in sync
(video at 30 fps, policy rollout at 50 fps, reference at its own fps). Output is H.264 (browser-playable).

CLI (replaces the external ref/preview.py the old docs mention):
  python oph_render.py --video data/brazil_dance.mp4 --motion videos/rollout.npz --motion motions/ref.npz \
      --labels dancer "policy (sim)" reference --model eval/models/mjlab_g1/scene.xml --out videos/x.mp4
"""
import os

from oph_paths import setup_headless_gl, G1_SCENE

setup_headless_gl()
import numpy as np  # noqa: E402
import mujoco  # noqa: E402

# Panel size: $OPH_RENDER_SIZE ("WxH"); default 360x640 with EGL (GPU), 240x426 with OSMesa (software, ~2.3x fewer pixels)
_default = "360x640" if os.environ.get("MUJOCO_GL") == "egl" else "240x426"
W, H = (int(x) for x in os.environ.get("OPH_RENDER_SIZE", _default).lower().split("x"))


def _label(img, txt):
    import cv2
    if txt:
        fs = 0.7 * W / 360
        cv2.putText(img, txt, (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4)
        cv2.putText(img, txt, (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    return img


class VideoPanel:
    """A video file; clip time t shows video time t + offset_s. Black when out of range / missing."""

    def __init__(self, path, offset_s=0.0, label="dancer"):
        import cv2
        self.label = label
        self.offset = float(offset_s)
        self.cap = cv2.VideoCapture(path) if path and os.path.exists(path) else None
        self.fps = (self.cap.get(cv2.CAP_PROP_FPS) or 30.0) if self.cap else 30.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.cap else 0
        self._next = 0        # next frame index the decoder will return (sequential reads are much faster)
        self._last = None

    def frame(self, t):
        import cv2
        if self.cap is None:
            return _label(np.zeros((H, W, 3), np.uint8), self.label)
        k = int(round((t + self.offset) * self.fps))
        if k < 0 or k >= self.n:
            return _label(np.zeros((H, W, 3), np.uint8), self.label)
        if self._last is not None and k == self._next - 1:
            img = self._last
        else:
            if k != self._next:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, img = self.cap.read()
            self._next = k + 1
            if not ok:
                return _label(np.zeros((H, W, 3), np.uint8), self.label)
            self._last = img
        return _label(cv2.resize(img, (W, H)), self.label)

    def close(self):
        if self.cap is not None:
            self.cap.release()


class MotionPanel:
    """A robot posed from a qpos trajectory (T, nq) at `fps` (linear interp, normalised quaternion), rendered with
    `model` (an MjModel or an XML path). Camera follows the pelvis and looks at the robot's front, using the heading
    of the first frame (fixed during the clip, so turns in the dance stay visible)."""

    def __init__(self, qpos, fps, model=None, label="robot", rgba=None, start_s=0.0):
        self.model = model if isinstance(model, mujoco.MjModel) else mujoco.MjModel.from_xml_path(model or G1_SCENE)
        m = self.model
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, W)
        m.vis.global_.offheight = max(m.vis.global_.offheight, H)
        if rgba is not None:
            m.geom_rgba[m.geom_bodyid > 0] = rgba
        self.data = mujoco.MjData(m)
        self.r = mujoco.Renderer(m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.qpos = np.asarray(qpos, np.float64)
        w, x, y, z = self.qpos[0, 3:7]
        yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 180 + yaw, -5, 3.0
        self.fps = float(fps)
        self.start = float(start_s)
        self.label = label

    def pose(self, t):
        f = np.clip((t - self.start) * self.fps, 0, len(self.qpos) - 1)
        i = int(np.floor(f))
        j = min(i + 1, len(self.qpos) - 1)
        a = f - i
        q = (1 - a) * self.qpos[i] + a * self.qpos[j]
        q[3:7] /= np.linalg.norm(q[3:7])
        return q

    def frame(self, t):
        import cv2
        self.data.qpos[:] = self.pose(t)
        mujoco.mj_forward(self.model, self.data)
        self.cam.lookat[:] = [self.data.qpos[0], self.data.qpos[1], 0.6]
        self.r.update_scene(self.data, self.cam)
        return _label(cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR), self.label)

    def close(self):
        self.r.close()


def render_panels(out, panels, duration, fps=30.0, progress=None):
    """Write an H.264 mp4 with the panels side by side for clip time 0..duration."""
    import cv2
    from video_utils import to_h264
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    n = max(1, int(np.floor(duration * fps + 1e-9)) + 1)
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * len(panels), H))
    try:
        for k in range(n):
            t = k / fps
            vw.write(np.hstack([p.frame(t) for p in panels]))
            if progress is not None:
                progress(k + 1, n)
    finally:
        vw.release()
        for p in panels:
            p.close()
    to_h264(out)
    return out


def load_qpos_motion(path):
    d = np.load(path)
    off = float(d["video_offset_s"]) if "video_offset_s" in d.files else 0.0
    return d["qpos"], float(d["fps"]), off


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Render dancer video | motion npz panels side by side (headless)")
    ap.add_argument("--video", default=None, help="dancer video (left panel)")
    ap.add_argument("--motion", action="append", default=[], help="qpos npz (repeatable, one panel each)")
    ap.add_argument("--labels", nargs="*", default=None, help="one label per panel (video first)")
    ap.add_argument("--model", default=None, help="MJCF used to draw the robot (default menagerie G1)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    labels = list(a.labels or [])
    panels, dur, off = [], 0.0, 0.0
    motions = [load_qpos_motion(p) for p in a.motion]
    if motions:
        off = motions[-1][2]
    if a.video:
        panels.append(VideoPanel(a.video, off, labels.pop(0) if labels else "dancer"))
    for (q, f, _), p in zip(motions, a.motion):
        panels.append(MotionPanel(q, f, a.model, labels.pop(0) if labels else os.path.basename(p)))
        dur = max(dur, (len(q) - 1) / f)
    render_panels(a.out, panels, dur, a.fps)
    print(f"Saved {a.out}")
