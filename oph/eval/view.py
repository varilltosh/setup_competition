"""
Watch a trained policy dance live in the interactive MuJoCo viewer (CPU MuJoCo, same physics/adapter as
eval/evaluate.py). Loops the clip: after the end, or 1.5 s after a fall, the robot is reset to the start.

Usage:
  tools/mjpy eval/view.py --policy artifacts/E002_brazil_default_s42_it30000 [--latency 0|1|2] [--speed 1.0]

  --latency N   delay the commands by N policy steps (N x 20 ms), like the eval's dr latency
  --speed       playback speed (1.0 = real time)
Viewer: drag to rotate, right-drag to pan, scroll to zoom, double-click a body to track it, Space pauses.
"""
import os
import sys
import time
import argparse
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402  (chdirs to the repo root)
import mujoco  # noqa: E402

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    sys.exit("eval/view.py needs a desktop (interactive viewer). Headless/containers: use eval/rollout.py + "
             "oph_render.py (videos) or the web UI.")
import mujoco.viewer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--motion", default=None)
    ap.add_argument("--latency", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()

    ad = E.make_adapter(a.policy, a.motion)
    env = ad.env
    m, d = env.model, env.data
    dt, fs = env.dt, env.frame_skip
    anchor = m.body(E.ANCHOR).id
    zero = np.zeros(m.nu)
    rng = np.random.default_rng(0)

    def reset():
        env.t = 0.0
        q, v = env.motion.get(0.0)
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(m, d)
        ad.reset()
        return deque([None] * (a.latency + 1), maxlen=a.latency + 1), None, None

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = anchor
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.5, -15, 140
        queue, prev, fall_t = reset()
        print(f"policy {a.policy} | clip {env.motion.duration:.1f} s | latency {a.latency * 20} ms | close the window to quit")
        while viewer.is_running():
            t0 = time.time()
            o = ad.obs(rng, False, zero)
            act = ad.act(o)
            ctrl = np.clip(ad.target(act, env.t + dt), env.jnt_lo, env.jnt_hi)
            queue.append(ctrl)
            applied = queue[0] if queue[0] is not None else (prev if prev is not None else d.qpos[7:].copy())
            prev = applied
            d.ctrl[:] = applied
            for _ in range(fs):
                mujoco.mj_step(m, d)
            env.t += dt
            ad.after_step(act)
            if fall_t is None:
                env._ref(env.t)
                rd = env.ref_data
                z_err = abs(d.xpos[anchor][2] - rd.xpos[anchor][2])
                up, up_ref = d.xmat[anchor].reshape(3, 3)[:, 2], rd.xmat[anchor].reshape(3, 3)[:, 2]
                if z_err > E.FALL_Z or np.arccos(np.clip(up @ up_ref, -1, 1)) > E.FALL_TILT:
                    fall_t = env.t
                    print(f"fell at {fall_t:.2f} s")
            viewer.sync()
            if env.t >= env.motion.duration - dt or (fall_t is not None and env.t > fall_t + 1.5):
                if fall_t is None:
                    print("finished the dance without falling")
                time.sleep(1.0)
                queue, prev, fall_t = reset()
            time.sleep(max(0.0, dt / a.speed - (time.time() - t0)))


if __name__ == "__main__":
    main()
