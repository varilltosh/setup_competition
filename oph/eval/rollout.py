"""
Roll out a policy once with the evaluation harness logic and save the ROBOT trajectory as a motion npz
(qpos, qvel, fps, video_offset_s copied from the reference), so ref/preview.py can render
dancer | policy | reference side by side.

Same physics/adapters as eval/evaluate.py. Condition nominal (default) or dr (dr_v1 sample + latency of the given
seed, same as evaluate.py's episode with that seed). Start at --start (clip time). After a fall the
simulation continues for --after-fall seconds (to show what happens), then stops.

Usage:
  tools/mjpy eval/rollout.py --policy artifacts/E001_x --out videos/E001_x_nominal.npz [--dr] [--seed 1000]
  .venv/bin/python ref/preview.py videos/E001_x_nominal.npz motions/dance_g1_gmr_clean.npz \
      --labels "policy (sim)" reference --out videos/E001_x_nominal.mp4
"""
import os
import sys
import json
import argparse
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  # noqa: E402  (chdirs to the repo root)
import mujoco  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--motion", default=None)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--after-fall", type=float, default=1.5)
    a = ap.parse_args()

    ad = E.make_adapter(a.policy, a.motion)
    env = ad.env
    m, d = env.model, env.data
    rnd = E.Randomizer(m)
    rng = np.random.default_rng(a.seed)
    if a.dr:
        p = rnd.sample(rng)
    else:
        rnd.restore()
        p = dict(joint_offset=np.zeros(m.nu), latency=0)
    noise_rng = np.random.default_rng([a.seed, 1])
    env.t = a.start
    q, v = env.motion.get(env.t)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = q, v
    d.qpos[7:] += rng.normal(0, E.INIT_NOISE, m.nu)
    mujoco.mj_forward(m, d)
    ad.reset()

    dt, fs = env.dt, env.frame_skip
    n_steps = int(np.floor((env.motion.duration - a.start) / dt + 1e-9))
    anchor = m.body(E.ANCHOR).id
    queue = deque([None] * (p["latency"] + 1), maxlen=p["latency"] + 1)
    prev = None
    Q, V = [d.qpos.copy()], [d.qvel.copy()]
    fall_t, stop_k = None, n_steps
    for k in range(n_steps):
        o = ad.obs(noise_rng, a.dr, p["joint_offset"])
        act = ad.act(o)
        ctrl = np.clip(ad.target(act, env.t + dt) + p["joint_offset"], env.jnt_lo, env.jnt_hi)
        queue.append(ctrl)
        applied = queue[0] if queue[0] is not None else (prev if prev is not None else d.qpos[7:].copy())
        prev = applied
        d.ctrl[:] = applied
        for _ in range(fs):
            mujoco.mj_step(m, d)
        env.t += dt
        ad.after_step(act)
        Q.append(d.qpos.copy())
        V.append(d.qvel.copy())
        if fall_t is None:
            env._ref(env.t)
            rd = env.ref_data
            z_err = abs(d.xpos[anchor][2] - rd.xpos[anchor][2])
            up, up_ref = d.xmat[anchor].reshape(3, 3)[:, 2], rd.xmat[anchor].reshape(3, 3)[:, 2]
            if z_err > E.FALL_Z or np.arccos(np.clip(up @ up_ref, -1, 1)) > E.FALL_TILT:
                fall_t = env.t
                stop_k = min(n_steps, k + int(a.after_fall / dt))
        if k >= stop_k:
            break

    # pad so the clip timeline starts at 0 (preview draws each npz on its own clip time)
    ref = np.load(a.motion or getattr(ad, "motion_path", None) or ad.info["env_kwargs"]["motion_file"])
    fps = 1.0 / dt
    pad = int(round(a.start * fps))
    Q = np.concatenate([np.repeat(Q[:1], pad, 0), np.asarray(Q)]) if pad else np.asarray(Q)
    V = np.concatenate([np.zeros((pad, m.nv)), np.asarray(V)]) if pad else np.asarray(V)
    info = dict(policy=a.policy, condition="dr" if a.dr else "nominal", seed=a.seed, start=a.start,
                fell=fall_t is not None, fall_t=fall_t, latency=p["latency"],
                dr_sample={k_: v_ for k_, v_ in p.items() if k_ != "joint_offset"})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, qpos=Q, qvel=V, fps=fps, rollout_info=json.dumps(info, default=float),
             video_offset_s=float(ref["video_offset_s"]) if "video_offset_s" in ref else 0.0)
    print(json.dumps(info, default=float))


if __name__ == "__main__":
    main()
