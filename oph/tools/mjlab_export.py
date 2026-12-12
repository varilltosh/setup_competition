"""
Export ONE checkpoint of an mjlab tracking run into a self-contained policy folder for eval/evaluate.py and
sim2sim, and run parity checks against the training env (mjlab, mujoco-warp, GPU).

Policy folder (read-only once written):
  policy.onnx      exported from the checkpoint (normalizer inside), mjlab metadata attached
  policy.json      {"type": "mjlab_onnx", model_xml, motion (our qpos npz), motion_mjlab, clip_ctrl, source}
  model_<it>.pt    the checkpoint itself;  params/ (env.yaml, agent.yaml of the run);  SHA256SUMS
  parity.md/json   parity results (below)

Parity checks (training env with corruption OFF, events OFF, deterministic start at motion frame 0, zero RSI noise):
  A  ONNX vs torch:   max |a_onnx - a_torch| on the same mjlab observation, every step       (expect ~1e-6)
  B  obs parity:      our harness obs (eval/evaluate.py MjlabOnnxAdapter, CPU MuJoCo on the frozen model) computed
                      from the warp state copied to CPU, vs mjlab's actor obs, per term, every step  (expect ~1e-5)
  C  sim2sim drift:   both sims stepped open-loop with the SAME torch actions; max |qpos_cpu - qpos_warp|
                      reported at several steps (informational: C MuJoCo vs mujoco-warp numerics + float32)

Run (any folder; unitree_rl_mjlab is found via $MJLAB_REPO, see oph_paths.py):
  tools/mjpy tools/mjlab_export.py \
      --run-dir <unitree_rl_mjlab>/logs/rsl_rl/g1_tracking/<run> --ckpt model_29999.pt \
      --out artifacts/<name> --motion motions/dance_g1_gmr_clean.npz [--device cuda:0|cpu]
"""
import os
import sys
import json
import shutil
import hashlib
import argparse
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oph_paths import MJLAB_REPO  # noqa: E402
sys.path.insert(0, MJLAB_REPO)
import src.tasks  # noqa: F401,E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK = "Unitree-G1-Tracking-No-State-Estimation"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--motion", required=True, help="our qpos npz of the same reference (for eval metrics)")
    ap.add_argument("--model-xml", default=os.path.join(REPO, "eval/models/mjlab_g1/scene.xml"))
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--motion-mjlab", default=None, help="mjlab motion npz (default: motion_file of the run's env.yaml)")
    a = ap.parse_args()
    run_dir = os.path.abspath(a.run_dir)
    ckpt = os.path.join(run_dir, a.ckpt)
    out = os.path.abspath(a.out)
    if os.path.exists(out) and not a.overwrite:
        sys.exit(f"{out} exists (policy folders are read-only; use a new name)")
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(run_dir, "params", "env.yaml")) as f:   # has python/tuple tags: read only this key
        mf = [ln.split("motion_file:", 1)[1].strip() for ln in f if ln.strip().startswith("motion_file:")]
    assert len(mf) == 1, mf
    motion_mjlab = a.motion_mjlab or mf[0].strip("'\"")

    # ---- training env in parity mode
    cfg = load_env_cfg(TASK)
    agent = load_rl_cfg(TASK)
    cfg.scene.num_envs = 1
    cfg.observations["actor"].enable_corruption = False
    cfg.events = {}
    mc = cfg.commands["motion"]
    mc.motion_file = motion_mjlab
    mc.sampling_mode = "start"
    mc.pose_range = {k: (0.0, 0.0) for k in mc.pose_range}
    mc.velocity_range = {k: (0.0, 0.0) for k in mc.velocity_range}
    mc.joint_position_range = (0.0, 0.0)
    env = ManagerBasedRlEnv(cfg, device=a.device)
    wenv = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
    scratch = os.path.join(out, "_runner_tmp")
    runner = runner_cls(wenv, asdict(agent), scratch, a.device)
    runner.load(ckpt, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)

    # ---- export ONNX + metadata (same as the runner's save())
    runner.export_policy_to_onnx(out, "policy.onnx")
    meta = get_base_metadata(env, "local")
    meta.update({"anchor_body_name": mc.anchor_body_name, "body_names": list(mc.body_names)})
    attach_metadata_to_onnx(os.path.join(out, "policy.onnx"), meta)
    shutil.rmtree(scratch, ignore_errors=True)
    shutil.copy(ckpt, out)
    shutil.copytree(os.path.join(run_dir, "params"), os.path.join(out, "params"), dirs_exist_ok=True)
    def rel(p):   # repo-relative inside oph/, absolute elsewhere (e.g. /data/projects/...)
        p = os.path.abspath(p)
        return os.path.relpath(p, REPO) if p.startswith(REPO + os.sep) else p

    pj = dict(type="mjlab_onnx", task=TASK,
              model_xml=rel(a.model_xml),
              motion=rel(a.motion),
              motion_mjlab=rel(motion_mjlab),
              clip_ctrl=False, source=dict(run_dir=run_dir, ckpt=a.ckpt, ckpt_sha256=sha(ckpt)))
    with open(os.path.join(out, "policy.json"), "w") as f:
        json.dump(pj, f, indent=1)

    # ---- our harness adapter (imports eval/evaluate.py; it chdirs to the repo)
    sys.path.insert(0, os.path.join(REPO, "eval"))
    sys.path.insert(0, REPO)
    from evaluate import MjlabOnnxAdapter  # noqa: E402
    import mujoco  # noqa: E402
    ad = MjlabOnnxAdapter(out)
    cm, cd = ad.env.model, ad.env.data

    terms = dict(command=slice(0, 58), anchor_ori=slice(58, 64), ang_vel=slice(64, 67), joint_pos=slice(67, 96),
                 joint_vel=slice(96, 125), actions=slice(125, 154))
    obs_td = wenv.get_observations()
    sd = env.sim.data
    # same start state in the CPU sim
    cd.qpos[:] = sd.qpos[0].double().cpu().numpy()
    cd.qvel[:] = sd.qvel[0].double().cpu().numpy()
    mujoco.mj_forward(cm, cd)
    ad.env.t = 0.0
    ad.reset()
    zero = np.zeros(cm.nu)
    rng = np.random.default_rng(0)
    rows, A_max, B_max, done_at = [], 0.0, {k: 0.0 for k in terms}, None
    for k in range(a.steps):
        o_ml = obs_td["actor"][0].double().cpu().numpy()
        # B: our obs from the WARP state (copied), so only obs construction is tested
        sq, sv = sd.qpos[0].double().cpu().numpy(), sd.qvel[0].double().cpu().numpy()
        tmp = mujoco.MjData(cm)
        tmp.qpos[:], tmp.qvel[:] = sq, sv
        mujoco.mj_forward(cm, tmp)
        saved = ad.env.data
        ad.env.data = tmp
        o_ours = ad.obs(rng, False, zero)
        ad.env.data = saved
        bt = {n: float(np.abs(o_ours[s] - o_ml[s]).max()) for n, s in terms.items()}
        for n in terms:
            B_max[n] = max(B_max[n], bt[n])
        # A: ONNX vs torch
        with torch.inference_mode():
            a_t = policy(obs_td)
        a_t_np = a_t[0].double().cpu().numpy()
        a_onnx = ad.act(o_ml)
        A = float(np.abs(a_onnx - a_t_np).max())
        A_max = max(A_max, A)
        # C: step both with the torch action
        obs_td, _, dones, _ = wenv.step(a_t)
        cd.ctrl[:] = ad.target(a_t_np, None)
        for _ in range(ad.env.frame_skip):
            mujoco.mj_step(cm, cd)
        ad.env.t += ad.env.dt
        ad.after_step(a_t_np)
        C = float(np.abs(cd.qpos - sd.qpos[0].double().cpu().numpy()).max()) if not bool(dones[0]) else float("nan")
        rows.append(dict(step=k, A=A, C=C, **{"B_" + n: v for n, v in bt.items()}))
        if bool(dones[0]):
            done_at = k
            break

    Cs = {s: rows[s]["C"] for s in (0, 9, 49, 99, 249) if s < len(rows)}
    res = dict(checkpoint=a.ckpt, steps_compared=len(rows), mjlab_episode_ended_at_step=done_at,
               A_onnx_vs_torch_max=A_max, B_obs_max_per_term=B_max, C_qpos_drift_at_step=Cs,
               pass_A=A_max < 1e-4, pass_B=max(B_max.values()) < 1e-3)
    with open(os.path.join(out, "parity.json"), "w") as f:
        json.dump(dict(summary=res, per_step=rows), f, indent=1)
    md_ = ["# Parity: harness adapter vs mjlab training env", "",
           f"- checkpoint `{a.ckpt}` from `{run_dir}`", f"- steps compared: {len(rows)} (mjlab episode end: {done_at})",
           f"- A ONNX vs torch action, max abs: {A_max:.2e}  -> {'PASS' if res['pass_A'] else 'FAIL'} (< 1e-4)",
           "- B obs parity (same state), max abs per term: " + ", ".join(f"{n} {v:.2e}" for n, v in B_max.items())
           + f"  -> {'PASS' if res['pass_B'] else 'FAIL'} (< 1e-3)",
           "- C open-loop qpos drift CPU MuJoCo vs mujoco-warp (same actions), max abs at step: "
           + ", ".join(f"{s + 1}: {v:.2e}" for s, v in Cs.items()) + " (informational)"]
    with open(os.path.join(out, "parity.md"), "w") as f:
        f.write("\n".join(md_) + "\n")
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for fn in sorted(os.listdir(out)):
            if os.path.isfile(os.path.join(out, fn)) and fn != "SHA256SUMS":
                f.write(f"{sha(os.path.join(out, fn))}  {fn}\n")
    print("\n".join(md_))
    env.close()


if __name__ == "__main__":
    main()
