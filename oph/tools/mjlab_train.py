"""
Platform launcher for mjlab (GPU, mujoco-warp + rsl_rl) training of the G1 tracking task, with the knobs of the web
form applied to the task config in code (instead of long tyro command lines), plus a VRAM cap and a calibration mode.

It calls unitree_rl_mjlab's own scripts/train.py run_train(), so training itself is exactly the E00x pipeline.

  tools/mjpy tools/mjlab_train.py --config run/config.json --run-dir run/mjlab [--resume run/mjlab/model_500.pt]
  tools/mjpy tools/mjlab_train.py --config run/config.json --calibrate 256 --iters 3    (prints one JSON line)

config.json keys (all optional; defaults = the task's own config, i.e. E002, except latency which is ON like E003):
  motion_mjlab (required)   mjlab motion npz (tools/qpos_to_mjlab.py)
  num_envs 4096, max_iterations 30001, num_steps_per_env 24, num_mini_batches 4, num_learning_epochs 5,
  learning_rate 1e-3, gamma 0.99, clip_param 0.2, entropy_coef 0.005, hidden_dims [512,256,128],
  action_scale_mult 1.0 (multiplies the per-joint G1_ACTION_SCALE), episode_length_s 10, seed 42, save_interval 500
  vram_budget_gb (torch per-process fraction; mujoco-warp memory is watched by the worker, see platform train worker)
  dr: {push: {enabled, vel_xy, interval_s:[a,b]}, friction: {enabled, range:[a,b]},
       mass: {enabled, range:[a,b]}   (scale of mass+inertia via dr.pseudo_inertia),
       com: {enabled, xyz:[x,y,z]}    (+- offset of torso_link COM, m),
       pd_gains: {enabled, kp:[a,b], kd:[a,b]}, encoder_bias: {enabled, range:[a,b]},
       obs_noise: {enabled, scale},   (multiplies the task's uniform obs noise; disabled = no corruption)
       latency: {enabled, min_ms, max_ms}}   actuator delay in physics steps (5 ms), as E003 (fixed per env)
"""
import os
import sys
import json
import math
import time
import argparse
import importlib.util
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oph_paths import MJLAB_REPO  # noqa: E402

TASK = "Unitree-G1-Tracking-No-State-Estimation"
PHYS_DT_MS = 5.0


def _load_train_script():
    """unitree_rl_mjlab/scripts/train.py under a unique module name (oph/train.py is the SB3 one)."""
    sys.path.insert(0, MJLAB_REPO)
    spec = importlib.util.spec_from_file_location("mjlab_train_script", os.path.join(MJLAB_REPO, "scripts", "train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_config(env, agent, c):
    """Mutate mjlab env/agent cfg in place from the platform config dict. Returns a dict of what was applied."""
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.envs.mdp import dr
    applied = {}
    env.scene.num_envs = int(c.get("num_envs", 4096))
    env.episode_length_s = float(c.get("episode_length_s", env.episode_length_s))
    env.commands["motion"].motion_file = c["motion_mjlab"]
    a = agent
    a.seed = int(c.get("seed", 42))
    a.max_iterations = int(c.get("max_iterations", a.max_iterations))
    a.num_steps_per_env = int(c.get("num_steps_per_env", a.num_steps_per_env))
    a.save_interval = int(c.get("save_interval", a.save_interval))
    a.logger = "tensorboard"
    alg = a.algorithm
    for k in ("num_mini_batches", "num_learning_epochs", "learning_rate", "gamma", "clip_param", "entropy_coef",
              "desired_kl", "lam"):
        if k in c:
            setattr(alg, k, type(getattr(alg, k))(c[k]))
    if "hidden_dims" in c:
        a.actor.hidden_dims = tuple(int(x) for x in c["hidden_dims"])
        a.critic.hidden_dims = tuple(int(x) for x in c["hidden_dims"])
    m = float(c.get("action_scale_mult", 1.0))
    if m != 1.0:
        act = env.actions["joint_pos"]
        act.scale = {k: v * m for k, v in act.scale.items()}
    applied["action_scale_mult"] = m

    d = c.get("dr", {})
    ev = env.events
    p = d.get("push", {})
    if p.get("enabled", True):
        if "vel_xy" in p:
            v = float(p["vel_xy"])
            ev["push_robot"].params["velocity_range"].update(x=(-v, v), y=(-v, v))
        if "interval_s" in p:
            ev["push_robot"].interval_range_s = tuple(float(x) for x in p["interval_s"])
    else:
        ev.pop("push_robot", None)
    f = d.get("friction", {})
    if f.get("enabled", True):
        if "range" in f:
            ev["foot_friction"].params["ranges"] = tuple(float(x) for x in f["range"])
    else:
        ev.pop("foot_friction", None)
    cm = d.get("com", {})
    if cm.get("enabled", True):
        if "xyz" in cm:
            ev["base_com"].params["ranges"] = {i: (-float(x), float(x)) for i, x in enumerate(cm["xyz"])}
    else:
        ev.pop("base_com", None)
    eb = d.get("encoder_bias", {})
    if eb.get("enabled", True):
        if "range" in eb:
            ev["encoder_bias"].params["bias_range"] = tuple(float(x) for x in eb["range"])
    else:
        ev.pop("encoder_bias", None)
    ms = d.get("mass", {})
    if ms.get("enabled", False):
        lo, hi = (float(x) for x in ms.get("range", (0.9, 1.1)))
        ev["oph_mass"] = EventTermCfg(func=dr.pseudo_inertia, mode="startup",
                                      params=dict(alpha_range=(0.5 * math.log(lo), 0.5 * math.log(hi)),
                                                  asset_cfg=SceneEntityCfg("robot", body_names=(".*",))))
    pd = d.get("pd_gains", {})
    if pd.get("enabled", False):
        ev["oph_pd_gains"] = EventTermCfg(func=dr.pd_gains, mode="startup",
                                          params=dict(kp_range=tuple(pd.get("kp", (0.9, 1.1))),
                                                      kd_range=tuple(pd.get("kd", (0.9, 1.1))),
                                                      asset_cfg=SceneEntityCfg("robot", actuator_names=(".*",))))
    on = d.get("obs_noise", {})
    actor = env.observations["actor"]
    if on.get("enabled", True):
        s = float(on.get("scale", 1.0))
        for t in actor.terms.values():
            if t.noise is not None and hasattr(t.noise, "n_min"):
                t.noise.n_min, t.noise.n_max = t.noise.n_min * s, t.noise.n_max * s
    else:
        actor.enable_corruption = False
    lat = d.get("latency", {"enabled": True, "min_ms": 0, "max_ms": 40})
    if lat.get("enabled", True):
        lo = int(round(float(lat.get("min_ms", 0)) / PHYS_DT_MS))
        hi = int(round(float(lat.get("max_ms", 40)) / PHYS_DT_MS))
        for act in env.scene.entities["robot"].articulation.actuators:
            act.delay_min_lag, act.delay_max_lag = lo, hi
            act.delay_update_period = 1_000_000_000   # as E003: one lag per env, held
            act.delay_per_env_phase = False
        applied["latency_physics_steps"] = [lo, hi]
    applied["events"] = sorted(ev.keys())
    applied["obs_corruption"] = bool(actor.enable_corruption)
    return applied


def vram_cap(budget_gb):
    import torch
    if not budget_gb or not torch.cuda.is_available():
        return None
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    frac = max(0.05, min(1.0, float(budget_gb) / total))
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    return dict(budget_gb=float(budget_gb), total_gb=total, torch_fraction=frac)


def calibrate(c, n_envs, iters):
    """Short run with n_envs: peak torch memory, process RSS, seconds per iteration (JSON on stdout)."""
    import torch
    import psutil
    import tempfile
    T = _load_train_script()
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_runner_cls
    from dataclasses import asdict
    cfg = T.TrainConfig.from_task(TASK)
    c = dict(c, num_envs=n_envs, max_iterations=iters)
    apply_config(cfg.env, cfg.agent, c)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg.env, device=dev)
    wenv = RslRlVecEnvWrapper(env, clip_actions=cfg.agent.clip_actions)
    with tempfile.TemporaryDirectory() as tmp:
        runner = (load_runner_cls(TASK) or T.MjlabOnPolicyRunner)(wenv, asdict(cfg.agent), tmp, dev)
        t1 = time.time()
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=True)   # warm-up (kernel compile)
        t2 = time.time()
        runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)
        t3 = time.time()
    out = dict(num_envs=n_envs, iters=iters, device=dev, setup_s=t1 - t0, warmup_s=t2 - t1,
               s_per_iter=(t3 - t2) / max(iters, 1),
               steps_per_s=n_envs * cfg.agent.num_steps_per_env * iters / max(t3 - t2, 1e-9),
               rss_gb=psutil.Process().memory_info().rss / 2**30)
    if dev.startswith("cuda"):
        out["torch_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        out["torch_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
        free, total = torch.cuda.mem_get_info()
        out["device_used_gb"] = (total - free) / 2**30
    env.close()
    print("CALIBRATION " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", default=None, help="checkpoint model_<it>.pt to continue from")
    ap.add_argument("--calibrate", type=int, default=None, help="num_envs for a short calibration run")
    ap.add_argument("--iters", type=int, default=3)
    a = ap.parse_args()
    with open(a.config) as f:
        c = json.load(f)
    import torch
    if torch.cuda.is_available():
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""      # run_train: empty -> device "cpu"
    cap = vram_cap(c.get("vram_budget_gb"))
    if a.calibrate:
        return calibrate(c, a.calibrate, a.iters)

    T = _load_train_script()
    import src.tasks  # noqa: F401
    cfg = T.TrainConfig.from_task(TASK)
    applied = apply_config(cfg.env, cfg.agent, c)
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "launcher.json", "w") as f:
        json.dump(dict(task=TASK, config=c, applied=applied, vram_cap=cap, resume=a.resume,
                       mjlab_repo=MJLAB_REPO), f, indent=1)
    print(f"[oph] task {TASK}, num_envs {cfg.env.scene.num_envs}, iterations {cfg.agent.max_iterations}, "
          f"applied {json.dumps(applied)}", flush=True)
    T.run_train(TASK, cfg, run_dir, Path(a.resume) if a.resume else None)


if __name__ == "__main__":
    main()
