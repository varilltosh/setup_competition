"""
Pipeline 3 jobs (queue "train", concurrency 1 per GPU):
  train      mjlab (oph/tools/mjlab_train.py -> unitree_rl_mjlab run_train) or sb3 (oph/train.py); live metrics from
             the TensorBoard event files; VRAM watchdog; resume from the last checkpoint; final ONNX export.
  export     ONNX export of any checkpoint (mjlab: tools/mjlab_export.py; sb3: tools/sb3_export_onnx.py) + parity.
  calibrate  short runs at a few num_envs -> linear VRAM / RAM / speed model for the training form.
  mjlab_motion  qpos motion -> mjlab motion npz (tools/qpos_to_mjlab.py).
"""
import os
import re
import sys
import glob
import json
import time
import shutil
import hashlib

from oph_common import config, paths, s3sync
from oph_common.events import Cancelled
from . import subproc, sysinfo

OPH = config.OPH_ROOT
PY = sys.executable


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gpu_ok():
    g = sysinfo.gpu_info()
    if not g["available"]:
        return False
    try:
        import torch          # NVML can see a GPU that CUDA cannot use (e.g. driver/library mismatch)
        return torch.cuda.is_available()
    except Exception:
        return False


def _env(gpu):
    e = dict(os.environ)
    e["PYTHONPATH"] = OPH + os.pathsep + e.get("PYTHONPATH", "")
    if gpu:
        e.setdefault("CUDA_VISIBLE_DEVICES", config.TRAIN_GPU)
        e["MUJOCO_GL"] = "egl"
    else:
        e["CUDA_VISIBLE_DEVICES"] = ""
        e["MUJOCO_GL"] = "osmesa"
    return e


# ----------------------------------------------------------------------------- metrics from TensorBoard event files
CANON = {   # canonical chart keys <- (mjlab rsl_rl tag, SB3 tag)
    "reward": ("Train/mean_reward", "rollout/ep_rew_mean"),
    "episode_length": ("Train/mean_episode_length", "rollout/ep_len_mean"),
    "fps": ("Perf/total_fps", "time/fps"),
    "tracking_error_body_pos_m": ("Metrics/motion/error_body_pos", None),
    "tracking_error_joint_pos": ("Metrics/motion/error_joint_pos", None),
    "fall_rate": (None, "dance/fall_rate"),
    "survive_seconds": (None, "dance/survive_seconds"),
    "action_std": ("Policy/mean_std", "train/std"),
    "learning_rate": ("Loss/learning_rate", "train/learning_rate"),
}


class TBTail:
    def __init__(self, root, backend):
        self.root, self.col = root, (0 if backend == "mjlab" else 1)
        self.acc, self.last = {}, -1

    def poll(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        dirs = {os.path.dirname(f) for f in glob.glob(os.path.join(self.root, "**", "events.out.tfevents*"), recursive=True)}
        for d in dirs:
            if d not in self.acc:
                self.acc[d] = EventAccumulator(d, size_guidance={"scalars": 0})
        rows = {}
        for ea in self.acc.values():
            try:
                ea.Reload()
            except Exception:
                continue
            tags = ea.Tags().get("scalars", [])
            for t in tags:
                if t.endswith("/time"):
                    continue
                for ev in ea.Scalars(t):
                    if ev.step > self.last:
                        rows.setdefault(ev.step, {})[t] = ev.value
        out = []
        for step in sorted(rows):
            raw = rows[step]
            rec = dict(step=step)
            for k, tags in CANON.items():
                t = tags[self.col]
                if t and t in raw:
                    rec[k] = raw[t]
            if self.col == 0:          # mjlab: terminations other than time_out per iteration -> fall fraction
                falls = sum(v for t, v in raw.items() if t.startswith("Episode_Termination/") and not t.endswith("time_out"))
                to = raw.get("Episode_Termination/time_out", 0.0)
                if falls + to > 0:
                    rec["fall_rate"] = falls / (falls + to)
            rec["raw"] = raw
            out.append(rec)
            self.last = max(self.last, step)
        return out


# ----------------------------------------------------------------------------- helpers
def latest_checkpoint(run_dir, backend):
    if backend == "mjlab":
        c = glob.glob(os.path.join(run_dir, "checkpoints", "model_*.pt"))
        key = lambda f: int(re.search(r"model_(\d+)\.pt", f).group(1))
    else:
        final = os.path.join(run_dir, "sb3", "final", "model.zip")
        c = glob.glob(os.path.join(run_dir, "sb3", "checkpoints", "ppo_*_steps.zip"))
        key = lambda f: int(re.search(r"ppo_(\d+)_steps", f).group(1))
        if os.path.exists(final) and not c:
            return os.path.dirname(final), None
    if not c:
        return None, None
    f = max(c, key=key)
    return f, key(f)


def ensure_mjlab_motion(ctx, motion, out, gpu):
    if os.path.exists(out) and os.path.exists(out.replace(".npz", ".json")):
        with open(out.replace(".npz", ".json")) as f:
            if json.load(f).get("source_sha256") == _sha(motion):
                return out
    ctx.log(f"converting {os.path.basename(motion)} to the mjlab motion format (csv_to_npz replay)")
    code = subproc.run(ctx, [PY, os.path.join(OPH, "tools", "qpos_to_mjlab.py"), motion, "--out", out,
                             "--device", "cuda:0" if gpu else "cpu"], cwd=OPH, env=_env(gpu))
    if code != 0:
        raise RuntimeError(f"qpos_to_mjlab failed (exit {code})")
    meta_p = out.replace(".npz", ".json")
    with open(meta_p) as f:
        meta = json.load(f)
    meta["source_sha256"] = _sha(motion)
    with open(meta_p, "w") as f:
        json.dump(meta, f, indent=1)
    return out


class VramWatchdog:
    """Stops training if the GPU memory in use exceeds budget + margin for 3 consecutive samples (mujoco-warp memory
    is not covered by torch.cuda.set_per_process_memory_fraction, so it is enforced here)."""

    def __init__(self, ctx, budget_gb, baseline_gb, margin_gb=0.5):
        self.ctx, self.budget, self.base, self.margin, self.over = ctx, budget_gb, baseline_gb, margin_gb, 0
        self.peak = 0.0

    def sample(self):
        g = sysinfo.gpu_info()
        if not g["available"]:
            return None
        used = g["gpus"][0]["memory_used_gb"] - self.base
        self.peak = max(self.peak, used)
        if self.budget:
            self.over = self.over + 1 if used > self.budget + self.margin else 0
            if self.over >= 3:
                raise RuntimeError(f"VRAM budget exceeded: using {used:.2f} GB > budget {self.budget:.2f} GB "
                                   f"(+{self.margin} GB margin). Lower num_envs or raise the budget.")
        return used


class RamWatchdog:
    """Stops training if the RAM of the training processes (this worker's child tree, proportional set size so forked
    SB3 env workers are not counted twice) stays above the limit the user selected (+ margin) for 3 samples."""

    def __init__(self, limit_gb, margin_gb=0.5):
        self.limit, self.margin, self.over, self.peak = limit_gb, margin_gb, 0, 0.0

    def used_gb(self):
        import psutil
        tot = 0
        for c in psutil.Process().children(recursive=True):
            try:
                mi = c.memory_full_info()
                tot += getattr(mi, "pss", None) or mi.rss
            except (psutil.Error, OSError):
                pass
        return tot / 2**30

    def sample(self):
        used = self.used_gb()
        self.peak = max(self.peak, used)
        if self.limit:
            self.over = self.over + 1 if used > self.limit + self.margin else 0
            if self.over >= 3:
                raise RuntimeError(f"RAM limit exceeded: training uses {used:.2f} GB > limit {self.limit:.2f} GB "
                                   f"(+{self.margin} GB margin). Lower num_envs or raise the RAM limit.")
        return used


def write_run_config(run_dir, job, backend, cfg, motion, gpu):
    p = os.path.join(run_dir, "config.json")
    soft = sysinfo.software_info()
    if os.path.exists(p):
        with open(p) as f:
            c = json.load(f)
        c.setdefault("resumes", []).append(dict(job=job["id"], at=time.time()))
    else:
        c = dict(run_id=os.path.basename(run_dir), job=job["id"], project=job["project_id"], backend=backend,
                 config=cfg, motion=dict(path=motion, sha256=_sha(motion)), gpu=gpu, created=time.time(),
                 oph_v2_commit=soft.get("oph_v2"), unitree_rl_mjlab=soft.get("unitree_rl_mjlab"),
                 menagerie=soft.get("menagerie"), platform_commit=os.environ.get("OPH_PLATFORM_COMMIT", "unknown"),
                 versions={k: v for k, v in soft.items() if k in ("torch", "torch_cuda", "mujoco")},
                 hardware=sysinfo.gpu_info())
    with open(p, "w") as f:
        json.dump(c, f, indent=1, default=str)
    return c


SB3_ARGS = dict(total_steps="--steps", num_envs="--envs", n_steps="--n-steps", batch="--batch", epochs="--epochs",
                learning_rate="--lr", gamma="--gamma", clip="--clip", entropy="--ent", log_std="--log-std",
                action_scale="--action-scale", episode_length_s="--max-seconds", seed="--seed",
                save_every="--save-every", max_yaw_err="--max-yaw-err")


# ----------------------------------------------------------------------------- jobs
def run_train(ctx, job):
    p = job["params"]
    pid, run_id, backend = job["project_id"], p["run_id"], p["backend"]
    cfg = dict(p.get("config", {}))
    proj = paths.project_dir(pid)
    run_dir = paths.project_dir(pid, "train", run_id)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    motion = paths.safe_join(proj, p["motion"])
    gpu = gpu_ok()
    if backend == "mjlab" and not gpu:
        ctx.log("WARNING: no usable GPU: mjlab runs on CPU (mujoco-warp CPU device) and will be very slow")
    resume = bool(p.get("resume")) or job.get("attempts", 0) > 0
    write_run_config(run_dir, job, backend, cfg, motion, gpu)
    ckpt, done = latest_checkpoint(run_dir, backend) if resume else (None, None)
    if resume:
        ctx.log(f"resuming from {ckpt} ({done})" if ckpt else "resume requested but no checkpoint yet: starting fresh")
    env = _env(gpu)
    tb = TBTail(run_dir, backend)
    base = sysinfo.gpu_info()
    baseline = base["gpus"][0]["memory_used_gb"] if base["available"] else 0.0
    wd = VramWatchdog(ctx, cfg.get("vram_budget_gb"), baseline)
    rw = RamWatchdog(cfg.get("max_ram_gb"))
    ctx.log(f"limits (enforced): VRAM {cfg.get('vram_budget_gb') or 'none'} GB, RAM {cfg.get('max_ram_gb') or 'none'} GB"
            + (f"; num_envs {cfg['num_envs']}" if cfg.get("num_envs") else ""))
    total = None

    if backend == "mjlab":
        mj_motion = ensure_mjlab_motion(ctx, motion, os.path.join(run_dir, "motion_mjlab.npz"), gpu)
        total = int(cfg.get("max_iterations", 30001))
        lc = dict(cfg, motion_mjlab=mj_motion)
        if ckpt:
            lc["max_iterations"] = max(1, total - int(done))
        lc_path = os.path.join(run_dir, "launcher_config.json")
        with open(lc_path, "w") as f:
            json.dump(lc, f, indent=1)
        cmd = [PY, os.path.join(OPH, "tools", "mjlab_train.py"), "--config", lc_path,
               "--run-dir", os.path.join(run_dir, "checkpoints")] + (["--resume", ckpt] if ckpt else [])
        progress_of = lambda step: step / max(total, 1)
    elif backend == "sb3":
        total = int(float(cfg.get("total_steps", 2e6)))
        args = []
        for k, flag in SB3_ARGS.items():
            if k in cfg and k != "total_steps":
                args += [flag, str(cfg[k])]
        if "hidden_dims" in cfg:
            args += ["--net", ",".join(str(int(x)) for x in cfg["hidden_dims"])]
        steps = total - int(done or 0) if ckpt else total
        cmd = [PY, os.path.join(OPH, "train.py"), "--run-dir", os.path.join(run_dir, "sb3"), "--motion", motion,
               "--steps", str(max(steps, 1)), "--device", "cuda" if gpu else "cpu", "--no-progress-bar"] + args
        if ckpt:
            cmd += ["--resume", ckpt]
        progress_of = lambda step: step / max(total, 1)
    else:
        raise ValueError(f"unknown backend {backend!r}")

    t0 = time.time()
    state = dict(step=0)

    def poll():
        for rec in tb.poll():
            state["step"] = rec["step"]
            rec.pop("raw", None)
            used = None
            try:
                used = wd.sample()
            except RuntimeError:
                raise
            if used is not None:
                rec["vram_gb"] = used
            ctx.metric(rec)
        ctx.progress(100 * min(progress_of(state["step"]), 0.99), "training")
        wd.sample()
        rw.sample()

    log_f = open(os.path.join(run_dir, "logs", "train.log"), "a", buffering=1)
    try:
        code = subproc.run(ctx, cmd, cwd=OPH, env=env, on_line=lambda ln: log_f.write(ln + "\n"), poll=poll,
                           poll_every=10.0)
    except Cancelled:
        ctx.log("training stopped by user; checkpoints are kept (use Resume to continue)")
        raise
    finally:
        log_f.close()
    if code != 0:
        raise RuntimeError(f"training process exited with code {code} (see log)")
    ctx.log(f"training finished in {(time.time() - t0) / 60:.1f} min; peak extra VRAM {wd.peak:.2f} GB, "
            f"peak RAM {rw.peak:.2f} GB")
    ctx.progress(97, "export")
    exp = export_checkpoint(ctx, pid, run_id, backend, None, final=True)
    return dict(run_id=run_id, run_dir=f"train/{run_id}", export=exp, peak_vram_gb=wd.peak,
                minutes=(time.time() - t0) / 60)


def export_checkpoint(ctx, pid, run_id, backend, checkpoint, final=False):
    run_dir = paths.project_dir(pid, "train", run_id)
    with open(os.path.join(run_dir, "config.json")) as f:
        rc = json.load(f)
    motion = rc["motion"]["path"]
    gpu = gpu_ok()
    if checkpoint:
        ck = paths.safe_join(run_dir, checkpoint)
    else:
        ck, _ = latest_checkpoint(run_dir, backend)
        if backend == "sb3" and os.path.exists(os.path.join(run_dir, "sb3", "final", "model.zip")):
            ck = os.path.join(run_dir, "sb3", "final")
    if not ck:
        raise RuntimeError("no checkpoint to export yet")
    name = os.path.basename(ck.rstrip("/")).replace(".pt", "").replace(".zip", "")
    out = os.path.join(run_dir, "exports", name)
    if os.path.exists(out):
        shutil.rmtree(out)
    if backend == "mjlab":
        cmd = [PY, os.path.join(OPH, "tools", "mjlab_export.py"), "--run-dir", os.path.join(run_dir, "checkpoints"),
               "--ckpt", os.path.basename(ck), "--out", out, "--motion", motion,
               "--motion-mjlab", os.path.join(run_dir, "motion_mjlab.npz"), "--device", "cuda:0" if gpu else "cpu"]
    else:
        cmd = [PY, os.path.join(OPH, "tools", "sb3_export_onnx.py"), "--policy", ck, "--out", out, "--motion", motion]
    code = subproc.run(ctx, cmd, cwd=OPH, env=_env(gpu))
    if code not in (0, 1) or not os.path.exists(os.path.join(out, "policy.onnx")):
        raise RuntimeError(f"export failed (exit {code})")
    parity = {}
    pj = os.path.join(out, "parity.json")
    if os.path.exists(pj):
        with open(pj) as f:
            pr = json.load(f)
        parity = pr.get("summary", pr)
    files = ["policy.onnx", "policy.json", "parity.md"]
    if final:
        for fn in files:
            if os.path.exists(os.path.join(out, fn)):
                shutil.copy(os.path.join(out, fn), os.path.join(run_dir, fn))
        s3sync.upload([os.path.join(run_dir, f) for f in files + ["config.json"]], pid, f"train/{run_id}", ctx.log)
    ctx.log(f"exported {name} -> exports/{name}" + (" (and run root)" if final else ""))
    return dict(name=name, dir=f"train/{run_id}/exports/{name}", parity=parity, exit_code=code)


def run_export(ctx, job):
    p = job["params"]
    return export_checkpoint(ctx, job["project_id"], p["run_id"], p["backend"], p.get("checkpoint"),
                             final=bool(p.get("final")))


def run_calibrate(ctx, job):
    """mjlab: short runs at num_envs points -> VRAM (device delta) / RSS / s_per_iter, linear fit.
    sb3: one env in-process -> RSS per env + steps/s."""
    p = job["params"]
    backend = p.get("backend", "mjlab")
    gpu = gpu_ok()
    if backend == "sb3":
        return _calibrate_sb3(ctx, job)
    proj = paths.project_dir(job["project_id"])
    motion = paths.safe_join(proj, p["motion"])
    tmp = os.path.join(ctx.dir, "calib")
    os.makedirs(tmp, exist_ok=True)
    mj_motion = ensure_mjlab_motion(ctx, motion, os.path.join(proj, "motions", "mjlab",
                                                               os.path.basename(motion)), gpu)
    pts = p.get("points") or ([64, 256, 512] if gpu else [32, 64])
    cfg = dict(p.get("config", {}), motion_mjlab=mj_motion)
    cfg.pop("vram_budget_gb", None)
    cfg_path = os.path.join(tmp, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)
    res = []
    for i, n in enumerate(pts):
        ctx.check_cancel()
        before = sysinfo.gpu_info()
        out = {}

        def grab(ln):
            if ln.startswith("CALIBRATION "):
                out.update(json.loads(ln[len("CALIBRATION "):]))
        peak = dict(v=0.0)

        def poll():
            g = sysinfo.gpu_info()
            if g["available"] and before["available"]:
                peak["v"] = max(peak["v"], g["gpus"][0]["memory_used_gb"] - before["gpus"][0]["memory_used_gb"])
        code = subproc.run(ctx, [PY, os.path.join(OPH, "tools", "mjlab_train.py"), "--config", cfg_path,
                                 "--calibrate", str(n), "--iters", str(p.get("iters", 3))],
                           cwd=OPH, env=_env(gpu), on_line=grab, poll=poll, poll_every=1.0)
        if code != 0 or not out:
            raise RuntimeError(f"calibration at {n} envs failed (exit {code})")
        out["vram_gb"] = peak["v"] if gpu else 0.0
        res.append(out)
        ctx.progress(100 * (i + 1) / len(pts), f"{n} envs")
        ctx.log(f"calibration {n} envs: VRAM {out['vram_gb']:.2f} GB, RSS {out['rss_gb']:.2f} GB, "
                f"{out['s_per_iter']:.2f} s/iter, {out['steps_per_s']:.0f} steps/s")
    import numpy as np
    n = np.array([r["num_envs"] for r in res], float)

    def fit(key):
        y = np.array([r[key] for r in res], float)
        if len(n) < 2:
            return dict(a=float(y[0]), b=0.0)
        b, a = np.polyfit(n, y, 1)
        return dict(a=float(a), b=float(max(b, 0.0)))
    model = dict(backend="mjlab", ts=time.time(), device="cuda" if gpu else "cpu", points=res, vram_gb=fit("vram_gb"),
                 rss_gb=fit("rss_gb"), s_per_iter=fit("s_per_iter"),
                 num_steps_per_env=int(cfg.get("num_steps_per_env", 24)),
                 note="linear fits y = a + b * num_envs; VRAM = device memory delta during the run (torch + warp)")
    from oph_common.events import r
    r().set("oph:calibration:mjlab", json.dumps(model), ex=30 * 86400)
    return model


def _calibrate_sb3(ctx, job):
    import psutil
    import numpy as np
    sys.path.insert(0, OPH)
    from g1_dance_env import G1DanceEnv
    p = job["params"]
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    kw = {}
    if p.get("motion"):
        kw["motion_file"] = paths.safe_join(paths.project_dir(job["project_id"]), p["motion"])
    env = G1DanceEnv(**kw)
    rss1 = proc.memory_info().rss
    env.reset(seed=0)
    t0, n = time.time(), 0
    while time.time() - t0 < 3.0:
        _, _, term, trunc, _ = env.step(np.zeros(env.nu))
        n += 1
        if term or trunc:
            env.reset()
    sps = n / (time.time() - t0)
    model = dict(backend="sb3", ts=time.time(), per_env_rss_gb=max((rss1 - rss0) / 2**30, 0.05) + 0.25, base_rss_gb=1.5,
                 steps_per_s_per_core=sps, cpu_cores=os.cpu_count(),
                 note="RAM ~ base + per_env * envs (each SubprocVecEnv worker is a forked process); "
                      "speed ~ min(envs, cores) * steps_per_s_per_core (upper bound; PPO updates add time)")
    ctx.log(f"SB3 calibration: {sps:.0f} env steps/s per core, ~{model['per_env_rss_gb']:.2f} GB RAM per env")
    from oph_common.events import r
    r().set("oph:calibration:sb3", json.dumps(model), ex=30 * 86400)
    return model


def run_mjlab_motion(ctx, job):
    p = job["params"]
    proj = paths.project_dir(job["project_id"])
    motion = paths.safe_join(proj, p["motion"])
    out = os.path.join(proj, "motions", "mjlab", os.path.basename(motion))
    ensure_mjlab_motion(ctx, motion, out, gpu_ok())
    return dict(mjlab_motion=os.path.relpath(out, proj))
