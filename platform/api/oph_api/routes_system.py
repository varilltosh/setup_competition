"""Hardware panel (/api/gpu, published by the train worker), training presets, memory/time estimator, option lists."""
import os
import sys
import json
import math
import shutil
import subprocess
import functools

from fastapi import APIRouter

from oph_common import config
from oph_common.events import r

router = APIRouter(prefix="/api", tags=["system"])

# Training presets. "Full E00x-like" = the E002 run (4096 envs, 30001 iterations, default DR) + E003's control
# latency (0-40 ms); SB3 values are oph/train.py defaults.
DR_DEFAULT = dict(push=dict(enabled=True, vel_xy=0.5, interval_s=[1.0, 3.0]),
                  friction=dict(enabled=True, range=[0.3, 1.2]),
                  mass=dict(enabled=False, range=[0.9, 1.1]),
                  com=dict(enabled=True, xyz=[0.05, 0.05, 0.05]),
                  pd_gains=dict(enabled=False, kp=[0.9, 1.1], kd=[0.9, 1.1]),
                  encoder_bias=dict(enabled=True, range=[-0.01, 0.01]),
                  obs_noise=dict(enabled=True, scale=1.0),
                  latency=dict(enabled=True, min_ms=0, max_ms=40))
MJLAB_BASE = dict(num_envs=4096, max_iterations=30001, num_steps_per_env=24, num_mini_batches=4,
                  num_learning_epochs=5, learning_rate=1e-3, gamma=0.99, clip_param=0.2, entropy_coef=0.005,
                  hidden_dims=[512, 256, 128], action_scale_mult=1.0, episode_length_s=10.0, seed=42,
                  save_interval=500, dr=DR_DEFAULT)
SB3_BASE = dict(total_steps=20e6, num_envs=16, n_steps=256, batch=4096, epochs=5, learning_rate=3e-4, gamma=0.99,
                clip=0.2, entropy=0.0, log_std=-1.0, hidden_dims=[512, 256, 128], action_scale=0.4,
                episode_length_s=10.0, seed=0, save_every=1e6, max_yaw_err=60.0)
PRESETS = {
    "quick": dict(label="Quick test", mjlab=dict(MJLAB_BASE, num_envs=64, max_iterations=30, save_interval=10),
                  sb3=dict(SB3_BASE, total_steps=1e4, num_envs=4, n_steps=256, batch=256, save_every=5e3)),
    "standard": dict(label="Standard", mjlab=dict(MJLAB_BASE, num_envs=2048, max_iterations=5000),
                     sb3=dict(SB3_BASE, total_steps=2e6)),
    "full": dict(label="Full E00x-like", mjlab=dict(MJLAB_BASE), sb3=dict(SB3_BASE)),
}


def _local_host():
    import psutil
    vm = psutil.virtual_memory()
    du = shutil.disk_usage(config.DATA_ROOT)
    return dict(cpu_cores=psutil.cpu_count(), ram_total_gb=vm.total / 2**30, ram_available_gb=vm.available / 2**30,
                disk_total_gb=du.total / 2**30, disk_free_gb=du.free / 2**30, disk_path=config.DATA_ROOT,
                source="api container")


@router.get("/gpu")
def gpu():
    try:
        s = r().get("oph:sysinfo")
    except Exception:
        s = None
    if not s:
        return dict(online=False, gpu=dict(available=False, reason="train worker offline (no report in 30 s)",
                                           gpus=[]), host=_local_host())
    d = json.loads(s)
    d["online"] = True
    d["target_pct"] = config.GPU_TARGET_PERCENT        # default share of VRAM / RAM the training form pre-selects
    return d


@router.get("/system")
def system():
    out = gpu()
    try:
        from rq import Worker
        from redis import Redis
        ws = Worker.all(connection=Redis.from_url(config.REDIS_URL))
        out["workers"] = [dict(name=w.name, queues=w.queue_names(), state=w.get_state(),
                               last_heartbeat=str(w.last_heartbeat)) for w in ws]
    except Exception as e:
        out["workers_error"] = str(e)
    from oph_common import s3sync
    out["s3"] = dict(enabled=s3sync.enabled(), bucket=config.S3_BUCKET or None)
    out["limits"] = dict(max_upload_mb=config.MAX_UPLOAD_MB, upload_chunk_mb=config.UPLOAD_CHUNK_MB)
    return out


# mjlab resource model used when nobody ran "Calibrate" (no calibration is needed any more): linear fits
# y = a + b * num_envs measured once on an RTX 4060 Laptop (3 points, 64..512 envs). The values beyond 512 envs are
# extrapolated, so they are a starting point only: the VRAM / RAM limits the user selects are ENFORCED while training
# (VramWatchdog / RamWatchdog in task_train.py), whatever the estimate says. A stored calibration overrides this.
DEFAULT_MJLAB = dict(backend="mjlab", device="cuda", num_steps_per_env=24, builtin=True,
                     vram_gb=dict(a=0.2399, b=0.0008994), rss_gb=dict(a=2.6999, b=2.614e-05),
                     s_per_iter=dict(a=0.4666, b=0.000636))


def mjlab_model():
    return calibration().get("mjlab") or DEFAULT_MJLAB


def envs_for_vram(vram_gb, cal=None):
    """num_envs (multiple of 64, at least 64) whose predicted VRAM fits in vram_gb; None if even 64 do not fit."""
    v = (cal or mjlab_model())["vram_gb"]
    if v["b"] <= 0 or vram_gb <= v["a"]:
        return None
    n = int((vram_gb - v["a"]) / v["b"]) // 64 * 64
    return n if n >= 64 else None


@router.get("/presets")
def presets():
    return PRESETS


@functools.lru_cache(maxsize=1)
def _options():
    code = ("import sys, json; sys.path.insert(0, 'eval'); import stress, oph_extract; "
            "print(json.dumps(dict(dr_sets=stress.DR_SETS, backends=oph_extract.backends_info()), default=list))")
    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=config.OPH_ROOT, capture_output=True, text=True,
                             timeout=120, env=dict(os.environ, MUJOCO_GL="osmesa"))
        return json.loads(out.stdout.strip().splitlines()[-1])
    except Exception as e:
        return dict(error=str(e), dr_sets={}, backends={})


@router.get("/options")
def options():
    o = dict(_options())
    # A backend runs in a worker image, not in the api image: it is available when a worker listens on its queue
    # (checked on every call; the import check of oph_extract.backends_info() only applies inside that worker).
    from .routes_jobs import queue_has_worker
    labels = dict(mediapipe="MediaPipe (CPU, fast)", gvhmr_gmr="GVHMR + GMR (GPU, better 3D)")
    hint = dict(gvhmr_gmr="start the GPU worker: COMPOSE_PROFILES=gvhmr in .env, then docker compose up -d")
    b = {k: dict(v, label=labels.get(k, k)) for k, v in (o.get("backends") or {}).items()}
    for name in b:
        up = queue_has_worker(config.BACKEND_QUEUE.get(name, "extract"))
        b[name].update(available=up, reason="" if up else hint.get(name, "the extract worker is not running"))
    o["backends"] = b
    o["baselines"] = [dict(path=f"artifacts/{d}", name=d) for d in
                      sorted(os.listdir(os.path.join(config.OPH_ROOT, "artifacts")))
                      if os.path.exists(os.path.join(config.OPH_ROOT, "artifacts", d, "policy.onnx"))]
    return o


@router.get("/calibration")
def calibration():
    out = {}
    for b in ("mjlab", "sb3"):
        try:
            s = r().get(f"oph:calibration:{b}")
            out[b] = json.loads(s) if s else None
        except Exception:
            out[b] = None
    return out


def estimate(backend, cfg, calib, budget_gb=None, free_gb=None):
    """Predicted VRAM / RAM / time from the calibration fit; auto-fit num_envs to the VRAM budget."""
    if not calib:
        return dict(available=False, reason="no resource model for this backend")
    if backend == "mjlab":
        n = int(cfg.get("num_envs", 4096))
        v, rs, sp = calib["vram_gb"], calib["rss_gb"], calib["s_per_iter"]
        vram = v["a"] + v["b"] * n
        ram = rs["a"] + rs["b"] * n
        spi = max(sp["a"] + sp["b"] * n, 1e-3)
        iters = int(cfg.get("max_iterations", 30001))
        fit = None
        lim = budget_gb if budget_gb else free_gb
        if lim and v["b"] > 0:
            fit = max(0, int((lim - v["a"]) / v["b"]) // 64 * 64)
        return dict(available=True, vram_gb=vram, ram_gb=ram, seconds=spi * iters, s_per_iter=spi,
                    steps_per_s=n * calib.get("num_steps_per_env", 24) / spi, fit_num_envs=fit,
                    over_budget=bool(budget_gb and vram > budget_gb), device=calib.get("device"))
    n = int(cfg.get("num_envs", 16))
    ram = calib["base_rss_gb"] + calib["per_env_rss_gb"] * n
    sps = min(n, calib.get("cpu_cores") or n) * calib["steps_per_s_per_core"] * 0.6   # 0.6: PPO update overhead
    steps = float(cfg.get("total_steps", 2e6))
    return dict(available=True, vram_gb=0.3 if cfg.get("device", "cuda") == "cuda" else 0.0, ram_gb=ram,
                seconds=steps / max(sps, 1e-6), steps_per_s=sps, fit_num_envs=None, over_budget=False)


@router.post("/estimate")
def post_estimate(body: dict):
    backend = body.get("backend", "mjlab")
    cfg = dict(body.get("config", {}))
    free = None
    g = gpu()
    if g["gpu"]["available"]:
        free = max(x["memory_free_gb"] for x in g["gpu"]["gpus"])
    if backend != "mjlab":
        return dict(available=False, reason="no estimate for SB3: it uses CPU envs; the RAM limit you set is enforced")
    cal = mjlab_model()
    if cfg.get("auto_envs") and cfg.get("vram_budget_gb"):
        n = envs_for_vram(float(cfg["vram_budget_gb"]), cal)
        if n is None:
            return dict(available=False, reason="that VRAM is too small even for 64 envs")
        cfg["num_envs"] = n
    e = estimate(backend, cfg, cal, cfg.get("vram_budget_gb"), free)
    e["num_envs"] = int(cfg.get("num_envs", 4096))
    e["builtin_model"] = bool(cal.get("builtin"))
    ram_lim = cfg.get("max_ram_gb")
    if e.get("available") and ram_lim:
        e["over_ram"] = e["ram_gb"] > ram_lim
    if e.get("available"):
        e["eta_human"] = _human(e["seconds"])
    return e


def _human(s):
    if not math.isfinite(s):
        return "?"
    h, m = divmod(int(s) // 60, 60)
    return f"{h} h {m} min" if h else f"{m} min {int(s) % 60} s"
