"""Job creation per pipeline step, the global job list, cancel, logs, metrics and the live WebSocket stream."""
import os
import json
import time
import asyncio

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from oph_common import config, db, paths
from oph_common.events import r, set_status, publish_global
from oph_common.jobqueue import enqueue
from . import auth

router = APIRouter(prefix="/api", tags=["jobs"])


def _must_project(pid):
    if not db.get_project(pid):
        raise HTTPException(404, "project not found")
    return paths.project_dir(pid)


def _file(proj, rel, what):
    try:
        f = paths.safe_join(proj, rel)
    except ValueError:
        raise HTTPException(400, f"bad {what} path")
    if not os.path.exists(f):
        raise HTTPException(404, f"{what} not found: {rel}")
    return f


def submit(kind, pid, params):
    job = db.create_job(kind, pid, params)
    try:
        enqueue(r(), job["id"], job["queue"])
    except Exception as e:
        set_status(job["id"], "failed", error=f"could not enqueue (is Redis up?): {e}")
        raise HTTPException(503, f"queue unavailable: {e}")
    publish_global(dict(type="job", id=job["id"], status="queued", kind=kind, project_id=pid))
    return db.get_job(job["id"])


# ------------------------------------------------------------------ Pipeline 1
class ExtractReq(BaseModel):
    start_s: float | None = Field(None, ge=0)
    end_s: float | None = Field(None, gt=0)
    fps: float = Field(50.0, ge=10, le=120)
    stance_scale: float = Field(1.0, ge=0.3, le=1.5)
    backend: str = "mediapipe"
    moving_cam: bool = False                       # gvhmr_gmr only
    f_mm: int | None = Field(None, ge=8, le=400)   # gvhmr_gmr only


@router.post("/projects/{pid}/extract")
def extract(pid: str, body: ExtractReq):
    proj = _must_project(pid)
    vids = [f for f in os.listdir(os.path.join(proj, "input")) if f.startswith("video.")] \
        if os.path.isdir(os.path.join(proj, "input")) else []
    if not vids:
        raise HTTPException(400, "upload a video first")
    if body.start_s is not None and body.end_s is not None and body.end_s <= body.start_s:
        raise HTTPException(400, "trim end must be after trim start")
    if body.backend not in ("mediapipe", "gvhmr_gmr"):
        raise HTTPException(400, f"unknown backend {body.backend}")
    q = config.queue_for("extract", body.model_dump())
    if q != "extract" and not queue_has_worker(q):
        raise HTTPException(400, f"no worker is running for the {body.backend} backend: set COMPOSE_PROFILES=gvhmr "
                                 f"in .env and run docker compose up -d (needs an NVIDIA GPU)")
    return submit("extract", pid, dict(body.model_dump(), video=f"input/{vids[0]}"))


def queue_has_worker(queue):
    try:
        from rq import Queue, Worker
        return any(Worker.all(queue=Queue(queue, connection=r())))
    except Exception:
        return False


class RetargetReq(BaseModel):
    pose: str
    stance_scale: float = Field(1.0, ge=0.3, le=1.5)


@router.post("/projects/{pid}/retarget")
def retarget(pid: str, body: RetargetReq):
    proj = _must_project(pid)
    _file(proj, body.pose, "pose file")
    return submit("retarget", pid, body.model_dump())


# ------------------------------------------------------------------ Pipeline 3
class TrainReq(BaseModel):
    backend: str = Field(..., pattern="^(mjlab|sb3)$")
    motion: str
    config: dict = {}
    name: str | None = None


@router.post("/projects/{pid}/train")
def train(pid: str, body: TrainReq):
    proj = _must_project(pid)
    from oph_motion_io import validate_npz, SchemaError
    f = _file(proj, body.motion, "motion")
    try:
        validate_npz(f, "motion")
    except SchemaError as e:
        raise HTTPException(422, detail={"message": "motion file is not a valid training reference",
                                         "problems": e.problems})
    sysinfo = _sysinfo()
    gpu = bool(sysinfo and sysinfo["gpu"]["available"])
    if body.backend == "mjlab" and not gpu and not body.config.get("allow_cpu"):
        raise HTTPException(409, "mjlab needs a GPU and none is available: use the sb3 backend (or allow_cpu)")
    if gpu and body.backend == "mjlab" and body.config.get("fill_gpu"):
        # size the job so the GPU ends up at GPU_TARGET_PERCENT % memory (needs the calibration of this machine)
        from .routes_system import calibration, fill_plan
        cal = calibration().get("mjlab")
        if not cal:
            raise HTTPException(409, "'Fill the GPU' needs a calibration of this GPU: click 'Calibrate estimator' once "
                                     "(1-3 min), or untick 'Fill the GPU' and set num_envs yourself")
        plan = fill_plan(sysinfo, cal, config.GPU_TARGET_PERCENT)
        if not plan:
            raise HTTPException(409, f"no room: the GPU is already above {config.GPU_TARGET_PERCENT} % or too little "
                                     f"memory is left for the minimum 64 envs (stop other GPU jobs first)")
        body.config.update(num_envs=plan["num_envs"], vram_budget_gb=round(plan["budget_gb"], 2))
    if gpu and body.config.get("vram_budget_gb"):
        free = max(g["memory_free_gb"] for g in sysinfo["gpu"]["gpus"])
        if body.config["vram_budget_gb"] > free + 0.25:
            raise HTTPException(409, f"VRAM budget {body.config['vram_budget_gb']:.1f} GB > free VRAM {free:.1f} GB")
    run_id = time.strftime("%Y%m%d_%H%M%S") + ("_" + paths.safe_name(body.name) if body.name else "")
    return submit("train", pid, dict(backend=body.backend, motion=body.motion, config=body.config, run_id=run_id))


@router.post("/projects/{pid}/train/{run_id}/resume")
def resume(pid: str, run_id: str):
    proj = _must_project(pid)
    rd = _file(proj, f"train/{paths.safe_name(run_id)}", "run")
    with open(os.path.join(rd, "config.json")) as f:
        rc = json.load(f)
    active = [j for j in db.list_jobs(project_id=pid, kind="train", status=["queued", "running"])
              if j["params"].get("run_id") == run_id]
    if active:
        raise HTTPException(409, "this run is already queued/running")
    motion = os.path.relpath(rc["motion"]["path"], proj)
    return submit("train", pid, dict(backend=rc["backend"], motion=motion, config=rc["config"], run_id=run_id,
                                     resume=True))


class ExportReq(BaseModel):
    checkpoint: str | None = None
    final: bool = False


@router.post("/projects/{pid}/train/{run_id}/export")
def export(pid: str, run_id: str, body: ExportReq):
    proj = _must_project(pid)
    rd = _file(proj, f"train/{paths.safe_name(run_id)}", "run")
    with open(os.path.join(rd, "config.json")) as f:
        rc = json.load(f)
    return submit("export", pid, dict(run_id=run_id, backend=rc["backend"], checkpoint=body.checkpoint,
                                      final=body.final))


class CalibReq(BaseModel):
    backend: str = "mjlab"
    motion: str
    config: dict = {}
    points: list[int] | None = None


@router.post("/projects/{pid}/calibrate")
def calibrate(pid: str, body: CalibReq):
    proj = _must_project(pid)
    _file(proj, body.motion, "motion")
    return submit("calibrate", pid, body.model_dump())


class MjlabMotionReq(BaseModel):
    motion: str


@router.post("/projects/{pid}/mjlab_motion")
def mjlab_motion(pid: str, body: MjlabMotionReq):
    proj = _must_project(pid)
    _file(proj, body.motion, "motion")
    return submit("mjlab_motion", pid, body.model_dump())


# ------------------------------------------------------------------ Pipeline 4
class EvalReq(BaseModel):
    policy: str
    motion: str | None = None
    mode: str = Field("stress", pattern="^(stress|standard)$")
    conditions: list[str] = ["nominal", "dr_v1"]
    custom: dict = {}
    latency_sweep_ms: list[float] = []
    episodes: int = Field(20, ge=1, le=1000)
    seed: int = 1000
    weights: dict | None = None
    condition_weights: dict | None = None
    baseline: str | None = None
    videos: bool = False          # metrics only by default; best/median/worst clips are opt-in (slow)
    video_condition: str | None = None
    grid_reps: int = Field(5, ge=0, le=50)


@router.post("/projects/{pid}/eval")
def evaluate(pid: str, body: EvalReq):
    proj = _must_project(pid)
    if body.policy.startswith("artifacts/"):
        pdir = paths.safe_join(config.OPH_ROOT, body.policy)
    else:
        pdir = _file(proj, body.policy, "policy")
    if not os.path.exists(os.path.join(pdir, "policy.onnx")):
        raise HTTPException(400, "policy folder has no policy.onnx")
    if body.motion:
        _file(proj, body.motion, "reference motion")
    if body.baseline and not body.baseline.startswith("artifacts/"):
        _file(proj, body.baseline, "baseline report")
    bad = [c for c in body.custom if c in ("nominal", "dr_v1", "dr_v2")]
    if bad:
        raise HTTPException(400, f"custom condition names clash with frozen sets: {bad}")
    eval_id = time.strftime("%Y%m%d_%H%M%S")
    vid = "input/video_norm.mp4" if os.path.exists(os.path.join(proj, "input", "video_norm.mp4")) else None
    return submit("eval", pid, dict(body.model_dump(), eval_id=eval_id, video=vid))


class PolicyCfg(BaseModel):
    motion: str | None = None
    motion_mjlab: str | None = None


@router.post("/projects/{pid}/policies/{name}/configure")
def configure_policy(pid: str, name: str, body: PolicyCfg):
    proj = _must_project(pid)
    pj_path = _file(proj, f"policies/{paths.safe_name(name)}/policy.json", "policy.json")
    with open(pj_path) as f:
        pj = json.load(f)
    if body.motion:
        pj["motion"] = _file(proj, body.motion, "motion")
        if pj["type"] == "sb3_onnx":
            pj["env_kwargs"]["motion_file"] = pj["motion"]
    if body.motion_mjlab:
        pj["motion_mjlab"] = _file(proj, body.motion_mjlab, "mjlab motion")
    with open(pj_path, "w") as f:
        json.dump(pj, f, indent=1)
    return pj


# ------------------------------------------------------------------ jobs
def _sysinfo():
    try:
        s = r().get("oph:sysinfo")
        return json.loads(s) if s else None
    except Exception:
        return None


def _public(j):
    return j


@router.get("/jobs")
def jobs(status: str | None = None, project_id: str | None = None, kind: str | None = None, limit: int = 200):
    st = status.split(",") if status else None
    out = db.list_jobs(project_id=project_id, status=st, kind=kind, limit=limit)
    names = {p["id"]: p["name"] for p in db.list_projects()}
    for j in out:
        j["project_name"] = names.get(j["project_id"])
        j.pop("traceback", None)
    return out


@router.get("/jobs/{jid}")
def job(jid: str):
    j = db.get_job(jid)
    if not j:
        raise HTTPException(404, "job not found")
    return j


@router.post("/jobs/{jid}/cancel")
def cancel(jid: str):
    j = db.get_job(jid)
    if not j:
        raise HTTPException(404, "job not found")
    if j["status"] not in ("queued", "running"):
        return {"ok": True, "status": j["status"]}
    r().set(f"oph:job:{jid}:cancel", "1", ex=7 * 86400)
    if j["status"] == "queued":
        set_status(jid, "cancelled")
        return {"ok": True, "status": "cancelled"}
    return {"ok": True, "status": "cancelling"}


@router.get("/jobs/{jid}/log")
def log(jid: str, tail: int = 2000):
    f = os.path.join(config.DATA_ROOT, "jobs", paths.safe_name(jid), "log.txt")
    if not os.path.exists(f):
        return {"lines": []}
    with open(f, errors="replace") as fh:
        lines = fh.read().splitlines()
    return {"lines": lines[-tail:], "total": len(lines)}


@router.get("/jobs/{jid}/metrics")
def metrics(jid: str):
    f = os.path.join(config.DATA_ROOT, "jobs", paths.safe_name(jid), "metrics.jsonl")
    if not os.path.exists(f):
        return []
    with open(f) as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


@router.websocket("/jobs/{jid}/ws")
async def job_ws(ws: WebSocket, jid: str):
    """Sends {"type":"snapshot", job, lines} then live messages from Redis pub/sub (log/progress/metric/status)."""
    if not auth.is_authenticated(ws.cookies):
        await ws.close(code=4401)
        return
    await ws.accept()
    import redis.asyncio as aioredis
    ar = aioredis.Redis.from_url(config.REDIS_URL, decode_responses=True)
    ps = ar.pubsub()
    await ps.subscribe(f"oph:job:{jid}")
    try:
        j = db.get_job(jid)
        tail = await ar.lrange(f"oph:job:{jid}:tail", -300, -1)
        await ws.send_text(json.dumps(dict(type="snapshot", job=j, lines=tail), default=str))
        last_ping = time.time()
        while True:
            msg = await ps.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg.get("type") == "message":
                await ws.send_text(msg["data"])
            elif time.time() - last_ping > 20:
                last_ping = time.time()
                await ws.send_text(json.dumps({"type": "ping"}))
            await asyncio.sleep(0)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await ps.unsubscribe()
        await ps.aclose()
        await ar.aclose()


@router.websocket("/events/ws")
async def events_ws(ws: WebSocket):
    """Global job status changes (Jobs page, stepper badges)."""
    if not auth.is_authenticated(ws.cookies):
        await ws.close(code=4401)
        return
    await ws.accept()
    import redis.asyncio as aioredis
    ar = aioredis.Redis.from_url(config.REDIS_URL, decode_responses=True)
    ps = ar.pubsub()
    await ps.subscribe("oph:events")
    try:
        last_ping = time.time()
        while True:
            msg = await ps.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg.get("type") == "message":
                await ws.send_text(msg["data"])
            elif time.time() - last_ping > 20:
                last_ping = time.time()
                await ws.send_text(json.dumps({"type": "ping"}))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        await ps.unsubscribe()
        await ps.aclose()
        await ar.aclose()
