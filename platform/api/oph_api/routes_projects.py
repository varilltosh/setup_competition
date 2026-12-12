"""Projects: list/create/delete, the per-step state the stepper UI renders, and file downloads (Range-capable)."""
import os
import re
import glob
import json
import shutil

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from oph_common import config, db, paths

router = APIRouter(prefix="/api/projects", tags=["projects"])


class NewProject(BaseModel):
    name: str
    description: str = ""


def _must(pid):
    p = db.get_project(pid)
    if not p:
        raise HTTPException(404, "project not found")
    return p


@router.get("")
def list_projects():
    out = []
    for p in db.list_projects():
        jobs = db.list_jobs(project_id=p["id"], limit=50)
        p["steps"] = _step_status(p["id"], jobs)
        out.append(p)
    return out


@router.post("")
def create_project(body: NewProject):
    p = db.create_project(body.name.strip() or "untitled", {"description": body.description})
    for sub in ("input", "poses", "motions", "train", "eval", "policies"):
        os.makedirs(paths.project_dir(p["id"], sub), exist_ok=True)
    return p


@router.delete("/{pid}")
def delete_project(pid: str):
    _must(pid)
    active = db.list_jobs(project_id=pid, status=["queued", "running"])
    if active:
        raise HTTPException(409, f"{len(active)} job(s) still queued/running: cancel them first")
    shutil.rmtree(paths.project_dir(pid), ignore_errors=True)
    db.delete_project(pid)
    return {"ok": True}


def _exists(pid, rel):
    return os.path.exists(paths.project_dir(pid, rel))


def _step_status(pid, jobs):
    def last(kinds):
        for j in jobs:
            if j["kind"] in kinds:
                return j
        return None
    s = {}
    for step, kinds, done_file in (("extract", ("extract", "retarget"), "motions/motion_raw.npz"),
                                   ("correct", (), "motions/motion_corrected.npz"),
                                   ("train", ("train",), None), ("evaluate", ("eval",), None)):
        j = last(kinds) if kinds else None
        st = j["status"] if j else None
        if st in (None, "done", "failed", "cancelled", "interrupted"):
            if step == "extract" and glob.glob(paths.project_dir(pid, "motions", "*.npz")):
                st = "done" if st in (None, "done") else st      # motion extracted or uploaded
            elif done_file and _exists(pid, done_file):
                st = "done" if st in (None, "done") else st
            elif step == "train" and glob.glob(paths.project_dir(pid, "train", "*", "policy.onnx")):
                st = "done"
            elif step == "evaluate" and glob.glob(paths.project_dir(pid, "eval", "*", "report.*")):
                st = "done"
        s[step] = st or "todo"
    return s


def _motion_files(pid):
    out = []
    for f in sorted(glob.glob(paths.project_dir(pid, "motions", "*.npz"))):
        rel = os.path.relpath(f, paths.project_dir(pid))
        info = dict(path=rel, name=os.path.basename(f), size=os.path.getsize(f), mtime=os.path.getmtime(f))
        try:
            from oph_motion_io import validate_npz
            kind, i = validate_npz(f)
            info.update(kind=kind, frames=i.get("frames"), fps=i.get("fps"), duration_s=i.get("duration_s"))
        except Exception as e:
            info.update(kind="invalid", error=str(e))
        out.append(info)
    return out


def _runs(pid, jobs):
    runs = []
    for d in sorted(glob.glob(paths.project_dir(pid, "train", "*")), key=os.path.getmtime, reverse=True):
        rid = os.path.basename(d)
        cfg = {}
        try:
            with open(os.path.join(d, "config.json")) as f:
                cfg = json.load(f)
        except OSError:
            pass
        ck = sorted(glob.glob(os.path.join(d, "checkpoints", "model_*.pt")) +
                    glob.glob(os.path.join(d, "sb3", "checkpoints", "ppo_*_steps.zip")) +
                    glob.glob(os.path.join(d, "sb3", "final")),
                    key=lambda f: int((re.findall(r"(\d+)", os.path.basename(f)) or [10**12])[-1]))
        exports = []
        for e in sorted(glob.glob(os.path.join(d, "exports", "*"))):
            par = {}
            for pj in ("parity.json",):
                try:
                    with open(os.path.join(e, pj)) as f:
                        x = json.load(f)
                    par = x.get("summary", x)
                except OSError:
                    pass
            exports.append(dict(name=os.path.basename(e), dir=os.path.relpath(e, paths.project_dir(pid)),
                                has_onnx=os.path.exists(os.path.join(e, "policy.onnx")), parity=par))
        job = next((j for j in jobs if j["kind"] == "train" and j["params"].get("run_id") == rid), None)
        runs.append(dict(run_id=rid, backend=cfg.get("backend"), created=cfg.get("created"), config=cfg.get("config"),
                         motion=cfg.get("motion"), job=job and {k: job[k] for k in ("id", "status", "progress",
                                                                                     "error", "result")},
                         checkpoints=[os.path.relpath(c, d) for c in ck], exports=exports,
                         final_policy=os.path.exists(os.path.join(d, "policy.onnx"))))
    return runs


def _policies(pid):
    pol = []
    for d in glob.glob(paths.project_dir(pid, "train", "*", "exports", "*")) + \
            glob.glob(paths.project_dir(pid, "policies", "*")):
        if os.path.exists(os.path.join(d, "policy.onnx")):
            t = None
            try:
                with open(os.path.join(d, "policy.json")) as f:
                    t = json.load(f).get("type")
            except (OSError, ValueError):
                pass
            pol.append(dict(path=os.path.relpath(d, paths.project_dir(pid)), type=t, source="project"))
    for d in glob.glob(os.path.join(config.OPH_ROOT, "artifacts", "*")):
        if os.path.exists(os.path.join(d, "policy.onnx")):
            pol.append(dict(path=os.path.relpath(d, config.OPH_ROOT), type="mjlab_onnx", source="baseline"))
    return pol


def _evals(pid, jobs):
    ev = []
    for d in sorted(glob.glob(paths.project_dir(pid, "eval", "*")), key=os.path.getmtime, reverse=True):
        eid = os.path.basename(d)
        rep = None
        try:
            with open(os.path.join(d, "report.json")) as f:
                r = json.load(f)
            rep = dict(overall_score=r["overall_score"], policy=r["policy"], policy_type=r["policy_type"],
                       gate=r.get("champion_gate", {}).get("pass_"),
                       conditions={k: dict(scores=v["scores"], success=v["metrics"]["success"])
                                   for k, v in r["conditions"].items()})
        except (OSError, ValueError, KeyError):
            pass
        req = {}
        try:
            with open(os.path.join(d, "request.json")) as f:
                req = json.load(f)
        except OSError:
            pass
        job = next((j for j in jobs if j["kind"] == "eval" and j["params"].get("eval_id") == eid), None)
        ev.append(dict(eval_id=eid, request=req, report=rep,
                       has_report_md=os.path.exists(os.path.join(d, "report.md")),
                       videos=sorted(os.path.relpath(v, paths.project_dir(pid))
                                     for v in glob.glob(os.path.join(d, "videos", "*.mp4"))),
                       job=job and {k: job[k] for k in ("id", "status", "progress", "error")}))
    return ev


@router.get("/{pid}")
def project_state(pid: str):
    p = _must(pid)
    jobs = db.list_jobs(project_id=pid, limit=500)
    files = {k: _exists(pid, v) and v for k, v in dict(
        video_norm="input/video_norm.mp4", pose="poses/pose.npz", pose_check="poses/pose_check.mp4",
        motion_raw="motions/motion_raw.npz", preview="motions/preview.mp4", quality="motions/quality.json",
        motion_corrected="motions/motion_corrected.npz", draft="motions/draft.json").items()}
    vids = glob.glob(paths.project_dir(pid, "input", "video.*"))
    files["video"] = os.path.relpath(vids[0], paths.project_dir(pid)) if vids else False
    return dict(project=p, steps=_step_status(pid, jobs), files=files, motions=_motion_files(pid),
                runs=_runs(pid, jobs), policies=_policies(pid), evals=_evals(pid, jobs),
                jobs=[{k: j[k] for k in ("id", "kind", "status", "progress", "stage", "created", "started",
                                         "finished", "error", "params", "result")} for j in jobs[:50]])


@router.get("/{pid}/files/{rel:path}")
def get_file(pid: str, rel: str, download: bool = False):
    _must(pid)
    try:
        f = paths.safe_join(paths.project_dir(pid), rel)
    except ValueError:
        raise HTTPException(400, "bad path")
    if not os.path.isfile(f):
        raise HTTPException(404, "file not found")
    return FileResponse(f, filename=os.path.basename(f) if download else None,
                        headers={"Cache-Control": "no-cache"})


@router.get("/{pid}/json/{rel:path}")
def get_json(pid: str, rel: str):
    _must(pid)
    f = paths.safe_join(paths.project_dir(pid), rel)
    if not os.path.isfile(f) or not f.endswith(".json"):
        raise HTTPException(404, "not found")
    with open(f) as fh:
        return json.load(fh)


@router.get("/{pid}/text/{rel:path}")
def get_text(pid: str, rel: str):
    _must(pid)
    f = paths.safe_join(paths.project_dir(pid), rel)
    if not os.path.isfile(f) or os.path.splitext(f)[1] not in (".md", ".csv", ".txt", ".log"):
        raise HTTPException(404, "not found")
    with open(f, errors="replace") as fh:
        return {"text": fh.read()[-2_000_000:]}
