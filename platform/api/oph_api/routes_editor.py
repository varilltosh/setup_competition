"""Pose-correction editor endpoints (Pipeline 2). Heavy numeric work runs in a thread pool (FastAPI sync routes)."""
import os
import json
import time

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from oph_common import db, paths

router = APIRouter(prefix="/api/projects/{pid}/editor", tags=["editor"])


def _proj(pid):
    if not db.get_project(pid):
        raise HTTPException(404, "project not found")
    return paths.project_dir(pid)


def _core():
    from . import editor_core
    return editor_core


def _bad(e):
    raise HTTPException(422, str(e))


@router.get("/load")
def load(pid: str, motion: str = "motions/motion_raw.npz"):
    proj = _proj(pid)
    from oph_motion_io import validate_npz, load_npz, SchemaError
    try:
        f = paths.safe_join(proj, motion)
    except ValueError:
        raise HTTPException(400, "bad path")
    if not os.path.exists(f):
        raise HTTPException(404, f"{motion} not found")
    try:
        kind, info = validate_npz(f)
    except SchemaError as e:
        raise HTTPException(422, detail={"message": "invalid motion file", "problems": e.problems})
    if kind != "motion":
        raise HTTPException(422, detail={"message": f"this is a {kind} file; the editor needs a motion (qpos) file",
                                         "problems": ["pose files: run 'Retarget' first (Extract step)"]})
    d = load_npz(f)
    C = _core()
    q = C.as_qpos(d["qpos"])
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    off = float(np.asarray(d["video_offset_s"]).reshape(-1)[0]) if "video_offset_s" in d else 0.0
    pose = os.path.join(proj, "poses", "pose.npz")
    vis = None
    overlay = None
    if os.path.exists(pose):
        pz = np.load(pose)
        if len(pz["poses"]) == len(q):
            vis = pz["visibility"] if "visibility" in pz.files else None
            stance = float(np.asarray(d["stance_scale"]).reshape(-1)[0]) if "stance_scale" in d else 1.0
            overlay = C.skeleton_overlay(q, pose, stance)
    fl = C.flags(q, fps, vis)
    video = "input/video_norm.mp4" if os.path.exists(os.path.join(proj, "input", "video_norm.mp4")) else None
    return dict(motion=motion, fps=fps, frames=len(q), video_offset_s=off, video=video,
                qpos=np.round(q, 6).tolist(), flags=fl, overlay=overlay, joint_names=C.joint_names(),
                limits=C.model().jnt_range[1:].tolist())


class QReq(BaseModel):
    qpos: list[list[float]]
    fps: float = Field(..., gt=0)


class IKReq(BaseModel):
    qpos: list[float]
    targets: dict[str, list[float]]
    pinned: list[str] = []
    move_root: bool = False
    iters: int = Field(60, ge=1, le=500)


@router.post("/ik")
def ik(pid: str, body: IKReq):
    _proj(pid)
    C = _core()
    m = C.model()
    try:
        for b in list(body.targets) + body.pinned:
            m.body(b)
        q, err = C.ik_frame(np.asarray(body.qpos, float), body.targets, body.pinned, body.iters, body.move_root)
    except (KeyError, ValueError) as e:
        _bad(e)
    return dict(qpos=np.round(q, 6).tolist(), error_m=err)


class SmoothReq(QReq):
    window: int = Field(9, ge=3, le=101)
    order: int = Field(3, ge=1, le=7)
    start: int = 0
    end: int | None = None


@router.post("/smooth")
def smooth(pid: str, body: SmoothReq):
    _proj(pid)
    try:
        q = _core().smooth(body.qpos, body.window, body.order, body.start, body.end)
    except ValueError as e:
        _bad(e)
    return dict(qpos=np.round(q, 6).tolist())


class RangeReq(QReq):
    start: int = 0
    end: int | None = None


@router.post("/mirror")
def mirror(pid: str, body: RangeReq):
    _proj(pid)
    try:
        q = _core().mirror(body.qpos, body.start, body.end)
    except ValueError as e:
        _bad(e)
    return dict(qpos=np.round(q, 6).tolist())


@router.post("/refloor")
def refloor(pid: str, body: QReq):
    _proj(pid)
    try:
        q, _ = _core().refloor(body.qpos, body.fps)
    except ValueError as e:
        _bad(e)
    return dict(qpos=np.round(q, 6).tolist())


@router.post("/flags")
def flags(pid: str, body: QReq):
    _proj(pid)
    try:
        return _core().flags(body.qpos, body.fps)
    except ValueError as e:
        _bad(e)


@router.post("/validate")
def validate(pid: str, body: QReq):
    _proj(pid)
    if len(body.qpos) > 50 * 600:
        raise HTTPException(413, "motion too long for interactive validation (max 10 min at 50 fps)")
    try:
        t0 = time.time()
        r = _core().validate(body.qpos, body.fps)
        r["seconds"] = time.time() - t0
        return r
    except ValueError as e:
        _bad(e)


class SaveReq(QReq):
    video_offset_s: float = 0.0
    note: str = ""
    edits: list = []
    refloor: bool = False
    source: str | None = None


@router.post("/save")
def save(pid: str, body: SaveReq):
    proj = _proj(pid)
    try:
        r = _core().save_corrected(os.path.join(proj, "motions"), body.qpos, body.fps, body.video_offset_s,
                                   body.note, body.edits[-500:], body.refloor, body.source)
    except ValueError as e:
        _bad(e)
    r["path"] = os.path.relpath(r["path"], proj)
    r["latest"] = os.path.relpath(r["latest"], proj)
    from oph_common import s3sync
    s3sync.upload([os.path.join(proj, r["path"])], pid, "motions")
    return r


@router.get("/draft")
def get_draft(pid: str):
    f = os.path.join(_proj(pid), "motions", "draft.json")
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        return json.load(fh)


@router.put("/draft")
def put_draft(pid: str, body: dict):
    f = os.path.join(_proj(pid), "motions", "draft.json")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    body["saved_at"] = time.time()
    tmp = f + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(body, fh)
    os.replace(tmp, f)
    return {"ok": True, "saved_at": body["saved_at"]}


@router.delete("/draft")
def delete_draft(pid: str):
    f = os.path.join(_proj(pid), "motions", "draft.json")
    if os.path.exists(f):
        os.remove(f)
    return {"ok": True}
