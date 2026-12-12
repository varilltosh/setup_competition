"""
Chunked, resumable uploads (large videos over slow links; nginx only ever sees one chunk per request):

  POST /api/uploads                {project_id, kind, filename, size}  -> {id, chunk_size, received}
  GET  /api/uploads/{id}                                               -> {received, size}   (resume point)
  PUT  /api/uploads/{id}?offset=N  raw bytes (<= chunk_size)           -> {received}  (409 + received if N mismatches)
  POST /api/uploads/{id}/complete  {name?}                             -> validated file placed in the project

kinds: video (mp4/mov/webm/mkv/avi), motion (training-schema npz), pose (MediaPipe pose npz), mjlab_motion (npz),
       policy_onnx / policy_json (policies/<name>/)
"""
import os
import json
import time
import shutil

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from oph_common import config, db, paths

router = APIRouter(prefix="/api/uploads", tags=["uploads"])
EXT = dict(video=(".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"), motion=(".npz",), pose=(".npz",),
           mjlab_motion=(".npz",), policy_onnx=(".onnx",), policy_json=(".json",))
CHUNK = config.UPLOAD_CHUNK_MB * 2**20


class NewUpload(BaseModel):
    project_id: str
    kind: str
    filename: str
    size: int


class Complete(BaseModel):
    name: str | None = None


def _meta_path(uid):
    if not paths.SAFE.match(uid):
        raise HTTPException(400, "bad upload id")
    return os.path.join(paths.uploads_dir(), uid + ".json"), os.path.join(paths.uploads_dir(), uid + ".part")


def _load(uid):
    mp, part = _meta_path(uid)
    if not os.path.exists(mp):
        raise HTTPException(404, "upload not found (expired?)")
    with open(mp) as f:
        return json.load(f), part


@router.post("")
def start(body: NewUpload):
    if not db.get_project(body.project_id):
        raise HTTPException(404, "project not found")
    if body.kind not in EXT:
        raise HTTPException(400, f"unknown kind {body.kind}; one of {list(EXT)}")
    ext = os.path.splitext(body.filename)[1].lower()
    if ext not in EXT[body.kind]:
        raise HTTPException(400, f"{body.kind} must be one of {', '.join(EXT[body.kind])} (got '{ext or 'no extension'}')")
    if body.size <= 0 or body.size > config.MAX_UPLOAD_MB * 2**20:
        raise HTTPException(413, f"file is {body.size / 2**20:.0f} MB; the limit is {config.MAX_UPLOAD_MB} MB "
                                 f"(MAX_UPLOAD_MB in .env)")
    free = shutil.disk_usage(config.DATA_ROOT).free
    if body.size > free - 2**30:
        raise HTTPException(507, f"not enough disk space on the data volume ({free / 2**30:.1f} GB free)")
    uid = db.new_id(16)
    mp, part = _meta_path(uid)
    open(part, "wb").close()
    with open(mp, "w") as f:
        json.dump(dict(body.model_dump(), ext=ext, created=time.time()), f)
    return {"id": uid, "chunk_size": CHUNK, "received": 0}


@router.get("/{uid}")
def status(uid: str):
    meta, part = _load(uid)
    return {"received": os.path.getsize(part), "size": meta["size"], "chunk_size": CHUNK}


@router.put("/{uid}")
async def chunk(uid: str, request: Request, offset: int):
    meta, part = _load(uid)
    have = os.path.getsize(part)
    if offset != have:
        raise HTTPException(409, detail={"message": "offset mismatch", "received": have})
    data = await request.body()
    if len(data) > CHUNK + 1024:
        raise HTTPException(413, f"chunk larger than {CHUNK} bytes")
    if have + len(data) > meta["size"]:
        raise HTTPException(400, "more data than announced")
    with open(part, "ab") as f:
        f.write(data)
    return {"received": have + len(data)}


@router.post("/{uid}/complete")
def complete(uid: str, body: Complete):
    meta, part = _load(uid)
    if os.path.getsize(part) != meta["size"]:
        raise HTTPException(400, f"incomplete upload: {os.path.getsize(part)} of {meta['size']} bytes")
    pid, kind = meta["project_id"], meta["kind"]
    proj = paths.project_dir(pid)
    base = paths.safe_name(body.name or os.path.splitext(meta["filename"])[0])
    try:
        if kind == "video":
            for old in os.listdir(os.path.join(proj, "input")) if os.path.isdir(os.path.join(proj, "input")) else []:
                if old.startswith("video."):
                    os.remove(os.path.join(proj, "input", old))
            dest = os.path.join(proj, "input", "video" + meta["ext"])
            info = {"filename": meta["filename"], "size": meta["size"]}
        elif kind in ("motion", "pose", "mjlab_motion"):
            from oph_motion_io import validate_npz, SchemaError
            try:
                k, info = validate_npz(part)
            except SchemaError as e:
                raise HTTPException(422, detail={"message": f"invalid {kind} file", "problems": e.problems})
            if k != kind:
                raise HTTPException(422, detail={"message": f"this is a {k} file, not a {kind} file",
                                                 "problems": [f"detected kind: {k}"]})
            sub = dict(motion="motions", pose="poses", mjlab_motion="motions/mjlab")[kind]
            dest = os.path.join(proj, sub, f"uploaded_{base}.npz")
        elif kind == "policy_onnx":
            with open(part, "rb") as f:
                if f.read(2) not in (b"\x08\x01", b"\x08\x02", b"\x08\x03", b"\x08\x04", b"\x08\x05", b"\x08\x06",
                                     b"\x08\x07", b"\x08\x08", b"\x08\x09", b"\x08\x0a"):
                    raise HTTPException(422, "not an ONNX model (bad header)")
            dest = os.path.join(proj, "policies", base, "policy.onnx")
            info = {"size": meta["size"]}
        elif kind == "policy_json":
            with open(part) as f:
                try:
                    pj = json.load(f)
                except ValueError as e:
                    raise HTTPException(422, f"policy.json is not valid JSON: {e}")
            problems = check_policy_json(pj, proj)
            if pj.get("type") == "mjlab_onnx":
                pj["model_xml"] = "eval/models/mjlab_g1/scene.xml"      # the frozen training model in sim-eval
            dest = os.path.join(proj, "policies", base, "policy.json")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w") as f:
                json.dump(pj, f, indent=1)
            os.remove(part)
            os.remove(_meta_path(uid)[0])
            return {"path": os.path.relpath(dest, proj), "warnings": problems}
        else:
            raise HTTPException(400, "unknown kind")
    except HTTPException:
        os.remove(part)
        os.remove(_meta_path(uid)[0])
        raise
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.move(part, dest)
    os.remove(_meta_path(uid)[0])
    return {"path": os.path.relpath(dest, proj), "info": info}


def check_policy_json(pj, proj):
    t = pj.get("type")
    if t not in ("mjlab_onnx", "sb3_onnx"):
        raise HTTPException(422, f"policy.json 'type' must be mjlab_onnx or sb3_onnx (got {t!r})")
    warn = []
    for k in (("motion", "motion_mjlab") if t == "mjlab_onnx" else ("motion",)):
        v = pj.get(k)
        if not v or not os.path.exists(v if os.path.isabs(v) else os.path.join(proj, v)):
            warn.append(f"'{k}' ({v}) not found: set the reference motion(s) before evaluating "
                        f"(Evaluate step -> policy -> reference)")
    if t == "sb3_onnx" and "env_kwargs" not in pj:
        raise HTTPException(422, "sb3_onnx policy.json needs env_kwargs (written by tools/sb3_export_onnx.py)")
    return warn
