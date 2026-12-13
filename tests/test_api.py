"""API: login required, projects, chunked upload with validation, file download with Range, path traversal."""
import io
import os
import importlib

import numpy as np
import pytest

pytest.importorskip("fastapi")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("OPH_DB", str(tmp_path / "t.db"))
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    monkeypatch.setenv("AUTH_DISABLED", "0")
    monkeypatch.setenv("UPLOAD_CHUNK_MB", "1")
    import oph_common.config as C
    importlib.reload(C)
    import oph_common.db, oph_common.paths
    importlib.reload(oph_common.paths)
    importlib.reload(oph_common.db)
    import oph_api.auth as A
    importlib.reload(A)
    import oph_api.routes_uploads as U
    importlib.reload(U)
    import oph_api.main as M
    importlib.reload(M)
    from fastapi.testclient import TestClient
    with TestClient(M.app) as c:
        yield c


def login(c):
    assert c.post("/api/auth/login", json={"password": "wrong"}).status_code == 401
    assert c.post("/api/auth/login", json={"password": "s3cret"}).status_code == 200


def motion_bytes(T=30, broken=False):
    q = np.zeros((T, 36))
    q[:, 2], q[:, 3] = 0.79, 1.0
    b = io.BytesIO()
    np.savez(b, qpos=q[:, :30] if broken else q, qvel=np.zeros((T, 35)), fps=50.0)
    return b.getvalue()


def upload(c, pid, kind, name, data, chunk=None):
    r = c.post("/api/uploads", json=dict(project_id=pid, kind=kind, filename=name, size=len(data)))
    assert r.status_code == 200, r.text
    uid, cs = r.json()["id"], chunk or r.json()["chunk_size"]
    off = 0
    while off < len(data):
        r = c.put(f"/api/uploads/{uid}?offset={off}", content=data[off:off + cs])
        assert r.status_code == 200, r.text
        off = r.json()["received"]
    return c.post(f"/api/uploads/{uid}/complete", json={})


def test_requires_login(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/projects").status_code == 401
    assert client.get("/api/auth/check").status_code == 401
    login(client)
    assert client.get("/api/projects").status_code == 200
    assert client.get("/api/auth/check").status_code == 200


def test_project_upload_and_download(client):
    login(client)
    pid = client.post("/api/projects", json={"name": "demo"}).json()["id"]
    data = motion_bytes()
    r = upload(client, pid, "motion", "mine.npz", data, chunk=1000)
    assert r.status_code == 200, r.text
    rel = r.json()["path"]
    assert rel == "motions/uploaded_mine.npz"
    st = client.get(f"/api/projects/{pid}").json()
    assert any(m["path"] == rel and m["kind"] == "motion" for m in st["motions"])
    full = client.get(f"/api/projects/{pid}/files/{rel}")
    assert full.content == data
    part = client.get(f"/api/projects/{pid}/files/{rel}", headers={"Range": "bytes=0-9"})
    assert part.status_code == 206 and part.content == data[:10]
    assert client.get(f"/api/projects/{pid}/files/../../t.db").status_code in (400, 404)


def test_upload_validation(client):
    login(client)
    pid = client.post("/api/projects", json={"name": "v"}).json()["id"]
    r = upload(client, pid, "motion", "bad.npz", motion_bytes(broken=True))
    assert r.status_code == 422
    assert any("qpos" in p for p in r.json()["detail"]["problems"])
    r = client.post("/api/uploads", json=dict(project_id=pid, kind="video", filename="x.exe", size=10))
    assert r.status_code == 400
    r = client.post("/api/uploads", json=dict(project_id=pid, kind="video", filename="x.mp4", size=10**13))
    assert r.status_code == 413


def test_resume_offset_mismatch(client):
    login(client)
    pid = client.post("/api/projects", json={"name": "r"}).json()["id"]
    data = motion_bytes()
    uid = client.post("/api/uploads", json=dict(project_id=pid, kind="motion", filename="a.npz",
                                                size=len(data))).json()["id"]
    client.put(f"/api/uploads/{uid}?offset=0", content=data[:500])
    r = client.put(f"/api/uploads/{uid}?offset=0", content=data[:500])
    assert r.status_code == 409 and r.json()["detail"]["received"] == 500
    assert client.get(f"/api/uploads/{uid}").json()["received"] == 500


def test_editor_routes(client):
    from conftest import OPH
    login(client)
    pid = client.post("/api/projects", json={"name": "ed"}).json()["id"]
    q = np.load(os.path.join(OPH, "motions", "dance_g1_14s.npz"))
    b = io.BytesIO()
    np.savez(b, qpos=q["qpos"][:80], qvel=q["qvel"][:80], fps=float(q["fps"]))
    rel = upload(client, pid, "motion", "m.npz", b.getvalue()).json()["path"]
    d = client.get(f"/api/projects/{pid}/editor/load", params={"motion": rel}).json()
    assert d["frames"] == 80 and len(d["qpos"][0]) == 36 and "counts" in d["flags"]
    f0 = d["qpos"][10]
    r = client.post(f"/api/projects/{pid}/editor/ik", json={"qpos": f0, "targets": {"left_wrist_roll_link": [0.3, 0.3, 1.0]},
                                                             "pinned": ["left_ankle_roll_link"]}).json()
    assert len(r["qpos"]) == 36 and r["error_m"]["left_wrist_roll_link"] >= 0
    s = client.post(f"/api/projects/{pid}/editor/smooth", json={"qpos": d["qpos"], "fps": d["fps"], "window": 9, "start": 5, "end": 40})
    assert s.status_code == 200 and len(s.json()["qpos"]) == 80
    assert client.post(f"/api/projects/{pid}/editor/smooth", json={"qpos": d["qpos"], "fps": d["fps"], "window": 9, "start": 5,
                                                                    "end": 8}).status_code == 422
    assert client.put(f"/api/projects/{pid}/editor/draft", json={"motion": rel, "qpos": d["qpos"]}).status_code == 200
    assert client.get(f"/api/projects/{pid}/editor/draft").json()["motion"] == rel
    v = client.post(f"/api/projects/{pid}/editor/validate", json={"qpos": d["qpos"], "fps": d["fps"]}).json()
    assert "static_balance" in v and "open_loop" in v
    sv = client.post(f"/api/projects/{pid}/editor/save", json={"qpos": s.json()["qpos"], "fps": d["fps"], "note": "t"}).json()
    assert sv["version"] == 1 and sv["path"] == "motions/motion_corrected_v1.npz"
    st = client.get(f"/api/projects/{pid}").json()
    assert st["steps"]["correct"] == "done"
    assert client.post(f"/api/projects/{pid}/editor/ik", json={"qpos": f0, "targets": {"nope": [0, 0, 1]}}).status_code == 422


def test_gvhmr_backend_needs_its_worker(client):
    login(client)
    pid = client.post("/api/projects", json={"name": "g"}).json()["id"]
    from oph_common import paths
    os.makedirs(paths.project_dir(pid, "input"), exist_ok=True)
    open(paths.project_dir(pid, "input", "video.mp4"), "wb").close()
    r = client.post(f"/api/projects/{pid}/extract", json={"backend": "gvhmr_gmr"})
    assert r.status_code == 400 and "COMPOSE_PROFILES=gvhmr" in r.json()["detail"]
    assert client.post(f"/api/projects/{pid}/extract", json={"backend": "nope"}).status_code == 400
    b = client.get("/api/options").json()["backends"]
    assert b["gvhmr_gmr"]["available"] is False


def test_fill_gpu_plan():
    """'Fill the GPU': num_envs so that total VRAM in use (others included) reaches pct % of the card."""
    from oph_api.routes_system import fill_plan
    cal = dict(vram_gb=dict(a=1.0, b=0.001))
    g = dict(gpu=dict(available=True, gpus=[dict(memory_total_gb=8.0, memory_used_gb=0.4, memory_free_gb=7.6)]))
    p = fill_plan(g, cal, 70)
    assert abs(p["budget_gb"] - 5.2) < 1e-9                       # 70 % of 8 GB = 5.6 GB, 0.4 GB used by others
    assert p["num_envs"] == 4160 and p["num_envs"] % 64 == 0
    assert 0.4 + 1.0 + 0.001 * p["num_envs"] <= 5.6               # predicted total stays within the target
    g["gpu"]["gpus"][0]["memory_used_gb"] = 5.7                   # already above the target -> no plan
    assert fill_plan(g, cal, 70) is None
