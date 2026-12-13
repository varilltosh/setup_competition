"""GVHMR + GMR backend (oph_extract.GvhmrGmrBackend): 30 -> 50 fps resampling, queue routing, availability outside
its image, and (only in the worker-gvhmr image with a GPU) a real 3 s extraction."""
import os
import json

import numpy as np
import pytest

pytest.importorskip("scipy")


def _qpos(n=31):
    t = np.arange(n) / 30.0
    q = np.zeros((n, 36))
    q[:, 0] = t                                      # root x moves 1 m/s
    q[:, 2] = 0.79
    yaw = 0.5 * t                                    # root yaws 0.5 rad/s
    q[:, 3], q[:, 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    q[:, 7:] = np.sin(t)[:, None]
    return q


def test_resample_30_to_50():
    from oph_extract import resample_qpos
    q = _qpos()
    r = resample_qpos(q, 30.0, 50.0)
    assert len(r) == 51                              # 1.0 s at 50 fps, both ends kept
    assert np.allclose(r[0], q[0]) and np.allclose(r[-1], q[-1])
    t = np.arange(51) / 50.0
    assert np.allclose(r[:, 0], t, atol=1e-9)
    assert np.allclose(np.linalg.norm(r[:, 3:7], axis=1), 1.0)
    yaw = 2 * np.arctan2(r[:, 6], r[:, 3])
    assert np.allclose(yaw, 0.5 * t, atol=1e-9)      # slerp of a constant-rate yaw is exact
    assert np.allclose(r[:, 7:], np.sin(t)[:, None], atol=2e-4)


def test_queue_routing():
    from oph_common import config
    assert config.queue_for("extract", dict(backend="mediapipe")) == "extract"
    assert config.queue_for("extract", dict(backend="gvhmr_gmr")) == "extract_gvhmr"
    assert config.queue_for("retarget", dict(backend="gvhmr_gmr")) == "extract"
    assert "extract_gvhmr" in config.QUEUES


def test_unavailable_outside_its_image(monkeypatch):
    import oph_extract
    if os.environ.get("GVHMR_HOME"):
        pytest.skip("running in the worker-gvhmr image")
    ok, why = oph_extract.GvhmrGmrBackend.available()
    assert not ok and "worker-gvhmr" in why
    info = oph_extract.backends_info()["gvhmr_gmr"]
    assert info["produces"] == "motion" and not info["available"]


def _gpu():
    import subprocess
    py = os.environ.get("GVHMR_PYTHON")
    if not py:
        return False
    r = subprocess.run([py, "-c", "import torch; print(torch.cuda.is_available())"], capture_output=True, text=True)
    return r.stdout.strip() == "True"


@pytest.mark.skipif(not os.environ.get("GVHMR_HOME"), reason="only in the worker-gvhmr image")
def test_real_extraction_3s(tmp_path):
    import oph_extract
    from oph_motion_io import validate_npz
    OPH = os.path.dirname(os.path.abspath(oph_extract.__file__))   # works whatever folder pytest runs from
    assert oph_extract.GvhmrGmrBackend.available()[0]
    if not _gpu():
        pytest.skip("no CUDA GPU visible in this container")
    res = oph_extract.run_extract(os.path.join(OPH, "data", "dancevideo_14s.mp4"), str(tmp_path), start_s=2.0,
                                  end_s=5.0, fps=50.0, backend="gvhmr_gmr", preview=False)
    kind, info = validate_npz(res["motion"])
    assert kind == "motion"
    z = np.load(res["motion"], allow_pickle=True)
    assert float(z["fps"]) == 50.0 and abs(len(z["qpos"]) - 150) <= 3
    assert json.loads(str(z["source"]))["backend"] == "gvhmr_gmr"
    assert not os.path.exists(tmp_path / "poses" / "pose.npz")
    q = res["quality"]
    assert q["pose"]["human_height_m"] > 1.0 and q["limb_direction_match"] is None
