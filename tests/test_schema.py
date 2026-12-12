"""npz schema validation (oph/oph_motion_io.py) on the shipped files and on broken ones."""
import io
import os

import numpy as np
import pytest

from conftest import OPH
from oph_motion_io import validate_npz, validate_arrays, SchemaError, save_motion, next_version_path, load_npz


def _npz(**arrs):
    b = io.BytesIO()
    np.savez(b, **arrs)
    return b.getvalue()


def _motion(T=20):
    q = np.zeros((T, 36))
    q[:, 2] = 0.79
    q[:, 3] = 1.0
    return dict(qpos=q, qvel=np.zeros((T, 35)), fps=50.0)


@pytest.mark.parametrize("rel,kind", [("motions/dance_g1_14s.npz", "motion"), ("motions/dance_g1_gmr_clean.npz", "motion"),
                                      ("poses/dance_pose_14s.npz", "pose"),
                                      ("motions/mjlab/dance_g1_gmr_clean.npz", "mjlab_motion")])
def test_shipped_files_are_valid(rel, kind):
    k, info = validate_npz(os.path.join(OPH, rel))
    assert k == kind
    assert info["frames"] > 10 and info["fps"] > 0


def test_good_motion_bytes():
    k, info = validate_npz(_npz(**_motion()))
    assert k == "motion" and info["frames"] == 20 and abs(info["duration_s"] - 19 / 50) < 1e-9


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d.update(qpos=np.zeros((20, 30))), "qpos"),
    (lambda d: d.update(qvel=np.zeros((19, 35))), "frames"),
    (lambda d: d.update(fps=-1.0), "fps"),
    (lambda d: d.pop("fps"), "fps"),
    (lambda d: d["qpos"].__setitem__((3, 9), np.nan), "NaN"),
    (lambda d: d["qpos"].__setitem__((3, 3), 2.0), "quaternion"),
    (lambda d: d["qpos"].__setitem__((3, 2), 5.0), "height"),
])
def test_bad_motion(mutate, needle):
    d = _motion()
    mutate(d)
    with pytest.raises(SchemaError) as e:
        validate_arrays(d)
    assert any(needle in p for p in e.value.problems), e.value.problems


def test_bad_pose_shape():
    with pytest.raises(SchemaError) as e:
        validate_arrays(dict(poses=np.zeros((10, 17, 3)), fps=30.0))
    assert "(T, 33, 3)" in str(e.value)


def test_wrong_kind_and_unknown():
    with pytest.raises(SchemaError):
        validate_arrays(dict(poses=np.zeros((10, 33, 3)), fps=30.0), expect="motion")
    with pytest.raises(SchemaError) as e:
        validate_arrays(dict(foo=np.zeros(3)))
    assert "unknown file" in str(e.value)


def test_pickle_refused_and_garbage():
    b = io.BytesIO()
    np.savez(b, qpos=np.array([{"evil": 1}], dtype=object), fps=50.0)
    with pytest.raises(SchemaError):
        validate_npz(b.getvalue())
    with pytest.raises(SchemaError):
        validate_npz(b"not a zip file")


def test_save_and_versions(tmp_path):
    d = _motion()
    p, v = next_version_path(str(tmp_path))
    assert v == 1 and p.endswith("motion_corrected_v1.npz")
    save_motion(p, d["qpos"], d["qvel"], 50.0, video_offset_s=0.5, edit_meta={"note": "x"})
    p2, v2 = next_version_path(str(tmp_path))
    assert v2 == 2
    back = load_npz(p)
    assert back["qpos"].shape == (20, 36) and float(back["video_offset_s"]) == 0.5
    with pytest.raises(SchemaError):
        save_motion(str(tmp_path / "bad.npz"), np.zeros((5, 36)), np.zeros((5, 35)), 50.0)   # zero quaternion
