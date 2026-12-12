"""Pose-correction editor core: mirror twice = identity, smoothing keeps shape, IK reaches a target, save versions."""
import os

import numpy as np
import pytest

from conftest import OPH


@pytest.fixture(scope="module")
def C():
    from oph_api import editor_core
    return editor_core


@pytest.fixture(scope="module")
def q():
    return np.load(os.path.join(OPH, "motions", "dance_g1_14s.npz"))["qpos"][:120]


def test_mirror_involution(C, q):
    m2 = C.mirror(C.mirror(q))
    assert np.abs(m2 - C.as_qpos(q)).max() < 1e-9


def test_mirror_swaps_feet(C, q):
    m = C.mirror(q[:1])
    a = C.body_positions(q[0], ["left_ankle_roll_link", "right_ankle_roll_link"])
    b = C.body_positions(m[0], ["left_ankle_roll_link", "right_ankle_roll_link"])
    la, rb = np.array(a["left_ankle_roll_link"]), np.array(b["right_ankle_roll_link"])
    assert np.allclose([la[0], -la[1], la[2]], rb, atol=1e-6)


def test_smooth_shape_and_range(C, q):
    s = C.smooth(q, 9, 3, 10, 60)
    assert s.shape == q.shape
    assert np.array_equal(s[:10], C.as_qpos(q)[:10]) and np.array_equal(s[61:], C.as_qpos(q)[61:])


def test_ik_reaches_target(C, q):
    start = C.body_positions(q[0], ["left_wrist_roll_link"])["left_wrist_roll_link"]
    tgt = np.array(start) + np.array([0.05, 0.0, 0.05])
    q2, err = C.ik_frame(q[0], {"left_wrist_roll_link": tgt.tolist()},
                         pinned=["left_ankle_roll_link", "right_ankle_roll_link"])
    assert err["left_wrist_roll_link"] < 0.01
    feet = C.body_positions(q2, ["left_ankle_roll_link"])["left_ankle_roll_link"]
    assert np.allclose(feet, C.body_positions(q[0], ["left_ankle_roll_link"])["left_ankle_roll_link"], atol=1e-3)
    lo, hi = C.model().jnt_range[1:, 0], C.model().jnt_range[1:, 1]
    assert np.all(q2[7:] >= lo - 1e-9) and np.all(q2[7:] <= hi + 1e-9)


def test_save_versions(C, q, tmp_path):
    r1 = C.save_corrected(str(tmp_path), q, 30.0, note="first")
    r2 = C.save_corrected(str(tmp_path), q, 30.0, note="second")
    assert r1["version"] == 1 and r2["version"] == 2
    assert os.path.exists(tmp_path / "motion_corrected.npz") and os.path.exists(tmp_path / "motion_corrected_v2.json")
    from oph_motion_io import validate_npz
    assert validate_npz(str(tmp_path / "motion_corrected_v1.npz"))[0] == "motion"
