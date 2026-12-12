"""qpos -> mjlab motion conversion (oph/tools/qpos_to_mjlab.py) reproduces the shipped motions/mjlab file.
Bit-exact on the GPU that made the shipped file; on Warp's CPU kernels float32 rounding differs slightly
(measured: joint_pos <= 5e-5 rad, body_pos <= 9e-4 m; finite-difference velocities amplify it), hence tolerances."""
import os
import sys

import numpy as np
import pytest

from conftest import OPH

pytest.importorskip("mjlab")


def test_conversion_bit_exact(tmp_path):
    sys.path.insert(0, os.path.join(OPH, "tools"))
    import qpos_to_mjlab as Q
    out = str(tmp_path / "m.npz")
    import torch
    Q.convert(os.path.join(OPH, "motions", "dance_g1_gmr_clean.npz"), out,
              device="cuda:0" if torch.cuda.is_available() else "cpu")
    a, b = np.load(out), np.load(os.path.join(OPH, "motions", "mjlab", "dance_g1_gmr_clean.npz"))
    tol = dict(fps=0.0, joint_pos=1e-3, body_pos_w=5e-3, body_quat_w=5e-3, joint_vel=0.05, body_lin_vel_w=0.1,
               body_ang_vel_w=0.2)
    for k in b.files:
        assert a[k].shape == b[k].shape, k
        assert np.abs(a[k] - b[k]).max() <= tol.get(k, 1e-3), k
        assert np.abs(a[k] - b[k]).mean() <= 1e-3, k
