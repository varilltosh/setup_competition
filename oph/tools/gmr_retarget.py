"""
GMR retargeting without the viewer: GVHMR hmr4d_results.pt -> Unitree G1 qpos (30 fps).

Runs inside GMR's own Python env (worker-gvhmr image: $GMR_PYTHON). Same steps as GMR's scripts/gvhmr_to_robot.py
(load_gvhmr_pred_file -> get_gvhmr_data_offline_fast at 30 fps -> GeneralMotionRetargeting per frame), minus the
MuJoCo viewer. Output .npz: qpos (T,36) = [root xyz, root quat wxyz, 29 joints in menagerie G1 order], fps,
human_height_m. Prints "PROGRESS <done> <total>" lines.

  python gmr_retarget.py --pred hmr4d_results.pt --out g1_30fps.npz
"""
import os
import sys
import argparse
import pathlib

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="GVHMR hmr4d_results.pt")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--robot", default="unitree_g1")
    a = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.utils.smpl import load_gvhmr_pred_file, get_gvhmr_data_offline_fast

    home = pathlib.Path(os.environ.get("GMR_HOME", "/opt/GMR"))
    smplx_data, body_model, smplx_output, height = load_gvhmr_pred_file(a.pred, home / "assets" / "body_models")
    frames, fps = get_gvhmr_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=30)
    retarget = GeneralMotionRetargeting(actual_human_height=height, src_human="smplx", tgt_robot=a.robot)
    n = len(frames)
    qpos = np.zeros((n, 36))
    for i, f in enumerate(frames):
        qpos[i] = retarget.retarget(f)
        if i % 30 == 0 or i == n - 1:
            print(f"PROGRESS {i + 1} {n}", flush=True)
    np.savez(a.out, qpos=qpos, fps=float(fps), human_height_m=float(height))
    print(f"saved {a.out}: {n} frames at {fps} fps, human height {float(height):.2f} m", flush=True)


if __name__ == "__main__":
    sys.exit(main())
