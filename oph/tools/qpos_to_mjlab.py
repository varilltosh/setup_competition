"""
Convert a training-schema motion (qpos npz from motions.py / the editor) into the mjlab motion format
(joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w, fps) that unitree_rl_mjlab trains on.

This is the same conversion that produced motions/mjlab/*.npz: qpos -> CSV rows [root xyz, root quat xyzw, 29 joints]
(the GMR CSV layout) -> unitree_rl_mjlab scripts/csv_to_npz.py (MotionLoader + run_sim: replays the motion in the
mjlab scene, resamples to 50 fps). Only the output location differs (csv_to_npz always writes into its own repo).
The 29 joints of the menagerie G1 qpos are in the same order as csv_to_npz's joint list (asserted below).

Run with the mjlab env (worker-train image or tools/mjpy):
  tools/mjpy tools/qpos_to_mjlab.py motions/dance_g1_14s.npz --out motions/mjlab/dance_g1_14s.npz [--device cpu]
"""
import os
import sys
import json
import argparse
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oph_paths import MJLAB_REPO, G1_SCENE  # noqa: E402

G1_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def qpos_to_csv(qpos, path):
    """[x y z qw qx qy qz j1..j29] -> [x y z qx qy qz qw j1..j29] (GMR / csv_to_npz layout)."""
    q = np.asarray(qpos, np.float64)
    rows = np.concatenate([q[:, :3], q[:, 4:7], q[:, 3:4], q[:, 7:]], axis=1)
    np.savetxt(path, rows, delimiter=",", fmt="%.6f")


def check_joint_order():
    import mujoco
    m = mujoco.MjModel.from_xml_path(G1_SCENE)
    names = [m.joint(i).name for i in range(1, m.njnt)]
    assert names == G1_JOINTS, f"menagerie G1 joint order differs from csv_to_npz: {names}"


def convert(motion_npz, out_npz, device=None, output_fps=50.0):
    import torch
    sys.path.insert(0, MJLAB_REPO)
    sys.path.insert(0, os.path.join(MJLAB_REPO, "scripts"))
    import csv_to_npz as C  # unitree_rl_mjlab/scripts/csv_to_npz.py
    from mjlab.scene import Scene
    from mjlab.sim.sim import Simulation, SimulationCfg
    from src.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg

    check_joint_order()
    d = np.load(motion_npz)
    fps = float(d["fps"])
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        csv = os.path.join(tmp, "motion.csv")
        qpos_to_csv(d["qpos"], csv)
        sim_cfg = SimulationCfg()
        sim_cfg.mujoco.timestep = 1.0 / output_fps
        scene = Scene(unitree_g1_flat_tracking_env_cfg().scene, device=device)
        model = scene.compile()
        sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
        scene.initialize(sim.mj_model, sim.model, sim.data)
        C.run_sim(sim=sim, scene=scene, joint_names=G1_JOINTS, input_file=csv, input_fps=fps,
                  output_fps=output_fps, output_path=out_npz, render=False, line_range=None, renderer=None)
    meta = dict(source=os.path.abspath(motion_npz), input_fps=fps, output_fps=output_fps, device=device,
                converter="unitree_rl_mjlab scripts/csv_to_npz.py run_sim (via oph/tools/qpos_to_mjlab.py)")
    with open(out_npz.replace(".npz", ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    return out_npz


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("motion", help="qpos npz (motions.py schema)")
    ap.add_argument("--out", required=True, help="mjlab motion npz to write")
    ap.add_argument("--device", default=None, help="cuda:0 or cpu (default: cuda if available)")
    ap.add_argument("--output-fps", type=float, default=50.0)
    a = ap.parse_args()
    print(convert(a.motion, a.out, a.device, a.output_fps))
