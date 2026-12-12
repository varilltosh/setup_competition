"""
Evaluation harness (MuJoCo, CPU) for G1 dance-tracking policies.

Same script + same seeds for every policy  ->  numbers are comparable (champion gate).

Protocols (each run to the END of the reference clip):
  start_zero : start at t=0, N episodes (default 100). Variation comes from the seeded initial
               joint noise N(0, 0.02 rad) (same as training) and, in the DR condition, DR + latency.
  grid       : start at t = 0, 1, 2, ... s (every 1 s while t <= duration - 1 s), R repeats each.
Conditions:
  nominal    : nominal model, no latency, no obs noise.
  dr         : domain randomization "dr_v1" (table below) + control latency 0-2 control steps (uniform,
               per episode). Same seed -> same DR sample for every policy.

DR set dr_v1 (FROZEN: change -> new name, never edit in place, or old reports become incomparable):
  geom sliding friction (all geoms, one value)   U[0.3, 1.6]
  link mass + inertia (per body, independent)    x U[0.9, 1.2]
  torso_link COM offset (x, y, z)                U[+-0.025, +-0.05, +-0.05] m
  PD kp / kd (per joint, independent)            x U[0.85, 1.15]
  joint calibration offset (per joint)           U[-0.01, 0.01] rad (target shifted +e, sensed q shifted -e)
  obs white noise (proprioception only)          joint pos +-0.01 rad, joint vel +-0.5 rad/s,
                                                 gravity +-0.05, base lin vel +-0.1 m/s,
                                                 base ang vel +-0.2 rad/s, pelvis height +-0.02 m
  control latency                                {0, 1, 2} control steps (20 ms each)

Fall (episode ends, counted as failure): anchor (torso_link) |z - z_ref| > 0.25 m
  OR tilt error > 0.8 rad, where tilt error = angle between robot and reference torso "up" axes.

Metrics (step-weighted over all executed control steps of all episodes in a cell):
  Eg_mpbpe_mm   mean over 30 bodies of || p_body - p_body_ref ||, world frame               [mm]
  Empbpe_mm     same, after subtracting the pelvis (root) position from both                  [mm]
  Empjpe_mrad   mean over 29 joints of | q - q_ref |                                          [mrad]
  Evel_rad_s    mean over 29 joints of | qdot - qdot_ref |                                    [rad/s]
  jerk_rms      RMS of 3rd difference of joint pos / dt^3 at 50 Hz (robot)                    [rad/s^3]
  jerk_ref_rms  same for the reference over the same windows (context)                        [rad/s^3]
  act_rate_rms  RMS of d(motor target)/dt, policy-agnostic (works for residual & absolute)  [rad/s]
  ref_vel_rms   RMS of reference joint velocity over the same steps (context)                [rad/s]
  torque_ratio_max   max over substeps/joints of |actuator force| / force limit (per-episode max, mean)
  torque_sat_frac    mean over joints of the fraction of physics substeps at >= 99% of the force limit
                     (report also lists the 5 most-saturated joints)
  success       fraction of episodes that reach the clip end without falling
  completion    mean fraction of the available clip time (from start to end) survived

Competition score (in [0, 1]; documented normalizations, all exp/ratio based):
  accuracy   = 0.5 * exp(-Empbpe_mm / 100) + 0.5 * exp(-Empjpe_mrad / 150)
  smoothness = 0.5 * min(1, jerk_ref_rms / jerk_rms) + 0.5 * min(1, ref_vel_rms / act_rate_rms)
               (robot is judged against the reference's own jerk / speed: as smooth as the dance = 1.0)
  completion = mean completed fraction
  score      = 0.5 * accuracy + 0.25 * smoothness + 0.25 * completion
  HEADLINE score = condition "dr", protocol "start_zero".
  Note: smoothness is reference-relative, so only compare scores of policies evaluated on the SAME
  reference clip.

Policy types (adapter chosen by folder contents):
  SB3 residual  (model.zip, vecnormalize.pkl, config.json)  -> run with .venv/bin/python, menagerie model
  SB3 ONNX      (policy.onnx + policy.json type "sb3_onnx"; made by tools/sb3_export_onnx.py, parity-checked) -> same
                env/obs/noise as SB3 residual, inference with onnxruntime
  mjlab ONNX    (policy.onnx, policy.json; made by tools/mjlab_export.py, which also runs the parity checks vs the
                training env) -> run with tools/mjpy, frozen training model eval/models/mjlab_g1/scene.xml
                (tools/export_mjlab_model.py). Not clipped to joint range (as in training). Obs noise: dr_v1 qpos/qvel/
                ang_vel. Same seeds, but the DR draw differs from the SB3 model (body count differs) -> compare
                policies only within one model line / reference.

Usage:
  .venv/bin/python eval/evaluate.py --policy artifacts/baseline_20M --name baseline_20M
  tools/mjpy eval/evaluate.py --policy artifacts/E001_... --name E001_...
  .venv/bin/python eval/evaluate.py --selftest          # check harness step == env.step (no DR, no delay)
Outputs: eval/runs/<name>_<timestamp>/{report.md, metrics.csv, episodes.csv, fall_hist.csv, meta.json}
"""
import os
import sys
import csv
import json
import time
import hashlib
import argparse
import subprocess
from collections import deque
from datetime import datetime
from multiprocessing import get_context

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import mujoco  # noqa: E402

DR_NAME = "dr_v1"
DR = dict(
    friction=(0.3, 1.6),
    mass_scale=(0.9, 1.2),
    torso_com=(0.025, 0.05, 0.05),
    kp_scale=(0.85, 1.15),
    kd_scale=(0.85, 1.15),
    joint_offset=0.01,
    latency_steps=(0, 2),
    obs_noise=dict(qpos=0.01, qvel=0.5, gravity=0.05, lin_vel=0.1, ang_vel=0.2, height=0.02),
)
FALL_Z = 0.25
FALL_TILT = 0.8
ANCHOR = "torso_link"
INIT_NOISE = 0.02
SCORE_NORM = dict(Empbpe_mm=100.0, Empjpe_mrad=150.0)


# ===============================================================
# Policy adapters. Each adapter owns: env construction, obs, action -> motor target.
# ===============================================================
class SB3ResidualAdapter:
    """SB3 PPO + VecNormalize policy for g1_dance_env.G1DanceEnv (residual action q_ref + scale * a)."""

    # raw obs layout of G1DanceEnv._get_obs (see g1_dance_env.py); used for proprioceptive noise.
    def __init__(self, policy_dir, motion=None):
        import torch
        torch.set_num_threads(1)
        from stable_baselines3 import PPO
        import pickle
        from g1_dance_env import G1DanceEnv

        with open(os.path.join(policy_dir, "config.json")) as f:
            cfg = json.load(f)
        kw = dict(cfg["env_kwargs"])
        if motion:
            kw["motion_file"] = motion
        kw.update(random_start=False, max_seconds=1e6, max_yaw_err=None)
        self.env = G1DanceEnv(**kw)
        self.model = PPO.load(os.path.join(policy_dir, "model.zip"), device="cpu")
        with open(os.path.join(policy_dir, "vecnormalize.pkl"), "rb") as f:
            vn = pickle.load(f)
        self.obs_mean = vn.obs_rms.mean.astype(np.float64)
        self.obs_std = np.sqrt(vn.obs_rms.var + vn.epsilon)
        self.clip_obs = vn.clip_obs
        self.action_scale = self.env.action_scale
        nu = self.env.nu
        self.idx = dict(qpos=slice(0, nu), qvel=slice(nu, 2 * nu), gravity=slice(2 * nu, 2 * nu + 3),
                        lin_vel=slice(2 * nu + 3, 2 * nu + 6), ang_vel=slice(2 * nu + 6, 2 * nu + 9),
                        height=slice(2 * nu + 9, 2 * nu + 10))
        self.obs_scale = dict(qpos=1.0, qvel=0.05, gravity=1.0, lin_vel=1.0, ang_vel=0.25, height=1.0)
        self.info = dict(type="sb3_residual", env_kwargs=kw, obs_dim=int(self.obs_mean.shape[0]))

    def reset(self):
        self.env.prev_action = np.zeros(self.env.nu)

    def obs(self, rng, noise, joint_offset):
        o = self.env._get_obs().astype(np.float64)
        o[self.idx["qpos"]] -= joint_offset          # sensed q = true q - calibration error
        if noise:
            for k, s in DR["obs_noise"].items():
                sl = self.idx[k]
                o[sl] += rng.uniform(-s, s, o[sl].shape) * self.obs_scale[k]
        return o

    def act(self, o):
        on = np.clip((o - self.obs_mean) / self.obs_std, -self.clip_obs, self.clip_obs)
        a, _ = self.model.predict(on[None].astype(np.float32), deterministic=True)
        return np.clip(a[0].astype(np.float64), -1.0, 1.0)

    def target(self, a, t_next):
        q_target, _ = self.env.motion.get(t_next)
        return q_target[7:] + self.action_scale * a

    def after_step(self, a):
        self.env.prev_action = a.copy()


class MjlabEnv:
    """Minimal env-like holder for an mjlab-trained policy: the FROZEN training model (tools/export_mjlab_model.py,
    verified identical to mjlab's compiled model) in plain CPU MuJoCo, plus the reference (our qpos Motion)."""

    def __init__(self, model_xml, motion_path, clip_ctrl=False):
        from motions import Motion
        self.model = mujoco.MjModel.from_xml_path(model_xml)
        self.data = mujoco.MjData(self.model)
        self.ref_data = mujoco.MjData(self.model)
        with open(os.path.join(os.path.dirname(model_xml), "meta.json")) as f:
            self.model_meta = json.load(f)
        assert self.model_meta["verify_ok"], "frozen model failed verification"
        self.frame_skip = int(self.model_meta["decimation"])
        self.dt = self.model.opt.timestep * self.frame_skip
        self.motion = Motion(motion_path)
        self.motion_file_name = os.path.basename(motion_path)
        self.nu = self.model.nu
        jr = self.model.jnt_range[1:]
        # mjlab training applies no clip to motor targets (JointPositionAction clip=None, ctrllimited=false)
        self.jnt_lo = jr[:, 0].copy() if clip_ctrl else np.full(self.nu, -np.inf)
        self.jnt_hi = jr[:, 1].copy() if clip_ctrl else np.full(self.nu, np.inf)
        self.pelvis_id = self.model.body("pelvis").id
        self.body_ids = np.arange(self.pelvis_id, self.model.nbody)   # the 30 robot bodies (skip world, terrain)
        self.t = 0.0

    def _ref(self, t):
        q_ref, v_ref = self.motion.get(t)
        self.ref_data.qpos[:] = q_ref
        mujoco.mj_kinematics(self.model, self.ref_data)
        return q_ref, v_ref


class MjlabOnnxAdapter:
    """ONNX policy exported by mjlab/rsl-rl (normalizer inside the graph) for task
    Unitree-G1-Tracking-No-State-Estimation. Policy folder: policy.onnx + policy.json
      policy.json: {"type": "mjlab_onnx", "model_xml": ..., "motion": <our qpos npz>, "motion_mjlab": <csv_to_npz npz>,
                    "clip_ctrl": false}
    Actor obs (154) = [cmd joint_pos(29), cmd joint_vel(29), motion_anchor_ori_b (6 = first 2 columns of
    R(conj(q_robot_torso) * q_ref_torso)), gyro in imu_in_pelvis (3), q - default(29), qdot(29), last action(29)].
    Command at clip time t uses mjlab motion frame round(t*fps)+1 (same as training). Target = default + scale * a."""

    OBS_NAMES = ["command", "motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions"]

    def __init__(self, policy_dir, motion=None):
        import onnxruntime as ort
        with open(os.path.join(policy_dir, "policy.json")) as f:
            cfg = json.load(f)
        assert cfg["type"] == "mjlab_onnx"
        self.motion_path = motion or cfg["motion"]
        self.env = MjlabEnv(cfg["model_xml"], self.motion_path, cfg.get("clip_ctrl", False))
        m = self.env.model
        self.policy_file = os.path.join(policy_dir, "policy.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.policy_file, so, providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        jn = meta["joint_names"].split(",")
        assert jn == self.env.model_meta["joint_order"], "policy joint order != model joint order"
        assert meta["observation_names"].split(",") == self.OBS_NAMES, meta["observation_names"]
        assert meta["anchor_body_name"] == "torso_link"
        self.default = np.array([float(x) for x in meta["default_joint_pos"].split(",")])
        self.scale = np.array([float(x) for x in meta["action_scale"].split(",")])
        mm = np.load(cfg["motion_mjlab"])
        self.cmd_fps = float(mm["fps"].reshape(-1)[0])
        self.cmd_q, self.cmd_v = mm["joint_pos"].astype(np.float64), mm["joint_vel"].astype(np.float64)
        self.anchor = m.body("torso_link").id
        self.cmd_anchor_quat = mm["body_quat_w"][:, self.anchor - self.env.pelvis_id].astype(np.float64)
        self.gyro = slice(m.sensor("imu_ang_vel").adr[0], m.sensor("imu_ang_vel").adr[0] + 3)
        nu = m.nu
        self.idx = dict(qpos=slice(67, 67 + nu), qvel=slice(67 + nu, 67 + 2 * nu), ang_vel=slice(64, 67))
        self.last_a = np.zeros(nu)
        self.info = dict(type="mjlab_onnx", policy_json=cfg, onnx_meta={k: v[:200] for k, v in meta.items()},
                         model_meta={k: self.env.model_meta[k] for k in ("task", "unitree_rl_mjlab", "versions")},
                         obs_noise_applied="dr_v1 qpos/qvel/ang_vel only (actor has no gravity/lin_vel/height)")

    def reset(self):
        self.last_a = np.zeros(self.env.nu)

    def frame(self):
        # One frame AHEAD of the robot's clip time: mjlab writes the reset state from motion frame k, then the
        # command update increments time_steps before every observation (also right after reset). Verified by
        # tools/mjlab_export.py parity check B.
        return min(int(round(self.env.t * self.cmd_fps)) + 1, len(self.cmd_q) - 1)

    def obs(self, rng, noise, joint_offset):
        d, k = self.env.data, self.frame()
        qc = d.xquat[self.anchor].copy()
        qc[1:] *= -1
        ori = np.zeros(4)
        mujoco.mju_mulQuat(ori, qc, self.cmd_anchor_quat[k])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, ori)
        o = np.concatenate([self.cmd_q[k], self.cmd_v[k], R.reshape(3, 3)[:, :2].reshape(-1), d.sensordata[self.gyro],
                            d.qpos[7:] - self.default - joint_offset, d.qvel[6:], self.last_a])
        if noise:
            for key, sl in self.idx.items():
                s_ = DR["obs_noise"][key]
                o[sl] += rng.uniform(-s_, s_, o[sl].shape)
        return o

    def act(self, o):
        return self.sess.run(None, {"obs": o[None].astype(np.float32)})[0][0].astype(np.float64)

    def target(self, a, t_next):
        return self.default + self.scale * a

    def after_step(self, a):
        self.last_a = a.copy()


class SB3OnnxAdapter(SB3ResidualAdapter):
    """SB3 policy exported by tools/sb3_export_onnx.py: policy.onnx (VecNormalize baked in, input = RAW G1DanceEnv obs,
    output = clipped deterministic action) + policy.json {"type": "sb3_onnx", env_kwargs, ...}. Same env, obs, noise
    and residual target as SB3ResidualAdapter (menagerie model); only inference differs (onnxruntime, no torch)."""

    def __init__(self, policy_dir, motion=None):
        import onnxruntime as ort
        from g1_dance_env import G1DanceEnv
        with open(os.path.join(policy_dir, "policy.json")) as f:
            cfg = json.load(f)
        assert cfg["type"] == "sb3_onnx", cfg["type"]
        kw = dict(cfg["env_kwargs"])
        if motion:
            kw["motion_file"] = motion
        kw.update(random_start=False, max_seconds=1e6, max_yaw_err=None)
        self.env = G1DanceEnv(**kw)
        self.motion_path = kw["motion_file"]
        self.policy_file = os.path.join(policy_dir, "policy.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.policy_file, so, providers=["CPUExecutionProvider"])
        self.action_scale = self.env.action_scale
        nu = self.env.nu
        self.idx = dict(qpos=slice(0, nu), qvel=slice(nu, 2 * nu), gravity=slice(2 * nu, 2 * nu + 3),
                        lin_vel=slice(2 * nu + 3, 2 * nu + 6), ang_vel=slice(2 * nu + 6, 2 * nu + 9),
                        height=slice(2 * nu + 9, 2 * nu + 10))
        self.obs_scale = dict(qpos=1.0, qvel=0.05, gravity=1.0, lin_vel=1.0, ang_vel=0.25, height=1.0)
        self.info = dict(type="sb3_onnx", env_kwargs=kw, obs_dim=int(cfg["obs_dim"]), policy_json=cfg)

    def act(self, o):
        return self.sess.run(None, {"obs": o[None].astype(np.float32)})[0][0].astype(np.float64)


def make_adapter(policy_dir, motion=None):
    pj = os.path.join(policy_dir, "policy.json")
    if os.path.exists(pj):
        with open(pj) as f:
            if json.load(f).get("type") == "sb3_onnx":
                return SB3OnnxAdapter(policy_dir, motion)
    if os.path.exists(os.path.join(policy_dir, "policy.onnx")):
        return MjlabOnnxAdapter(policy_dir, motion)
    return SB3ResidualAdapter(policy_dir, motion)


# ===============================================================
# Domain randomization
# ===============================================================
class Randomizer:
    def __init__(self, m):
        self.m = m
        self.nom = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), ipos=m.body_ipos.copy(),
                        friction=m.geom_friction.copy(), gain=m.actuator_gainprm.copy(),
                        bias=m.actuator_biasprm.copy())
        self.torso = m.body(ANCHOR).id

    def restore(self):
        m, n = self.m, self.nom
        m.body_mass[:], m.body_inertia[:], m.body_ipos[:] = n["mass"], n["inertia"], n["ipos"]
        m.geom_friction[:], m.actuator_gainprm[:], m.actuator_biasprm[:] = n["friction"], n["gain"], n["bias"]

    def sample(self, rng):
        """Sample and apply dr_v1. Fixed draw order -> same seed gives same sample for every policy."""
        m, n = self.m, self.nom
        self.restore()
        p = {}
        p["friction"] = rng.uniform(*DR["friction"])
        m.geom_friction[:, 0] = p["friction"]
        ms = rng.uniform(*DR["mass_scale"], m.nbody)
        ms[0] = 1.0
        m.body_mass[:] = n["mass"] * ms
        m.body_inertia[:] = n["inertia"] * ms[:, None]
        com = rng.uniform(-1, 1, 3) * np.array(DR["torso_com"])
        m.body_ipos[self.torso] = n["ipos"][self.torso] + com
        kp = rng.uniform(*DR["kp_scale"], m.nu)
        kd = rng.uniform(*DR["kd_scale"], m.nu)
        m.actuator_gainprm[:, 0] = n["gain"][:, 0] * kp
        m.actuator_biasprm[:, 1] = n["bias"][:, 1] * kp
        m.actuator_biasprm[:, 2] = n["bias"][:, 2] * kd
        p["joint_offset"] = rng.uniform(-DR["joint_offset"], DR["joint_offset"], m.nu)
        p["latency"] = int(rng.integers(DR["latency_steps"][0], DR["latency_steps"][1] + 1))
        p.update(mass_scale_mean=float(ms[1:].mean()), torso_com=com.tolist(),
                 kp_mean=float(kp.mean()), kd_mean=float(kd.mean()))
        return p


# ===============================================================
# One episode
# ===============================================================
def quat_up(R):
    return R[:, 2]


def run_episode(ad, rnd, start_t, seed, dr):
    env = ad.env
    m, d = env.model, env.data
    rng = np.random.default_rng(seed)
    if dr:
        p = rnd.sample(rng)
    else:
        rnd.restore()
        p = dict(joint_offset=np.zeros(m.nu), latency=0)
    noise_rng = np.random.default_rng([seed, 1])

    # start in the reference pose at start_t (+ small joint noise, like training)
    env.t = float(start_t)
    q, v = env.motion.get(env.t)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = q, v
    d.qpos[7:] += rng.normal(0, INIT_NOISE, m.nu)
    mujoco.mj_forward(m, d)
    ad.reset()

    dt, fs = env.dt, env.frame_skip
    duration = env.motion.duration
    n_steps = int(np.floor((duration - start_t) / dt + 1e-9))
    lo, hi = env.jnt_lo, env.jnt_hi
    frc_lim = np.abs(m.actuator_forcerange).max(axis=1)
    anchor = m.body(ANCHOR).id
    pelvis = env.pelvis_id
    bi = getattr(env, "body_ids", slice(1, None))   # robot bodies only
    queue = deque([None] * (p["latency"] + 1), maxlen=p["latency"] + 1)

    s = dict(gpos=0.0, rpos=0.0, jpos=0.0, jvel=0.0, n=0)
    q_hist, qref_hist, ctrl_hist, refvel = [], [], [], []
    tq_max, sat, substeps = 0.0, np.zeros(m.nu), 0
    fell, fall_t = False, None
    prev_ctrl = None
    for k in range(n_steps):
        o = ad.obs(noise_rng, dr, p["joint_offset"])
        a = ad.act(o)
        ctrl = np.clip(ad.target(a, env.t + dt) + p["joint_offset"], lo, hi)
        queue.append(ctrl)
        applied = queue[0] if queue[0] is not None else (prev_ctrl if prev_ctrl is not None else d.qpos[7:].copy())
        prev_ctrl = applied
        d.ctrl[:] = applied
        for _ in range(fs):
            mujoco.mj_step(m, d)
            r = np.abs(d.actuator_force) / frc_lim
            tq_max = max(tq_max, float(r.max()))
            sat += r >= 0.99
            substeps += 1
        env.t += dt
        ad.after_step(a)

        q_ref, v_ref = env._ref(env.t)
        rd = env.ref_data
        gp = np.linalg.norm(d.xpos[bi] - rd.xpos[bi], axis=1)
        rp = np.linalg.norm((d.xpos[bi] - d.xpos[pelvis]) - (rd.xpos[bi] - rd.xpos[pelvis]), axis=1)
        s["gpos"] += gp.mean()
        s["rpos"] += rp.mean()
        s["jpos"] += np.abs(d.qpos[7:] - q_ref[7:]).mean()
        s["jvel"] += np.abs(d.qvel[6:] - v_ref[6:]).mean()
        s["n"] += 1
        q_hist.append(d.qpos[7:].copy())
        qref_hist.append(q_ref[7:].copy())
        ctrl_hist.append(applied.copy())
        refvel.append(v_ref[6:].copy())

        z_err = abs(d.xpos[anchor][2] - rd.xpos[anchor][2])
        up, up_ref = quat_up(d.xmat[anchor].reshape(3, 3)), quat_up(rd.xmat[anchor].reshape(3, 3))
        tilt = float(np.arccos(np.clip(up @ up_ref, -1, 1)))
        if z_err > FALL_Z or tilt > FALL_TILT:
            fell, fall_t = True, env.t
            break

    Q, QR, C, RV = map(np.asarray, (q_hist, qref_hist, ctrl_hist, refvel))
    jerk = np.diff(Q, 3, axis=0) / dt ** 3 if len(Q) > 3 else np.zeros((0, m.nu))
    jerk_ref = np.diff(QR, 3, axis=0) / dt ** 3 if len(QR) > 3 else np.zeros((0, m.nu))
    crate = np.diff(C, axis=0) / dt if len(C) > 1 else np.zeros((0, m.nu))
    avail = n_steps * dt
    return dict(
        start_t=float(start_t), seed=int(seed), fell=fell, fall_t=fall_t,
        steps=s["n"], completion=(s["n"] * dt / avail) if avail > 0 else 1.0,
        sum_gpos=s["gpos"], sum_rpos=s["rpos"], sum_jpos=s["jpos"], sum_jvel=s["jvel"],
        sumsq_jerk=float((jerk ** 2).sum()), n_jerk=int(jerk.size),
        sumsq_jerk_ref=float((jerk_ref ** 2).sum()),
        sumsq_crate=float((crate ** 2).sum()), n_crate=int(crate.size),
        sumsq_refvel=float((RV[1:] ** 2).sum()) if len(RV) > 1 else 0.0,
        torque_ratio_max=tq_max, sat_substeps=sat, substeps=substeps,
        latency=p["latency"], friction=p.get("friction"), mass_scale_mean=p.get("mass_scale_mean"),
        kp_mean=p.get("kp_mean"),
    )


# ===============================================================
# Parallel workers
# ===============================================================
_AD = _RND = None


def _init_worker(policy, motion):
    global _AD, _RND
    _AD = make_adapter(policy, motion)
    _RND = Randomizer(_AD.env.model)


def _job(job):
    cond, proto, start_t, seed = job
    r = run_episode(_AD, _RND, start_t, seed, dr=(cond == "dr"))
    r.update(condition=cond, protocol=proto)
    return r


def aggregate(eps):
    n = sum(e["steps"] for e in eps)
    nj = sum(e["n_jerk"] for e in eps)
    nc = sum(e["n_crate"] for e in eps)
    agg = dict(
        episodes=len(eps),
        success=float(np.mean([not e["fell"] for e in eps])),
        completion=float(np.mean([e["completion"] for e in eps])),
        Eg_mpbpe_mm=1000 * sum(e["sum_gpos"] for e in eps) / n,
        Empbpe_mm=1000 * sum(e["sum_rpos"] for e in eps) / n,
        Empjpe_mrad=1000 * sum(e["sum_jpos"] for e in eps) / n,
        Evel_rad_s=sum(e["sum_jvel"] for e in eps) / n,
        jerk_rms=np.sqrt(sum(e["sumsq_jerk"] for e in eps) / max(nj, 1)),
        jerk_ref_rms=np.sqrt(sum(e["sumsq_jerk_ref"] for e in eps) / max(nj, 1)),
        act_rate_rms=np.sqrt(sum(e["sumsq_crate"] for e in eps) / max(nc, 1)),
        ref_vel_rms=np.sqrt(sum(e["sumsq_refvel"] for e in eps) / max(nc, 1)),
        torque_ratio_max=max(e["torque_ratio_max"] for e in eps),
        torque_ratio_ep_mean=float(np.mean([e["torque_ratio_max"] for e in eps])),
    )
    sat_j = sum(e["sat_substeps"] for e in eps) / max(sum(e["substeps"] for e in eps), 1)
    agg["torque_sat_frac"] = float(sat_j.mean())
    agg["_sat_joint"] = sat_j
    acc = 0.5 * np.exp(-agg["Empbpe_mm"] / SCORE_NORM["Empbpe_mm"]) + \
        0.5 * np.exp(-agg["Empjpe_mrad"] / SCORE_NORM["Empjpe_mrad"])
    smo = 0.5 * min(1.0, agg["jerk_ref_rms"] / max(agg["jerk_rms"], 1e-9)) + \
        0.5 * min(1.0, agg["ref_vel_rms"] / max(agg["act_rate_rms"], 1e-9))
    agg.update(accuracy=acc, smoothness=smo,
               score=0.5 * acc + 0.25 * smo + 0.25 * agg["completion"])
    return agg


# ===============================================================
# Self-test: harness step must equal env.step when DR and latency are off
# ===============================================================
def selftest(policy, motion):
    ad = SB3ResidualAdapter(policy, motion)
    env = ad.env
    env.reset(seed=0)
    env.t = 0.0
    q, v = env.motion.get(0.0)
    env.data.qpos[:], env.data.qvel[:] = q, v
    mujoco.mj_forward(env.model, env.data)
    env.prev_action = np.zeros(env.nu)
    state0 = (env.data.qpos.copy(), env.data.qvel.copy())
    acts, qs_env = [], []
    for _ in range(200):
        a = ad.act(env._get_obs().astype(np.float64))
        acts.append(a)
        env.step(a)
        qs_env.append(env.data.qpos.copy())
    # replay with harness logic
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[:], env.data.qvel[:] = state0
    mujoco.mj_forward(env.model, env.data)
    env.t, env.prev_action = 0.0, np.zeros(env.nu)
    err = 0.0
    for k, a in enumerate(acts):
        ctrl = np.clip(ad.target(a, env.t + env.dt), env.jnt_lo, env.jnt_hi)
        env.data.ctrl[:] = ctrl
        for _ in range(env.frame_skip):
            mujoco.mj_step(env.model, env.data)
        env.t += env.dt
        err = max(err, float(np.abs(env.data.qpos - qs_env[k]).max()))
    print(f"selftest: max |qpos_harness - qpos_env.step| over 200 steps = {err:.3e}")
    return err < 1e-9


# ===============================================================
def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def fmt(v, k):
    if isinstance(v, float):
        if k in ("success", "completion", "accuracy", "smoothness", "score", "torque_ratio_max",
                 "torque_ratio_ep_mean"):
            return f"{v:.3f}"
        if k == "torque_sat_frac":
            return f"{v:.4f}"
        return f"{v:.1f}" if abs(v) >= 10 else f"{v:.3f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="artifacts/baseline_20M", help="folder: model.zip, vecnormalize.pkl, config.json")
    ap.add_argument("--motion", default=None, help="override reference .npz (default: from policy config)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--n-zero", type=int, default=100)
    ap.add_argument("--grid-reps", type=int, default=5)
    ap.add_argument("--grid-step", type=float, default=1.0)
    ap.add_argument("--conditions", default="nominal,dr")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--seed", type=int, default=1000, help="base seed; job seeds are base + index")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None, help="exact output folder (default eval/runs/<name>_<timestamp>)")
    args = ap.parse_args()

    if args.selftest:
        if os.path.exists(os.path.join(args.policy, "policy.onnx")):
            sys.exit("mjlab policies: parity with the training env is checked by tools/mjlab_parity.py")
        sys.exit(0 if selftest(args.policy, args.motion) else 1)

    probe = make_adapter(args.policy, args.motion)
    duration = probe.env.motion.duration
    motion_file = probe.env.motion_file_name
    motion_path = probe.info["env_kwargs"]["motion_file"] if probe.info["type"].startswith("sb3") else probe.motion_path
    policy_file = getattr(probe, "policy_file", os.path.join(args.policy, "model.zip"))
    grid = np.arange(0.0, duration - 1.0 + 1e-9, args.grid_step)

    jobs = []
    for cond in args.conditions.split(","):
        for i in range(args.n_zero):
            jobs.append((cond, "start_zero", 0.0, args.seed + i))
        for gi, t0 in enumerate(grid):
            for r in range(args.grid_reps):
                jobs.append((cond, "grid", float(t0), args.seed + 10000 + gi * 100 + r))

    name = args.name or os.path.basename(os.path.normpath(args.policy))
    out = args.out or os.path.join("eval", "runs", f"{name}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(out, exist_ok=bool(args.out))
    print(f"{len(jobs)} episodes, {args.workers} workers, clip {motion_file} ({duration:.2f} s) -> {out}")

    t0 = time.time()
    ctx = get_context("fork")
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(args.policy, args.motion)) as pool:
        eps = []
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            eps.append(r)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(jobs)}  ({time.time() - t0:.0f} s)", flush=True)
    wall = time.time() - t0

    # ---- aggregate
    rows = []
    for cond in args.conditions.split(","):
        for proto in ("start_zero", "grid"):
            sel = [e for e in eps if e["condition"] == cond and e["protocol"] == proto]
            if sel:
                rows.append(dict(condition=cond, protocol=proto, **aggregate(sel)))
    sat_by_row = {(r["condition"], r["protocol"]): r.pop("_sat_joint") for r in rows}
    act_names = [probe.env.model.actuator(i).name for i in range(probe.env.model.nu)]
    keys = list(rows[0].keys())
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    ep_keys = ["condition", "protocol", "start_t", "seed", "fell", "fall_t", "steps", "completion",
               "torque_ratio_max", "latency", "friction", "mass_scale_mean", "kp_mean"]
    eps.sort(key=lambda e: (e["condition"], e["protocol"], e["start_t"], e["seed"]))
    with open(os.path.join(out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ep_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(eps)
    # falls per second of the clip (where does it break?)
    nsec = int(np.ceil(duration))
    hist = {c: np.zeros(nsec, int) for c in args.conditions.split(",")}
    for e in eps:
        if e["fell"]:
            hist[e["condition"]][min(int(e["fall_t"]), nsec - 1)] += 1
    with open(os.path.join(out, "fall_hist.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["second"] + list(hist))
        for s_ in range(nsec):
            w.writerow([s_] + [int(hist[c][s_]) for c in hist])

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    except Exception:
        commit, dirty = "unknown", None
    meta = dict(name=name, policy=args.policy, policy_sha=file_sha(policy_file),
                motion=motion_path, motion_sha=file_sha(motion_path), duration_s=duration,
                git_commit=commit, git_dirty=dirty, args=vars(args), dr_name=DR_NAME, dr=DR,
                fall=dict(anchor=ANCHOR, z=FALL_Z, tilt=FALL_TILT), init_noise=INIT_NOISE,
                score_norm=SCORE_NORM, wall_s=wall, adapter=probe.info,
                command=" ".join([os.path.relpath(sys.executable, ROOT) if sys.executable.startswith(ROOT) else sys.executable] + sys.argv))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    # ---- markdown report
    show = ["condition", "protocol", "episodes", "success", "completion", "Eg_mpbpe_mm", "Empbpe_mm",
            "Empjpe_mrad", "Evel_rad_s", "jerk_rms", "jerk_ref_rms", "act_rate_rms", "ref_vel_rms",
            "torque_ratio_max", "torque_sat_frac", "accuracy", "smoothness", "score"]
    head = next(r for r in rows if r["condition"] == ("dr" if "dr" in hist else rows[0]["condition"])
                and r["protocol"] == "start_zero")
    L = [f"# Eval report: {name}", "",
         f"- Policy: `{args.policy}` (model sha256[:16] {meta['policy_sha']})",
         f"- Reference: `{motion_path}` ({duration:.2f} s, sha256[:16] {meta['motion_sha']})",
         f"- Git: {commit}{' (dirty)' if dirty else ''}  |  DR set: {DR_NAME}  |  base seed {args.seed}",
         f"- Command: `{meta['command']}`",
         f"- Wall time: {wall:.0f} s, {len(jobs)} episodes",
         "", f"**HEADLINE competition score (dr / start_zero): {head['score']:.3f}**  "
             f"(accuracy {head['accuracy']:.3f}, smoothness {head['smoothness']:.3f}, completion {head['completion']:.3f}; "
             f"success {head['success']:.3f})", "",
         "| " + " | ".join(show) + " |", "|" + "---|" * len(show)]
    for r in rows:
        L.append("| " + " | ".join(fmt(r[k], k) for k in show) + " |")
    L += ["", "## Falls per second of the clip (all protocols)", "",
          "| second | " + " | ".join(hist) + " |", "|---|" + "---|" * len(hist)]
    for s_ in range(nsec):
        L.append(f"| {s_} | " + " | ".join(str(int(hist[c][s_])) for c in hist) + " |")
    L += ["", "## Grid: success per start time", "", "| start s | " + " | ".join(hist) + " |",
          "|---|" + "---|" * len(hist)]
    for t_ in grid:
        cells = []
        for c in hist:
            sel = [e for e in eps if e["condition"] == c and e["protocol"] == "grid" and abs(e["start_t"] - t_) < 1e-6]
            cells.append(f"{sum(not e['fell'] for e in sel)}/{len(sel)}")
        L.append(f"| {t_:g} | " + " | ".join(cells) + " |")
    L += ["", "## Most torque-saturated joints (fraction of substeps at >= 99% of force limit)", "",
          "| condition | protocol | top-5 joints |", "|---|---|---|"]
    for (c, pr), sj in sat_by_row.items():
        top = np.argsort(-sj)[:5]
        L.append(f"| {c} | {pr} | " + ", ".join(f"{act_names[i].replace('_joint', '')} {sj[i]:.2f}" for i in top) + " |")
    L += ["", "Definitions, DR ranges and score normalizations: see docstring of `eval/evaluate.py`."]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:12 + len(rows)]))
    print(f"\nReport: {out}/report.md")


if __name__ == "__main__":
    main()
