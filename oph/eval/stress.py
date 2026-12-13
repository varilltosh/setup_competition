"""
Random-domain stress evaluation (platform Pipeline 4). Built on eval/evaluate.py: same adapters, same physics loop,
same fall rule, same metrics, and for the conditions "nominal" and "dr_v1" EXACTLY the same episodes as evaluate.py
(same seeds -> same DR draw, same noise; asserted by tests/test_stress_equivalence.py). On top it adds:

  * named DR sets (dr_v1 is evaluate.DR, frozen; dr_v2 below, frozen once published) and custom domains,
  * random pushes, motor strength, gravity-tilt slope, fixed control latency (latency sweep),
  * extra metrics: key-body error, tilt statistics, CoM support margin, longest tracking streak, time to fall,
  * 0-100 scores (eval/scoring.py), champion gate vs a baseline report, best/median/worst episode videos.

Condition spec (dict; missing keys = nominal value):
  friction [lo, hi]            all geoms sliding friction, one value per episode (absolute)
  mass_scale [lo, hi]          per-body mass+inertia scale            torso_com [x, y, z]  +- m on torso_link
  kp_scale, kd_scale [lo, hi]  per-joint PD gain scale                motor_strength [lo, hi] force-limit scale
  joint_offset e               calibration offset U[-e, e] rad        obs_noise s  (x dr_v1 obs noise, 0 = off)
  latency_steps [lo, hi]       control latency in 20 ms steps, uniform integer per episode
  push {vel: m/s, interval: [a, b] s}   horizontal root velocity kick every U[a, b] s (direction uniform)
  slope_deg [lo, hi]           ground slope emulated by tilting gravity (uniform direction), flat terrain geometry
Uneven terrain is not implemented (the frozen models have a flat floor); use slope_deg.

CLI:
  python eval/stress.py --policy artifacts/E002_brazil_default_s42_it30000 --out /tmp/e --episodes 20 \
      --conditions nominal,dr_v1,dr_v2 --latency-sweep 0,20,40,60
"""
import os
import sys
import csv
import json
import time
import argparse
import subprocess
from collections import deque
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oph_paths import setup_headless_gl  # noqa: E402
setup_headless_gl()                      # before evaluate imports mujoco: EGL on GPU hosts, else OSMesa
import evaluate as E  # noqa: E402  (chdirs to the oph root)
import scoring as S  # noqa: E402
import mujoco  # noqa: E402

CTRL_DT_MS = 20.0
DR_SETS = {
    "nominal": {},
    # dr_v1 == evaluate.DR (frozen). Runs through evaluate.Randomizer.sample so the draws are identical.
    "dr_v1": dict(_frozen="evaluate.DR", friction=E.DR["friction"], mass_scale=E.DR["mass_scale"],
                  torso_com=E.DR["torso_com"], kp_scale=E.DR["kp_scale"], kd_scale=E.DR["kd_scale"],
                  joint_offset=E.DR["joint_offset"], obs_noise=1.0, latency_steps=E.DR["latency_steps"]),
    # dr_v2 (FROZEN from its first use: change -> dr_v3). Harder than dr_v1: + motor strength, pushes, 60 ms latency.
    "dr_v2": dict(friction=(0.3, 1.6), mass_scale=(0.85, 1.25), torso_com=(0.03, 0.05, 0.05),
                  kp_scale=(0.8, 1.2), kd_scale=(0.8, 1.2), motor_strength=(0.8, 1.0), joint_offset=0.02,
                  obs_noise=1.0, latency_steps=(0, 3), push=dict(vel=0.4, interval=(2.0, 4.0))),
}
KEY_BODIES = [("left_ankle_roll_link",), ("right_ankle_roll_link",),
              ("left_wrist_yaw_link", "left_wrist_roll_link"), ("right_wrist_yaw_link", "right_wrist_roll_link")]
TRACK_MM = 100.0


# ===============================================================
# Randomization
# ===============================================================
class StressRandomizer(E.Randomizer):
    """evaluate.Randomizer + motor strength and gravity. sample_spec() draws a custom condition; "dr_v1" goes through
    the frozen evaluate.Randomizer.sample (identical numbers)."""

    def __init__(self, m):
        super().__init__(m)
        self.nom.update(forcerange=m.actuator_forcerange.copy(), gravity=m.opt.gravity.copy())

    def restore(self):
        super().restore()
        self.m.actuator_forcerange[:] = self.nom["forcerange"]
        self.m.opt.gravity[:] = self.nom["gravity"]

    def sample_spec(self, rng, spec):
        m, n = self.m, self.nom
        self.restore()
        if spec.get("_frozen") == "evaluate.DR":
            p = self.sample(rng)
            p["obs_noise"] = 1.0
            return p
        p = dict(joint_offset=np.zeros(m.nu), latency=0, obs_noise=float(spec.get("obs_noise", 0.0)))
        if "friction" in spec:
            p["friction"] = float(rng.uniform(*spec["friction"]))
            m.geom_friction[:, 0] = p["friction"]
        if "mass_scale" in spec:
            ms = rng.uniform(*spec["mass_scale"], m.nbody)
            ms[0] = 1.0
            m.body_mass[:] = n["mass"] * ms
            m.body_inertia[:] = n["inertia"] * ms[:, None]
            p["mass_scale_mean"] = float(ms[1:].mean())
        if "torso_com" in spec:
            com = rng.uniform(-1, 1, 3) * np.array(spec["torso_com"])
            m.body_ipos[self.torso] = n["ipos"][self.torso] + com
            p["torso_com"] = com.tolist()
        kp = rng.uniform(*spec["kp_scale"], m.nu) if "kp_scale" in spec else np.ones(m.nu)
        kd = rng.uniform(*spec["kd_scale"], m.nu) if "kd_scale" in spec else np.ones(m.nu)
        m.actuator_gainprm[:, 0] = n["gain"][:, 0] * kp
        m.actuator_biasprm[:, 1] = n["bias"][:, 1] * kp
        m.actuator_biasprm[:, 2] = n["bias"][:, 2] * kd
        p.update(kp_mean=float(kp.mean()), kd_mean=float(kd.mean()))
        if "motor_strength" in spec:
            s = rng.uniform(*spec["motor_strength"], m.nu)
            m.actuator_forcerange[:] = n["forcerange"] * s[:, None]
            p["motor_strength_mean"] = float(s.mean())
        if spec.get("joint_offset"):
            p["joint_offset"] = rng.uniform(-spec["joint_offset"], spec["joint_offset"], m.nu)
        if "latency_steps" in spec:
            lo, hi = spec["latency_steps"]
            p["latency"] = int(rng.integers(int(lo), int(hi) + 1))
        if "slope_deg" in spec:
            ang = np.radians(rng.uniform(*spec["slope_deg"]))
            yaw = rng.uniform(0, 2 * np.pi)
            g = np.linalg.norm(n["gravity"])
            # tilt gravity by `ang` towards direction yaw == standing on a slope of that angle
            m.opt.gravity[:] = g * np.array([np.sin(ang) * np.cos(yaw), np.sin(ang) * np.sin(yaw), -np.cos(ang)])
            p["slope_deg"] = float(np.degrees(ang))
        return p


# ===============================================================
# Support polygon helpers
# ===============================================================
def _hull(pts):
    pts = sorted(set(map(tuple, np.round(pts, 5))))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def _seg_dist(p, a, b):
    a, b, p = map(np.asarray, (a, b, p))
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def support_margin(p, pts):
    """Signed distance of 2D point p to the convex hull of pts (positive inside)."""
    h = _hull(pts)
    if len(h) == 0:
        return None
    if len(h) == 1:
        return -float(np.linalg.norm(np.asarray(p) - np.asarray(h[0])))
    if len(h) == 2:
        return -_seg_dist(p, h[0], h[1])
    d = min(_seg_dist(p, h[i], h[(i + 1) % len(h)]) for i in range(len(h)))
    inside = all(((h[(i + 1) % len(h)][0] - h[i][0]) * (p[1] - h[i][1])
                  - (h[(i + 1) % len(h)][1] - h[i][1]) * (p[0] - h[i][0])) >= 0 for i in range(len(h)))
    return d if inside else -d


# ===============================================================
# One episode (mirrors evaluate.run_episode; extra metrics and perturbations are additive)
# ===============================================================
def run_episode_ext(ad, rnd, start_t, seed, spec, record=False):
    env = ad.env
    m, d = env.model, env.data
    rng = np.random.default_rng(seed)
    if spec:
        p = rnd.sample_spec(rng, spec)
    else:
        rnd.restore()
        p = dict(joint_offset=np.zeros(m.nu), latency=0, obs_noise=0.0)
    noise_rng = np.random.default_rng([seed, 1])
    push_rng = np.random.default_rng([seed, 2])
    frozen = spec.get("_frozen") == "evaluate.DR" if spec else False
    if "latency_fixed" in (spec or {}):
        p["latency"] = int(spec["latency_fixed"])

    env.t = float(start_t)
    q, v = env.motion.get(env.t)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = q, v
    d.qpos[7:] += rng.normal(0, E.INIT_NOISE, m.nu)
    mujoco.mj_forward(m, d)
    ad.reset()

    dt, fs = env.dt, env.frame_skip
    n_steps = int(np.floor((env.motion.duration - start_t) / dt + 1e-9))
    lo, hi = env.jnt_lo, env.jnt_hi
    frc_lim = np.abs(m.actuator_forcerange).max(axis=1)
    anchor = m.body(E.ANCHOR).id
    pelvis = env.pelvis_id
    bi = getattr(env, "body_ids", slice(1, None))
    keys = []
    for alts in KEY_BODIES:
        for name in alts:
            try:
                keys.append(m.body(name).id)
                break
            except KeyError:
                continue
    robot_root = m.body_rootid[pelvis]          # floor = every geom not on the robot (world plane or mjlab "terrain")
    floor = {i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]] != robot_root}
    queue = deque([None] * (p["latency"] + 1), maxlen=p["latency"] + 1)
    push = (spec or {}).get("push")
    next_push = push_rng.uniform(*push["interval"]) if push else None
    noise_keys = [k for k in E.DR["obs_noise"] if k in ad.idx]
    obs_scale = getattr(ad, "obs_scale", {})

    s = dict(gpos=0.0, rpos=0.0, jpos=0.0, jvel=0.0, key=0.0, n=0)
    q_hist, qref_hist, ctrl_hist, refvel, tilts, margins, rec = [], [], [], [], [], [], []
    tq_max, sat, substeps = 0.0, np.zeros(m.nu), 0
    fell, fall_t, streak, best_streak, pushes = False, None, 0, 0, 0
    prev_ctrl = None
    for k in range(n_steps):
        if frozen:
            o = ad.obs(noise_rng, True, p["joint_offset"])             # dr_v1 noise, exactly as evaluate.py
        else:
            o = ad.obs(noise_rng, False, p["joint_offset"])
            if p["obs_noise"] > 0:
                for key in noise_keys:
                    sl = ad.idx[key]
                    sc = E.DR["obs_noise"][key] * p["obs_noise"]
                    o[sl] += noise_rng.uniform(-sc, sc, o[sl].shape) * obs_scale.get(key, 1.0)
        a = ad.act(o)
        ctrl = np.clip(ad.target(a, env.t + dt) + p["joint_offset"], lo, hi)
        queue.append(ctrl)
        applied = queue[0] if queue[0] is not None else (prev_ctrl if prev_ctrl is not None else d.qpos[7:].copy())
        prev_ctrl = applied
        d.ctrl[:] = applied
        if push and env.t - start_t >= next_push:
            ang = push_rng.uniform(0, 2 * np.pi)
            d.qvel[0:2] += push["vel"] * np.array([np.cos(ang), np.sin(ang)])
            next_push += push_rng.uniform(*push["interval"])
            pushes += 1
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
        kp_ = np.linalg.norm((d.xpos[keys] - d.xpos[pelvis]) - (rd.xpos[keys] - rd.xpos[pelvis]), axis=1)
        s["gpos"] += gp.mean()
        s["rpos"] += rp.mean()
        s["key"] += kp_.mean()
        s["jpos"] += np.abs(d.qpos[7:] - q_ref[7:]).mean()
        s["jvel"] += np.abs(d.qvel[6:] - v_ref[6:]).mean()
        s["n"] += 1
        q_hist.append(d.qpos[7:].copy())
        qref_hist.append(q_ref[7:].copy())
        ctrl_hist.append(applied.copy())
        refvel.append(v_ref[6:].copy())
        if record:
            rec.append(d.qpos.copy())
        streak = streak + 1 if rp.mean() * 1000 < TRACK_MM else 0
        best_streak = max(best_streak, streak)
        pts = [c.pos[:2].copy() for c in d.contact[:d.ncon] if (c.geom1 in floor) != (c.geom2 in floor)]
        if pts:
            mg = support_margin(d.subtree_com[pelvis][:2], pts)
            if mg is not None:
                margins.append(mg)

        z_err = abs(d.xpos[anchor][2] - rd.xpos[anchor][2])
        up, up_ref = E.quat_up(d.xmat[anchor].reshape(3, 3)), E.quat_up(rd.xmat[anchor].reshape(3, 3))
        tilt = float(np.arccos(np.clip(up @ up_ref, -1, 1)))
        tilts.append(tilt)
        if z_err > E.FALL_Z or tilt > E.FALL_TILT:
            fell, fall_t = True, env.t
            break

    Q, QR, C, RV = map(np.asarray, (q_hist, qref_hist, ctrl_hist, refvel))
    jerk = np.diff(Q, 3, axis=0) / dt ** 3 if len(Q) > 3 else np.zeros((0, m.nu))
    jerk_ref = np.diff(QR, 3, axis=0) / dt ** 3 if len(QR) > 3 else np.zeros((0, m.nu))
    crate = np.diff(C, axis=0) / dt if len(C) > 1 else np.zeros((0, m.nu))
    avail = n_steps * dt
    out = dict(
        start_t=float(start_t), seed=int(seed), fell=fell, fall_t=fall_t,
        steps=s["n"], completion=(s["n"] * dt / avail) if avail > 0 else 1.0,
        sum_gpos=s["gpos"], sum_rpos=s["rpos"], sum_jpos=s["jpos"], sum_jvel=s["jvel"], sum_key=s["key"],
        sumsq_jerk=float((jerk ** 2).sum()), n_jerk=int(jerk.size),
        sumsq_jerk_ref=float((jerk_ref ** 2).sum()),
        sumsq_crate=float((crate ** 2).sum()), n_crate=int(crate.size),
        sumsq_refvel=float((RV[1:] ** 2).sum()) if len(RV) > 1 else 0.0,
        torque_ratio_max=tq_max, sat_substeps=sat, substeps=substeps,
        latency=p["latency"], friction=p.get("friction"), mass_scale_mean=p.get("mass_scale_mean"),
        kp_mean=p.get("kp_mean"), motor_strength_mean=p.get("motor_strength_mean"), slope_deg=p.get("slope_deg"),
        pushes=pushes, tilt_mean=float(np.mean(tilts)) if tilts else 0.0, tilt_max=float(np.max(tilts)) if tilts else 0.0,
        margins=np.asarray(margins, np.float32), longest_track_s=best_streak * dt,
        longest_track_frac=best_streak / max(n_steps, 1),
    )
    if record:
        out["qpos"] = np.asarray(rec)
    return out


def aggregate_ext(eps):
    agg = E.aggregate(eps)
    n = sum(e["steps"] for e in eps)
    allm = np.concatenate([e["margins"] for e in eps]) if eps else np.zeros(0)
    fall_ts = [e["fall_t"] - e["start_t"] for e in eps if e["fell"]]
    agg.update(
        keybody_mm=1000 * sum(e["sum_key"] for e in eps) / max(n, 1),
        tilt_mean_rad=float(np.average([e["tilt_mean"] for e in eps], weights=[max(e["steps"], 1) for e in eps])),
        tilt_max_rad=float(max(e["tilt_max"] for e in eps)),
        com_margin_mean_m=float(allm.mean()) if allm.size else None,
        com_margin_p10_m=float(np.percentile(allm, 10)) if allm.size else None,
        com_outside_frac=float((allm < 0).mean()) if allm.size else None,
        longest_track_s_mean=float(np.mean([e["longest_track_s"] for e in eps])),
        longest_track_frac=float(np.mean([e["longest_track_frac"] for e in eps])),
        time_to_fall_s=dict(n=len(fall_ts), mean=float(np.mean(fall_ts)) if fall_ts else None,
                            hist=np.histogram(fall_ts, bins=10, range=(0, max(1.0, max(fall_ts, default=1.0))))[0].tolist()
                            if fall_ts else []),
    )
    return agg


# ===============================================================
# Parallel workers
# ===============================================================
_AD = _RND = None


def _init_worker(policy, motion):
    global _AD, _RND
    _AD = E.make_adapter(policy, motion)
    _RND = StressRandomizer(_AD.env.model)


def _job(job):
    cond, spec, start_t, seed, idx = job
    r = run_episode_ext(_AD, _RND, start_t, seed, spec)
    r.update(condition=cond, episode=idx)
    return r


def build_conditions(names, custom=None, latency_sweep_ms=None):
    """names: list of DR set names; custom: {name: spec}; latency sweep -> conditions lat_<ms>ms (nominal + fixed lag).
    Returns ordered {name: spec}."""
    conds = {}
    for n in names:
        if n not in DR_SETS:
            raise ValueError(f"unknown DR set {n!r}; known: {list(DR_SETS)} (custom domains go in 'custom')")
        conds[n] = dict(DR_SETS[n])
    for n, spec in (custom or {}).items():
        if n in DR_SETS:
            raise ValueError(f"custom condition name {n!r} clashes with a frozen DR set")
        conds[n] = dict(spec)
    for ms in latency_sweep_ms or []:
        conds[f"lat_{int(ms)}ms"] = dict(latency_fixed=int(round(float(ms) / CTRL_DT_MS)))
    return conds


def episode_seed(base, cond_index, name, i):
    # nominal / dr_v1 use evaluate.py's start_zero seeds (base + i) -> identical episodes to evaluate.py
    return base + i if name in ("nominal", "dr_v1") else base + 100000 * (cond_index + 1) + i


def run_stress(policy, out, motion=None, conditions=None, episodes=20, seed=1000, workers=None, weights=None,
               cond_weights=None, baseline=None, videos=True, video_path=None, video_condition=None,
               progress=None, log=print, cancel_check=None):
    """cancel_check: optional callable that raises when the job is cancelled (called between videos and while rendering)."""
    conds = conditions or build_conditions(["nominal", "dr_v1"])
    os.makedirs(out, exist_ok=True)
    probe = E.make_adapter(policy, motion)
    motion_path = probe.info["env_kwargs"]["motion_file"] if probe.info["type"].startswith("sb3") else probe.motion_path
    jobs = []
    for ci, (name, spec) in enumerate(conds.items()):
        for i in range(episodes):
            jobs.append((name, spec, 0.0, episode_seed(seed, ci, name, i), i))
    workers = max(1, min(workers or (os.cpu_count() or 2), len(jobs)))
    log(f"{len(jobs)} episodes ({len(conds)} conditions x {episodes}), {workers} workers, "
        f"clip {probe.env.motion_file_name} ({probe.env.motion.duration:.2f} s)")
    t0 = time.time()
    eps = []
    with get_context("fork").Pool(workers, initializer=_init_worker, initargs=(policy, motion)) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            eps.append(r)
            if progress:
                progress(i + 1, len(jobs))
    wall = time.time() - t0

    per = {}
    for name in conds:
        sel = [e for e in eps if e["condition"] == name]
        agg = aggregate_ext(sel)
        sat = agg.pop("_sat_joint")
        sc = S.sub_scores(agg, weights)
        names_ = [probe.env.model.actuator(i).name for i in range(probe.env.model.nu)]
        agg["top_saturated_joints"] = {names_[i]: float(sat[i]) for i in np.argsort(-sat)[:5]}
        per[name] = dict(spec={k: v for k, v in conds[name].items()}, metrics=agg, scores=sc)
    overall = S.overall({n: v["scores"] for n, v in per.items()}, cond_weights)
    rep = dict(policy=os.path.abspath(policy), policy_type=probe.info["type"],
               policy_sha256=E.file_sha(probe.policy_file) if hasattr(probe, "policy_file") else None,
               motion=os.path.abspath(motion_path), motion_sha256=E.file_sha(motion_path),
               duration_s=probe.env.motion.duration, episodes_per_condition=episodes, base_seed=seed,
               wall_s=wall, conditions=per, overall_score=overall, weights=dict(S.DEFAULT_WEIGHTS, **(weights or {})),
               condition_weights=cond_weights or {}, formulas=S.FORMULAS, dr_sets_frozen=["dr_v1", "dr_v2"],
               fall_rule=dict(anchor=E.ANCHOR, z=E.FALL_Z, tilt=E.FALL_TILT), notes=[
                   "nominal and dr_v1 episodes are identical to eval/evaluate.py start_zero episodes (same seeds)",
                   "slope is emulated by tilting gravity; uneven terrain is not implemented",
                   "com_margin uses the CoM ground projection vs the contact support polygon (ZMP not computed)"])
    if baseline:
        with open(baseline) as f:
            rep["champion_gate"] = S.champion_gate(rep, json.load(f))
        rep["champion_gate"]["baseline"] = os.path.abspath(baseline)

    # episodes.csv (condition "dr" for dr_v1 rows so eval/dr_breakdown.py works unchanged)
    ep_keys = ["condition", "protocol", "start_t", "seed", "fell", "fall_t", "steps", "completion",
               "torque_ratio_max", "latency", "friction", "mass_scale_mean", "kp_mean", "motor_strength_mean",
               "slope_deg", "pushes", "tilt_mean", "tilt_max", "longest_track_s", "condition_name"]
    eps.sort(key=lambda e: (list(conds).index(e["condition"]), e["episode"]))
    with open(os.path.join(out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ep_keys, extrasaction="ignore")
        w.writeheader()
        for e in eps:
            w.writerow(dict(e, condition="dr" if e["condition"] == "dr_v1" else e["condition"], protocol="start_zero",
                            condition_name=e["condition"]))
    if "dr_v1" in conds:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dr_breakdown.py"),
                        out], check=False, capture_output=True)

    # best / median / worst episode videos (re-run with the same seed: deterministic)
    rep["videos"] = []
    if videos:
        vc = video_condition or ("dr_v1" if "dr_v1" in conds else list(conds)[-1])
        sel = [e for e in eps if e["condition"] == vc]
        key = lambda e: (e["completion"], -e["sum_rpos"] / max(e["steps"], 1))
        ranked = sorted(sel, key=key)
        picks = {"worst": ranked[0], "median": ranked[len(ranked) // 2], "best": ranked[-1]}
        try:
            rep["videos"] = render_videos(policy, motion, conds[vc], vc, picks, out, video_path, log, cancel_check)
        except Exception as ex:          # videos are a bonus: report, do not fail the evaluation
            if cancel_check:
                cancel_check()           # ...but a user cancel must stop the whole job, not just the videos
            rep["video_error"] = f"{type(ex).__name__}: {ex}"
            log(f"video rendering failed: {rep['video_error']}")

    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write(report_md(rep))
    log(f"overall score {overall:.1f} / 100   ({wall:.0f} s)")
    return rep


def render_videos(policy, motion, spec, cond, picks, out, dancer_video, log, cancel_check=None):
    sys.path.insert(0, E.ROOT)
    from oph_render import render_panels, VideoPanel, MotionPanel
    ad = E.make_adapter(policy, motion)
    rnd = StressRandomizer(ad.env.model)
    m = ad.env.model
    ref = ad.env.motion
    d = np.load(getattr(ad, "motion_path", None) or ad.info["env_kwargs"]["motion_file"])
    off = float(d["video_offset_s"]) if "video_offset_s" in d.files else 0.0
    vids = []
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)
    for tag, e in picks.items():
        if cancel_check:
            cancel_check()
        r = run_episode_ext(ad, rnd, e["start_t"], e["seed"], spec, record=True)
        rnd.restore()
        fn = os.path.join(out, "videos", f"{tag}_{cond}_seed{e['seed']}.mp4")
        log(f"rendering {tag} episode (seed {e['seed']}, completion {r['completion']:.2f}) -> {fn}")
        panels = []
        if dancer_video:
            panels.append(VideoPanel(dancer_video, off + e["start_t"], "dancer"))
        robot_q = r["qpos"]
        panels.append(MotionPanel(robot_q, 1.0 / ad.env.dt, m, f"robot ({cond})", start_s=ad.env.dt))
        panels.append(MotionPanel(ref.qpos, ref.fps, mujoco.MjModel.from_xml_path(_model_xml(ad)), "reference",
                                  start_s=-e["start_t"]))
        render_panels(fn, panels, ref.duration - e["start_t"], fps=25.0,
                      progress=(lambda d, t: cancel_check()) if cancel_check else None)
        vids.append(dict(tag=tag, condition=cond, seed=e["seed"], file=os.path.relpath(fn, out),
                         completion=r["completion"], fell=r["fell"]))
    return vids


def _model_xml(ad):
    if ad.info["type"] == "mjlab_onnx":
        return ad.info["policy_json"]["model_xml"]
    from oph_paths import G1_SCENE
    return G1_SCENE


def report_md(rep):
    L = [f"# Stress evaluation: {os.path.basename(rep['policy'])}", "",
         f"- policy `{rep['policy']}` ({rep['policy_type']}, sha256[:16] {rep['policy_sha256']})",
         f"- reference `{rep['motion']}` ({rep['duration_s']:.2f} s, sha256[:16] {rep['motion_sha256']})",
         f"- {rep['episodes_per_condition']} episodes per condition, base seed {rep['base_seed']}, wall {rep['wall_s']:.0f} s",
         "", f"**Overall score: {rep['overall_score']:.1f} / 100**", ""]
    if "champion_gate" in rep:
        g = rep["champion_gate"]
        L += [f"**Champion gate vs `{g['baseline']}`: {'PASS' if g['pass_'] else 'FAIL'}**  ({g['rule']})", ""]
        L += [f"- {r}" for r in g["reasons"]] + [""]
    cols = ["condition", "success", "completion", "Empjpe_mrad", "Empbpe_mm", "Eg_mpbpe_mm", "keybody_mm",
            "jerk_rms", "act_rate_rms", "tilt_mean_rad", "com_outside_frac", "torque_sat_frac",
            "accuracy", "continuity", "balance", "overall"]
    L += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for n, c in rep["conditions"].items():
        row = [n] + [c["metrics"].get(k) for k in cols[1:12]] + [c["scores"][k] for k in cols[12:]]
        L.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) and abs(v) < 10 else
                                   (f"{v:.1f}" if isinstance(v, float) else str(v)) for v in row) + " |")
    L += ["", "## Condition definitions", ""]
    for n, c in rep["conditions"].items():
        L.append(f"- **{n}**: `{json.dumps(c['spec'], default=str)}`")
    if rep.get("videos"):
        L += ["", "## Videos (dancer | robot | reference)", ""] + [f"- {v['tag']}: `{v['file']}`" for v in rep["videos"]]
    L += ["", "## Score formulas", "", "```", rep["formulas"].strip(), "```", "", "## Notes", ""]
    L += [f"- {n}" for n in rep["notes"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Random-domain stress evaluation (adds to eval/evaluate.py)")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--motion", default=None)
    ap.add_argument("--conditions", default="nominal,dr_v1", help=f"comma list of {list(DR_SETS)}")
    ap.add_argument("--custom", default=None, help="JSON {name: spec} of custom domains")
    ap.add_argument("--latency-sweep", default="", help="e.g. 0,20,40,60 (ms)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--weights", default=None, help='JSON {"accuracy":0.4,"continuity":0.3,"balance":0.3}')
    ap.add_argument("--baseline", default=None, help="report.json of a baseline for the champion gate")
    ap.add_argument("--video", default=None, help="dancer video for the left panel")
    ap.add_argument("--no-videos", action="store_true")
    a = ap.parse_args()
    conds = build_conditions([c for c in a.conditions.split(",") if c], json.loads(a.custom) if a.custom else None,
                             [float(x) for x in a.latency_sweep.split(",") if x])
    run_stress(a.policy, a.out, a.motion, conds, a.episodes, a.seed, a.workers,
               json.loads(a.weights) if a.weights else None, None, a.baseline, not a.no_videos, a.video)
