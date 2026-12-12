"""
Freeze the robot+scene that an mjlab task TRAINS on into a standalone MuJoCo XML (CPU MuJoCo only, no mjlab needed),
for evaluation (eval/evaluate.py MjlabOnnxAdapter) and sim2sim.

What it does (and verifies):
  1. builds the task's Scene exactly like training (mjlab Scene(cfg.scene)), exports the spec XML;
  2. strips the "robot/" name prefix, re-orders actuators into JOINT order (policy/joint order), so ctrl[i] drives
     qpos[7+i];
  3. writes the task's sim options (timestep, integrator, solver, iterations, ...) into <option>;
  4. copies the meshes next to the XML;
  5. VERIFY: compiles the frozen XML and compares it field-by-field with mjlab's own compiled model (+ sim options),
     with actuators mapped by name; then rolls both CPU models forward 200 steps from the same state with the same
     random ctrl and reports the max state difference (expected 0 up to float round-off).

Run (inside ~/rl/unitree_rl_mjlab):
  tools/mjpy tools/export_mjlab_model.py Unitree-G1-Tracking-No-State-Estimation eval/models/mjlab_g1
"""
import os
import re
import sys
import json
import shutil
import importlib.metadata as md
import subprocess

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from oph_paths import MJLAB_REPO  # noqa: E402  ($MJLAB_REPO, was "run inside ~/rl/unitree_rl_mjlab")
sys.path.insert(0, MJLAB_REPO)
import src.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab.scene import Scene

TASK, OUT = sys.argv[1], sys.argv[2]
MESHES = os.path.join(MJLAB_REPO, "src/assets/robots/unitree_g1/xmls/assets")

cfg = load_env_cfg(TASK)
cfg.scene.num_envs = 1
sc = Scene(cfg.scene, device="cpu")
m_ref = sc.compile()
cfg.sim.mujoco.apply(m_ref)
xml = sc.spec.to_xml()

# 1) strip prefix
xml = re.sub(r'(?<!class=)"robot/', '"', xml)   # keep default-class names (\"main\" would clash)
xml = re.sub(r"(<default>\n)\s*<default/>\n", r"\1", xml, count=1)   # spec.to_xml() emits an empty <default/> MuJoCo rejects
# 2) reorder actuators by joint order
jnames = [m_ref.joint(i).name.replace("robot/", "") for i in range(m_ref.njnt) if m_ref.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
blk = re.search(r"(\s*<actuator>\n)(.*?)(\n\s*</actuator>)", xml, re.S)
lines = [ln for ln in blk.group(2).split("\n") if ln.strip()]
by_joint = {re.search(r'joint="([^"]+)"', ln).group(1): ln for ln in lines}
assert set(by_joint) == set(jnames), "actuator set != joint set"
# spec.to_xml() writes 6 significant digits; restore exact gains (kp = armature * w^2 is not a round number)
def _full(ln, j):
    a = m_ref.actuator(f"robot/{j}").id
    ln = re.sub(r'gainprm="[^"]*"', f'gainprm="{" ".join(repr(float(v)) for v in m_ref.actuator_gainprm[a, :1])}"', ln)
    return re.sub(r'biasprm="[^"]*"', f'biasprm="{" ".join(repr(float(v)) for v in m_ref.actuator_biasprm[a, :3])}"', ln)
xml = xml[:blk.start(2)] + "\n".join(_full(by_joint[j], j) for j in jnames) + xml[blk.end(2):]
for j in jnames:   # exact armature
    arm = float(m_ref.dof_armature[m_ref.joint(f"robot/{j}").dofadr[0]])
    xml, n = re.subn(rf'(<joint name="{j}"[^>]*?armature=")[^"]*"', rf'\g<1>{arm!r}"', xml)
    assert n == 1, j
# 3) sim options
o = cfg.sim.mujoco
opt = (f'  <option timestep="{o.timestep}" integrator="{o.integrator}" cone="{o.cone}" jacobian="{o.jacobian}" '
       f'solver="{o.solver.capitalize() if o.solver != "cg" else "CG"}" iterations="{o.iterations}" tolerance="{o.tolerance}" '
       f'ls_iterations="{o.ls_iterations}" ls_tolerance="{o.ls_tolerance}" ccd_iterations="{o.ccd_iterations}" '
       f'impratio="{o.impratio}" gravity="{" ".join(map(str, o.gravity))}"/>\n')
assert not o.disableflags and not o.enableflags
xml = xml.replace('<compiler angle="radian"/>', '<compiler angle="radian" meshdir="meshes"/>\n' + opt, 1)
# 4) write + meshes
os.makedirs(os.path.join(OUT, "meshes"), exist_ok=True)
for f in sorted(set(re.findall(r'file="([^"]+\.(?:stl|STL|obj))"', xml))):
    shutil.copy(os.path.join(MESHES, f), os.path.join(OUT, "meshes", f))
with open(os.path.join(OUT, "scene.xml"), "w") as f:
    f.write(xml)

# 5) verify
m = mujoco.MjModel.from_xml_path(os.path.join(OUT, "scene.xml"))
ref_act = [m_ref.actuator(f"robot/{j}").id for j in jnames]
assert [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)] == jnames
checks = {}
for name in ("body_mass", "body_inertia", "body_ipos", "body_pos", "body_quat", "jnt_range", "dof_armature",
             "dof_damping", "dof_frictionloss", "geom_size", "geom_friction", "geom_contype", "geom_conaffinity",
             "geom_condim", "geom_solref", "geom_solimp", "geom_margin", "geom_priority"):
    checks[name] = float(np.abs(getattr(m, name).astype(float) - getattr(m_ref, name).astype(float)).max())
for name in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_ctrllimited", "actuator_forcelimited"):
    checks[name] = float(np.abs(getattr(m, name).astype(float) - getattr(m_ref, name)[ref_act].astype(float)).max())
for f in ("timestep", "iterations", "ls_iterations", "integrator", "cone", "solver", "impratio", "tolerance", "ls_tolerance"):
    checks["opt." + f] = float(abs(float(getattr(m.opt, f)) - float(getattr(m_ref.opt, f))))
checks["nexclude"] = abs(m.nexclude - m_ref.nexclude)
checks["sizes(nbody,ngeom,njnt,nu,nsensor)"] = float(np.abs(np.array([m.nbody, m.ngeom, m.njnt, m.nu, m.nsensor]) -
                                                              np.array([m_ref.nbody, m_ref.ngeom, m_ref.njnt, m_ref.nu, m_ref.nsensor])).max())
d, d_ref = mujoco.MjData(m), mujoco.MjData(m_ref)
rng = np.random.default_rng(0)
key = m_ref.key_qpos[0] if m_ref.nkey else None
q0 = key.copy() if key is not None else d_ref.qpos.copy()
d.qpos[:] = q0
d_ref.qpos[:] = q0
maxdiff = 0.0
for k in range(200):
    u = q0[7:] + rng.normal(0, 0.1, m.nu)
    d.ctrl[:] = u
    d_ref.ctrl[ref_act] = u
    mujoco.mj_step(m, d)
    mujoco.mj_step(m_ref, d_ref)
    maxdiff = max(maxdiff, float(np.abs(d.qpos - d_ref.qpos).max()), float(np.abs(d.qvel - d_ref.qvel).max()))
checks["rollout_200_steps_max_state_diff"] = maxdiff
bad = {k: v for k, v in checks.items() if v > 1e-9}

meta = dict(task=TASK, generated_by="tools/export_mjlab_model.py",
            unitree_rl_mjlab=subprocess.check_output(["git", "-C", MJLAB_REPO, "log", "--oneline", "-1"], text=True).strip(),
            versions={p: md.version(p) for p in ("mjlab", "mujoco", "mujoco-warp")},
            joint_order=jnames, sim_options=dict(timestep=o.timestep, integrator=o.integrator, solver=o.solver,
                                                 iterations=o.iterations, ls_iterations=o.ls_iterations),
            decimation=cfg.decimation, verify=checks, verify_ok=not bad)
with open(os.path.join(OUT, "meta.json"), "w") as f:
    json.dump(meta, f, indent=1)
print(json.dumps(checks, indent=1))
print("VERIFY", "OK" if not bad else f"FAILED: {bad}")
