"""
Step 1: Meet the robot.

Loads the Unitree G1 into MuJoCo and prints a "body report":
how many joints it has, their names, and how far each one can bend.

Run:  .venv/bin/python look_at_g1.py
"""
import os
import numpy as np
import mujoco

# ---------------------------------------------------------------
# 1) Find and load the robot model (an XML file that describes
#    every body part, joint, motor, mass, and collision shape).
# ---------------------------------------------------------------
from oph_paths import G1_SCENE as SCENE   # $OPH_G1_SCENE / $MENAGERIE_DIR (was ~/mujoco_menagerie/...)

model = mujoco.MjModel.from_xml_path(SCENE)  # the robot's "blueprint" (never changes)
data = mujoco.MjData(model)                  # the robot's "current state" (changes every step)

print("=== G1 body report ===")
print(f"Number of joints (njnt):      {model.njnt}")
print(f"Size of qpos (nq):            {model.nq}")
print(f"Size of qvel (nv):            {model.nv}")
print(f"Number of motors (nu):        {model.nu}")
print(f"Physics timestep:             {model.opt.timestep} s")
print()

# ---------------------------------------------------------------
# 2) List every joint with its limits.
#
#    Useful pieces of the model:
#      model.joint(i).name   -> joint name (a string)
#      model.jnt_type[i]     -> 0 = free (6-DoF floating base), 3 = hinge
#      model.jnt_limited[i]  -> 1 if the joint has a min/max limit
#      model.jnt_range[i]    -> [min, max] in radians
#      np.degrees(x)         -> radians -> degrees
# ---------------------------------------------------------------
print(f"{'#':>2}  {'joint name':<28} {'min (deg)':>10} {'max (deg)':>10}")
print("-" * 54)

for i in range(model.njnt):
    # TODO (you): print one line per joint.
    print(model.joint(i).name)
    if model.jnt_limited[i]==1:
        print(np.degrees(model.jnt_range[i]))
    else:
        if model.jnt_type[i]==0:
            print("free")
    
    #   - If the joint is limited, print its min and max in DEGREES.
    #   - If it is NOT limited (the floating base), print "free" instead.
    # Hint: use an f-string like  f"{i:>2}  {name:<28} {lo:>10.1f} {hi:>10.1f}"
    pass

print()

# ---------------------------------------------------------------
# 3) Put the robot in its "stand" pose and check its height.
#    A keyframe is a saved pose stored inside the XML file.
# ---------------------------------------------------------------
key_id = model.key("stand").id
mujoco.mj_resetDataKeyframe(model, data, key_id)
mujoco.mj_forward(model, data)  # compute positions without moving time forward

pelvis_height = data.qpos[2]    # qpos[0:3] = base x, y, z
print(f"Pelvis height in 'stand' pose: {pelvis_height:.3f} m")

# ---------------------------------------------------------------
# 4) Experiments: what keeps the robot standing?
#
#    In this G1 model every motor is a POSITION actuator:
#      data.ctrl[j] = the TARGET ANGLE (radians) for motor j.
#    The motor acts like a stiff spring (kp) pulling the joint
#    toward that target:  torque = kp * (target - angle) - damping
# ---------------------------------------------------------------
print(f"Motor stiffness kp (first motor): {model.actuator_gainprm[0, 0]}")
steps = int(2.0 / model.opt.timestep)   # 2 seconds of simulated time

# (a) Hold the stand pose: target = the stand angles.
mujoco.mj_resetDataKeyframe(model, data, key_id)
data.ctrl[:] = model.key_ctrl[key_id]
for _ in range(steps):
    mujoco.mj_step(model, data)
print(f"(a) After 2 s HOLDING stand pose:  pelvis = {data.qpos[2]:.3f} m")

# (b) Switch all motors OFF (stiffness = 0, no spring at all).
model_off = mujoco.MjModel.from_xml_path(SCENE)
model_off.actuator_gainprm[:, 0] = 0.0
model_off.actuator_biasprm[:, :] = 0.0
data_off = mujoco.MjData(model_off)
mujoco.mj_resetDataKeyframe(model_off, data_off, key_id)
for _ in range(steps):
    mujoco.mj_step(model_off, data_off)
print(f"(b) After 2 s with MOTORS OFF:     pelvis = {data_off.qpos[2]:.3f} m")
