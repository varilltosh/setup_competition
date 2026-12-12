"""
Build-time export of the menagerie G1 (the model the motions are retargeted to) for the three.js editor:
  <out>/robot.json   kinematic tree (body pos/quat relative to parent, hinge joints with axis/range/qpos index),
                     visual geoms (mesh name, pos, quat, rgba), qpos layout, key bodies for IK gizmos
  <out>/meshes/<name>.glb   COMPILED MuJoCo mesh vertices (MuJoCo re-centres meshes at compile time, so the raw STL
                     files would not line up with geom_pos/geom_quat; these do, exactly)

  python export_robot.py /opt/mujoco_menagerie/unitree_g1/scene.xml out/
"""
import os
import sys
import json

import numpy as np
import mujoco
import trimesh

scene, out = sys.argv[1], sys.argv[2]
m = mujoco.MjModel.from_xml_path(scene)
os.makedirs(os.path.join(out, "meshes"), exist_ok=True)

bodies = []
done_mesh = set()
for b in range(m.nbody):
    j = None
    if m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_HINGE:
        ji = m.body_jntadr[b]
        j = dict(name=m.joint(ji).name, axis=m.jnt_axis[ji].tolist(), pos=m.jnt_pos[ji].tolist(),
                 range=m.jnt_range[ji].tolist(), limited=bool(m.jnt_limited[ji]), qpos=int(m.jnt_qposadr[ji]))
    elif m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE:
        j = dict(name=m.joint(m.body_jntadr[b]).name, type="free", qpos=int(m.jnt_qposadr[m.body_jntadr[b]]))
    geoms = []
    for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_contype[g] or m.geom_conaffinity[g]:
            continue                                   # visual meshes only (collision geoms have contacts enabled)
        mid = m.geom_dataid[g]
        name = m.mesh(mid).name
        if name not in done_mesh:
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            tm = trimesh.Trimesh(m.mesh_vert[va:va + vn].copy(), m.mesh_face[fa:fa + fn].copy(), process=False)
            tm.export(os.path.join(out, "meshes", f"{name}.glb"))
            done_mesh.add(name)
        rgba = m.geom_rgba[g].tolist()
        if m.geom_matid[g] >= 0:
            rgba = m.mat_rgba[m.geom_matid[g]].tolist()
        geoms.append(dict(mesh=name, pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist(), rgba=rgba))
    bodies.append(dict(id=b, name=m.body(b).name, parent=int(m.body_parentid[b]), pos=m.body_pos[b].tolist(),
                       quat=m.body_quat[b].tolist(), joint=j, geoms=geoms))

joints = [dict(name=m.joint(i).name, qpos=int(m.jnt_qposadr[i]), range=m.jnt_range[i].tolist(),
               limited=bool(m.jnt_limited[i])) for i in range(1, m.njnt)]
key = m.key("stand").id
spec = dict(model=os.path.relpath(scene, os.path.dirname(os.path.dirname(scene))), nq=int(m.nq), nv=int(m.nv),
            bodies=bodies, joints=joints, stand_qpos=m.key_qpos[key].tolist(),
            gizmo_bodies=["left_wrist_roll_link", "right_wrist_roll_link", "left_ankle_roll_link",
                          "right_ankle_roll_link", "left_elbow_link", "right_elbow_link", "left_knee_link",
                          "right_knee_link"],
            ik_keypoints=["left_hip_pitch_link", "right_hip_pitch_link", "left_knee_link", "right_knee_link",
                          "left_ankle_roll_link", "right_ankle_roll_link", "left_shoulder_roll_link",
                          "right_shoulder_roll_link", "left_elbow_link", "right_elbow_link",
                          "left_wrist_roll_link", "right_wrist_roll_link"])
with open(os.path.join(out, "robot.json"), "w") as f:
    json.dump(spec, f)
print(f"exported {len(bodies)} bodies, {len(done_mesh)} meshes, {len(joints)} joints -> {out}")
