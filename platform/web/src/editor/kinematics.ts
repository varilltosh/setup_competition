// Forward kinematics of the menagerie G1 in the browser, from robot.json (exported at build time from the same
// MuJoCo model the server uses). MuJoCo conventions: z up, quaternions (w, x, y, z), hinge rotates the body about
// `axis` through the joint anchor `pos` (both in the body frame).
import * as THREE from "three";

export type Geom = { mesh: string; pos: number[]; quat: number[]; rgba: number[] };
export type Body = {
  id: number; name: string; parent: number; pos: number[]; quat: number[];
  joint: null | { name: string; type?: "free"; axis?: number[]; pos?: number[]; range?: number[]; limited?: boolean; qpos: number };
  geoms: Geom[];
};
export type Robot = {
  nq: number; nv: number; bodies: Body[]; joints: { name: string; qpos: number; range: number[]; limited: boolean }[];
  stand_qpos: number[]; gizmo_bodies: string[]; ik_keypoints: string[];
};

export const mjQuat = (q: number[]) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);

const _t = new THREE.Matrix4(), _r = new THREE.Matrix4(), _a = new THREE.Vector3(), _q = new THREE.Quaternion();

export class Kinematics {
  robot: Robot;
  local: THREE.Matrix4[];          // constant body-in-parent transforms
  world: THREE.Matrix4[];
  index: Map<string, number>;
  constructor(robot: Robot) {
    this.robot = robot;
    this.local = robot.bodies.map((b) => new THREE.Matrix4().compose(new THREE.Vector3(...b.pos), mjQuat(b.quat), new THREE.Vector3(1, 1, 1)));
    this.world = robot.bodies.map(() => new THREE.Matrix4());
    this.index = new Map(robot.bodies.map((b) => [b.name, b.id]));
  }
  /** Fill this.world for one qpos frame (length nq). */
  update(q: ArrayLike<number>) {
    const B = this.robot.bodies;
    for (let i = 0; i < B.length; i++) {
      const b = B[i];
      const w = this.world[i];
      if (i === 0) { w.identity(); continue; }
      const j = b.joint;
      if (j && j.type === "free") {
        const a = j.qpos;
        w.compose(new THREE.Vector3(q[a], q[a + 1], q[a + 2]), new THREE.Quaternion(q[a + 4], q[a + 5], q[a + 6], q[a + 3]).normalize(), new THREE.Vector3(1, 1, 1));
        continue;
      }
      w.multiplyMatrices(this.world[b.parent], this.local[i]);
      if (j && j.axis) {
        const p = j.pos || [0, 0, 0];
        _a.set(j.axis[0], j.axis[1], j.axis[2]).normalize();
        _q.setFromAxisAngle(_a, q[j.qpos]);
        _t.makeTranslation(p[0], p[1], p[2]);
        w.multiply(_t);
        _r.makeRotationFromQuaternion(_q);
        w.multiply(_r);
        _t.makeTranslation(-p[0], -p[1], -p[2]);
        w.multiply(_t);
      }
    }
  }
  pos(name: string) {
    const i = this.index.get(name);
    return i == null ? new THREE.Vector3() : new THREE.Vector3().setFromMatrixPosition(this.world[i]);
  }
}

/** Cosine blending window: weight of an edit at distance k frames, for half-width `blend` (0 = only that frame). */
export const blendWeight = (k: number, blend: number) => (blend <= 0 ? (k === 0 ? 1 : 0) : Math.abs(k) > blend ? 0 : 0.5 * (1 + Math.cos((Math.PI * k) / (blend + 1))));

export type Motion = { T: number; nq: number; data: Float64Array };
export const frameOf = (m: Motion, t: number) => m.data.subarray(t * m.nq, (t + 1) * m.nq);
export const toMotion = (rows: number[][]): Motion => {
  const T = rows.length, nq = rows[0].length, data = new Float64Array(T * nq);
  rows.forEach((r, i) => data.set(r, i * nq));
  return { T, nq, data };
};
export const toRows = (m: Motion) => Array.from({ length: m.T }, (_, i) => Array.from(frameOf(m, i)));

/** Apply a delta (on indices `idx`) centred at frame f with cosine falloff, clamped to joint limits. */
export function applyDelta(m: Motion, f: number, delta: Map<number, number>, blend: number, limits: Map<number, number[]>) {
  const out: Motion = { ...m, data: m.data.slice() };
  for (let k = -blend; k <= blend; k++) {
    const t = f + k;
    if (t < 0 || t >= m.T) continue;
    const w = blendWeight(k, blend);
    if (w <= 0) continue;
    delta.forEach((d, i) => {
      let v = out.data[t * m.nq + i] + w * d;
      const lim = limits.get(i);
      if (lim) v = Math.min(lim[1], Math.max(lim[0], v));
      out.data[t * m.nq + i] = v;
    });
  }
  return out;
}
