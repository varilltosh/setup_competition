// Pipeline 2: pose-correction editor. Robot (three.js) + dancer video side by side, timeline with quality flags,
// joint sliders and IK gizmos (IK solved on the server with MuJoCo), edits blended over neighbouring frames,
// smoothing / mirror / re-floor on a frame range, undo/redo, autosaved draft, validation, versioned save.
import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Grid, Line, OrbitControls, TransformControls } from "@react-three/drei";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { api, fileUrl } from "../api";
import { Collapsible, ErrorBox, Num, Spinner, Stat, Toggle } from "../components/ui";
import { applyDelta, frameOf, Kinematics, mjQuat, Motion, Robot, toMotion, toRows } from "./kinematics";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const FLAG_COLORS: Record<string, string> = { foot_slide: "#f59e0b", penetration: "#ef4444", joint_limit: "#8b5cf6", jump: "#06b6d4", low_visibility: "#94a3b8" };
const MAX_UNDO = 40;

let robotCache: Promise<{ robot: Robot; geoms: Map<string, THREE.BufferGeometry> }> | null = null;
function loadRobot() {
  if (!robotCache) robotCache = (async () => {
    const robot: Robot = await (await fetch("/robot/robot.json")).json();
    const names = new Set(robot.bodies.flatMap((b) => b.geoms.map((g) => g.mesh)));
    const loader = new GLTFLoader();
    const geoms = new Map<string, THREE.BufferGeometry>();
    await Promise.all([...names].map(async (n) => {
      const g = await loader.loadAsync(`/robot/meshes/${n}.glb`);
      g.scene.traverse((o: any) => { if (o.isMesh && !geoms.has(n)) { o.geometry.computeVertexNormals(); geoms.set(n, o.geometry); } });
    }));
    return { robot, geoms };
  })();
  return robotCache;
}

type Loaded = { motion: string; fps: number; frames: number; video_offset_s: number; video: string | null; qpos: number[][]; flags: any; overlay: any; joint_names: string[]; limits: number[][] };
type Edit = { op: string; frame?: number; range?: [number, number]; detail?: any; t: number };

export default function Editor({ pid, motionPath, onSaved }: { pid: string; motionPath: string; onSaved: () => void }) {
  const [rk, setRk] = useState<{ robot: Robot; geoms: Map<string, THREE.BufferGeometry> } | null>(null);
  const [src, setSrc] = useState<Loaded | null>(null);
  const [m, setM] = useState<Motion | null>(null);
  const [orig, setOrig] = useState<Motion | null>(null);
  const [undo, setUndo] = useState<Motion[]>([]);
  const [redo, setRedo] = useState<Motion[]>([]);
  const [edits, setEdits] = useState<Edit[]>([]);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [blend, setBlend] = useState(8);
  const [range, setRange] = useState<[number, number]>([0, 0]);
  const [flags, setFlags] = useState<any>(null);
  const [gizmo, setGizmo] = useState<string | null>(null);
  const [pinFeet, setPinFeet] = useState(true);
  const [showGhost, setShowGhost] = useState(false);
  const [showSkel, setShowSkel] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [val, setVal] = useState<any>(null);
  const [dirty, setDirty] = useState(false);
  const [draftInfo, setDraftInfo] = useState<any>(null);
  const [lastAuto, setLastAuto] = useState<number | null>(null);
  const [note, setNote] = useState("");
  const [smoothW, setSmoothW] = useState(9);
  const video = useRef<HTMLVideoElement>(null);

  // ---- load
  useEffect(() => { loadRobot().then(setRk).catch((e) => setErr(new Error(`robot model: ${e}`))); }, []);
  useEffect(() => {
    setSrc(null); setM(null); setUndo([]); setRedo([]); setEdits([]); setVal(null); setDirty(false);
    api<Loaded>(`projects/${pid}/editor/load?motion=${encodeURIComponent(motionPath)}`).then((d) => {
      setSrc(d); const mm = toMotion(d.qpos); setM(mm); setOrig(mm); setFlags(d.flags); setRange([0, d.frames - 1]); setFrame(0);
      api(`projects/${pid}/editor/draft`).then((dr) => { if (dr && dr.motion === motionPath && dr.qpos?.length === d.frames) setDraftInfo(dr); }).catch(() => {});
    }).catch(setErr);
  }, [pid, motionPath]);

  const kin = useMemo(() => (rk ? new Kinematics(rk.robot) : null), [rk]);
  const limits = useMemo(() => {
    const L = new Map<number, number[]>();
    rk?.robot.joints.forEach((j) => { if (j.limited) L.set(j.qpos, j.range); });
    return L;
  }, [rk]);

  // ---- history
  const commit = useCallback((next: Motion, e: Edit) => {
    setUndo((u) => [...u.slice(-MAX_UNDO + 1), m!]); setRedo([]); setM(next); setEdits((x) => [...x, e]); setDirty(true);
  }, [m]);
  const doUndo = () => { if (!undo.length || !m) return; setRedo((r) => [m, ...r]); setM(undo[undo.length - 1]); setUndo(undo.slice(0, -1)); setDirty(true); };
  const doRedo = () => { if (!redo.length || !m) return; setUndo((u) => [...u, m]); setM(redo[0]); setRedo(redo.slice(1)); setDirty(true); };

  // ---- playback + video sync
  useEffect(() => {
    if (!playing || !src) return;
    let raf = 0, last = performance.now(), acc = 0;
    const tick = (now: number) => {
      acc += ((now - last) / 1000) * src.fps * speed; last = now;
      if (acc >= 1) { const n = Math.floor(acc); acc -= n; setFrame((f) => (f + n) % src.frames); }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, src]);
  useEffect(() => {
    const v = video.current;
    if (!v || !src) return;
    const t = frame / src.fps + (src.video_offset_s || 0);
    if (Math.abs(v.currentTime - t) > 0.06) v.currentTime = Math.max(0, t);
  }, [frame, src]);

  // ---- keyboard
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === "INPUT" || (e.target as HTMLElement).tagName === "TEXTAREA") return;
      if (e.key === " ") { e.preventDefault(); setPlaying((p) => !p); }
      else if (e.key === "ArrowRight") setFrame((f) => Math.min((src?.frames || 1) - 1, f + (e.shiftKey ? 10 : 1)));
      else if (e.key === "ArrowLeft") setFrame((f) => Math.max(0, f - (e.shiftKey ? 10 : 1)));
      else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? doRedo() : doUndo(); }
      else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") { e.preventDefault(); doRedo(); }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  });

  // ---- autosave draft (every 15 s while there are unsaved edits)
  useEffect(() => {
    if (!dirty || !m) return;
    const t = setTimeout(() => {
      api(`projects/${pid}/editor/draft`, { method: "PUT", json: { motion: motionPath, fps: src?.fps, qpos: toRows(m), edits } })
        .then((r) => setLastAuto(r.saved_at)).catch(() => {});
    }, 15000);
    return () => clearTimeout(t);
  }, [m, dirty]);  // eslint-disable-line

  // ---- server-backed operations
  const run = async (label: string, fn: () => Promise<void>) => {
    setBusy(label); setErr(null);
    try { await fn(); } catch (e) { setErr(e); } finally { setBusy(null); }
  };
  const recomputeFlags = (mm: Motion) => api(`projects/${pid}/editor/flags`, { json: { qpos: toRows(mm), fps: src!.fps } }).then(setFlags).catch(() => {});
  const rangeOp = (op: "smooth" | "mirror") => run(op, async () => {
    const body: any = { qpos: toRows(m!), fps: src!.fps, start: range[0], end: range[1] };
    if (op === "smooth") body.window = smoothW;
    const r = await api(`projects/${pid}/editor/${op}`, { json: body });
    const next = toMotion(r.qpos);
    commit(next, { op, range: [...range] as [number, number], detail: op === "smooth" ? { window: smoothW } : undefined, t: Date.now() });
    recomputeFlags(next);
  });
  const refloor = () => run("refloor", async () => {
    const r = await api(`projects/${pid}/editor/refloor`, { json: { qpos: toRows(m!), fps: src!.fps } });
    const next = toMotion(r.qpos); commit(next, { op: "refloor", t: Date.now() }); recomputeFlags(next);
  });
  const ik = (body: string, target: THREE.Vector3) => run("IK", async () => {
    const q = Array.from(frameOf(m!, frame));
    const pinned = pinFeet ? ["left_ankle_roll_link", "right_ankle_roll_link"].filter((b) => b !== body) : [];
    const r = await api(`projects/${pid}/editor/ik`, { json: { qpos: q, targets: { [body]: [target.x, target.y, target.z] }, pinned } });
    const d = new Map<number, number>();
    r.qpos.forEach((v: number, i: number) => { if (i >= 7 && Math.abs(v - q[i]) > 1e-9) d.set(i, v - q[i]); });
    const next = applyDelta(m!, frame, d, blend, limits);
    commit(next, { op: "ik", frame, detail: { body, target: [target.x, target.y, target.z], error_m: r.error_m[body], blend }, t: Date.now() });
    recomputeFlags(next);
  });
  const dragStart = useRef<Motion | null>(null);   // motion before the current slider drag (undo snapshot + base)
  const setJoint = (qi: number, v: number, final: boolean) => {
    if (!m) return;
    const base = dragStart.current || m;
    if (!dragStart.current && !final) dragStart.current = m;
    const cur = frameOf(base, frame)[qi];
    const next = applyDelta(base, frame, new Map([[qi, v - cur]]), final ? blend : 0, limits);
    if (!final) { setM(next); return; }
    dragStart.current = null;
    setUndo((u) => [...u.slice(-MAX_UNDO + 1), base]); setRedo([]); setM(next); setDirty(true);
    setEdits((x) => [...x, { op: "joint", frame, detail: { qpos_index: qi, value: v, blend }, t: Date.now() }]);
    recomputeFlags(next);
  };
  const validate = () => run("validating", async () => {
    const r = await api(`projects/${pid}/editor/validate`, { json: { qpos: toRows(m!), fps: src!.fps } });
    setVal(r); setFlags(r.flags);
  });
  const save = () => run("saving", async () => {
    const r = await api(`projects/${pid}/editor/save`, { json: { qpos: toRows(m!), fps: src!.fps, video_offset_s: src!.video_offset_s, note, edits, source: motionPath } });
    await api(`projects/${pid}/editor/draft`, { method: "DELETE" });
    setDirty(false); setDraftInfo(null);
    alert(`Saved ${r.path} (version ${r.version}); also available as ${r.latest}.`);
    onSaved();
  });

  if (err && !src) return <ErrorBox error={err} />;
  if (!src || !m || !rk || !kin) return <div className="card muted"><Spinner /> loading motion and robot model…</div>;
  const q = frameOf(m, frame);
  const sliderJoint = (j: { name: string; qpos: number; range: number[] }) => (
    <div key={j.name} className="grid grid-cols-[7.5rem_minmax(0,1fr)_2.6rem] items-center gap-1 pr-1 text-[11px]">
      <span className="truncate" title={j.name}>{j.name.replace("_joint", "")}</span>
      <input type="range" className="w-full min-w-0" min={j.range[0]} max={j.range[1]} step={0.005} value={q[j.qpos]}
        onChange={(e) => setJoint(j.qpos, Number(e.target.value), false)}
        onPointerUp={(e) => setJoint(j.qpos, Number((e.target as HTMLInputElement).value), true)}
        onKeyUp={(e) => setJoint(j.qpos, Number((e.target as HTMLInputElement).value), true)} />
      <span className="text-right font-mono">{q[j.qpos].toFixed(2)}</span>
    </div>
  );

  return (
    <div className="space-y-3">
      {draftInfo && (
        <div className="flex items-center gap-3 rounded border border-amber-300 bg-amber-50 p-2 text-sm">
          Unsaved draft from {new Date(draftInfo.saved_at * 1000).toLocaleString()} ({draftInfo.edits?.length || 0} edits).
          <button className="btn-secondary" onClick={() => { const dm = toMotion(draftInfo.qpos); setUndo([m]); setM(dm); setEdits(draftInfo.edits || []); setDirty(true); setDraftInfo(null); recomputeFlags(dm); }}>Restore draft</button>
          <button className="text-xs text-slate-500 underline" onClick={() => { api(`projects/${pid}/editor/draft`, { method: "DELETE" }); setDraftInfo(null); }}>discard</button>
        </div>
      )}
      <div className="grid gap-3 xl:grid-cols-[1fr_1fr_330px]">
        <div className="card h-[460px] p-0">
          <Canvas camera={{ position: [1.9, -1.6, 1.25], fov: 40, up: [0, 0, 1] }} shadows>
            <Suspense fallback={null}>
              <Scene rk={rk} kin={kin} q={q} ghost={showGhost && orig ? frameOf(orig, frame) : null}
                skeleton={showSkel && src.overlay ? { pts: src.overlay.points[frame], names: src.overlay.names, bones: src.overlay.bones } : null}
                gizmo={gizmo} onIK={ik} />
            </Suspense>
          </Canvas>
        </div>
        <div className="card flex h-[460px] items-center justify-center bg-black p-0">
          {src.video ? <video ref={video} src={fileUrl(pid, src.video)} muted playsInline className="max-h-full max-w-full" /> : <span className="text-sm text-slate-400">no source video for this project</span>}
        </div>
        <div className="card h-[460px] space-y-2 overflow-auto">
          <div className="flex flex-wrap gap-1">
            <button className="btn-secondary" disabled={!undo.length} onClick={doUndo} title="Ctrl+Z">↶ Undo</button>
            <button className="btn-secondary" disabled={!redo.length} onClick={doRedo} title="Ctrl+Shift+Z">↷ Redo</button>
            <span className="self-center text-xs text-slate-500">{edits.length} edits{dirty ? " · unsaved" : ""}{lastAuto ? ` · draft ${new Date(lastAuto * 1000).toLocaleTimeString()}` : ""}</span>
          </div>
          <Num label="Blend edits over ± frames" value={blend} min={0} max={100} onChange={(v) => setBlend(Math.max(0, Math.round(v || 0)))} hint="cosine falloff around the edited keyframe" />
          <div>
            <span className="label">IK gizmo (drag the yellow handle)</span>
            <select className="input" value={gizmo || ""} onChange={(e) => setGizmo(e.target.value || null)}>
              <option value="">off</option>
              {rk.robot.gizmo_bodies.map((b) => <option key={b} value={b}>{b.replace("_link", "")}</option>)}
            </select>
            <Toggle label="Pin the other foot / feet" checked={pinFeet} onChange={setPinFeet} />
          </div>
          <div className="flex flex-wrap gap-3"><Toggle label="Original (ghost)" checked={showGhost} onChange={setShowGhost} /><Toggle label="Video skeleton" checked={showSkel} onChange={setShowSkel} /></div>
          <Collapsible title={`Joints at frame ${frame}`} open>
            <div className="space-y-0.5">{rk.robot.joints.map(sliderJoint)}</div>
          </Collapsible>
        </div>
      </div>

      <Timeline frames={src.frames} fps={src.fps} frame={frame} setFrame={setFrame} flags={flags} edits={edits} range={range} />
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <button className="btn-secondary w-20 justify-center" onClick={() => setPlaying(!playing)}>{playing ? "❚❚ Pause" : "▶ Play"}</button>
        <select className="input w-20" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>{[0.25, 0.5, 1, 2].map((s) => <option key={s} value={s}>{s}×</option>)}</select>
        <span className="font-mono text-xs">frame {frame} / {src.frames - 1} · {(frame / src.fps).toFixed(2)} s</span>
        <span className="mx-2 h-5 border-l" />
        <span className="text-xs">range</span>
        <input type="number" className="input w-20" value={range[0]} onChange={(e) => setRange([Number(e.target.value), range[1]])} />
        <input type="number" className="input w-20" value={range[1]} onChange={(e) => setRange([range[0], Number(e.target.value)])} />
        <button className="text-xs text-indigo-600" onClick={() => setRange([frame, Math.max(frame, range[1])])}>start = here</button>
        <button className="text-xs text-indigo-600" onClick={() => setRange([Math.min(frame, range[0]), frame])}>end = here</button>
        <button className="text-xs text-indigo-600" onClick={() => setRange([0, src.frames - 1])}>all</button>
        <span className="mx-2 h-5 border-l" />
        <input type="number" className="input w-16" value={smoothW} min={3} step={2} onChange={(e) => setSmoothW(Number(e.target.value))} title="smoothing window (frames, odd)" />
        <button className="btn-secondary" disabled={!!busy} onClick={() => rangeOp("smooth")}>Smooth range</button>
        <button className="btn-secondary" disabled={!!busy} onClick={() => rangeOp("mirror")}>Mirror L↔R</button>
        <button className="btn-secondary" disabled={!!busy} onClick={refloor}>Put on floor</button>
        {busy && <span className="text-xs text-slate-500"><Spinner /> {busy}…</span>}
      </div>
      {err != null && <ErrorBox error={err} onClose={() => setErr(null)} />}
      <div className="card space-y-2">
        <div className="flex flex-wrap items-end gap-2">
          <button className="btn-secondary" disabled={!!busy} onClick={validate}>Validate (balance, open-loop, flags)</button>
          <label className="flex-1"><span className="label">Note for this version</span><input className="input" value={note} onChange={(e) => setNote(e.target.value)} placeholder="e.g. fixed arm crossing 3.2–4.0 s" /></label>
          <button className="btn-primary" disabled={!!busy} onClick={save}>Save as new version</button>
        </div>
        {val && (
          <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
            <Stat label="Static balance" value={`${val.static_balance.ok}/${val.static_balance.n}`} sub="sampled poses held" />
            <Stat label="Open-loop" value={val.open_loop.survived ? "survived" : `fell ${val.open_loop.fell_at_s?.toFixed(2)} s`} sub={`of ${val.open_loop.duration_s.toFixed(1)} s (no controller)`} />
            <Stat label="Feet width" value={`${(val.feet_width.median_m * 100).toFixed(0)} cm`} sub={`max ${(val.feet_width.max_m * 100).toFixed(0)} cm`} />
            <Stat label="Flagged frames" value={Object.values<number>(val.flags.counts).reduce((a, b) => a + b, 0)} sub={Object.entries<any>(val.flags.counts).filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(", ") || "none"} />
          </div>
        )}
      </div>
    </div>
  );
}

function Timeline({ frames, fps, frame, setFrame, flags, edits, range }: { frames: number; fps: number; frame: number; setFrame: (f: number) => void; flags: any; edits: Edit[]; range: [number, number] }) {
  const ref = useRef<HTMLDivElement>(null);
  const pct = (f: number) => `${(100 * f) / Math.max(1, frames - 1)}%`;
  const seek = (e: React.MouseEvent) => {
    const r = ref.current!.getBoundingClientRect();
    setFrame(Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (frames - 1)));
  };
  const kinds = Object.keys(flags?.flags || {});
  return (
    <div className="card space-y-1 py-2">
      <div ref={ref} className="relative h-6 cursor-pointer rounded bg-slate-100" onMouseDown={seek} onMouseMove={(e) => e.buttons === 1 && seek(e)}>
        <div className="absolute inset-y-0 bg-indigo-100" style={{ left: pct(range[0]), width: `calc(${pct(range[1])} - ${pct(range[0])})` }} />
        {edits.filter((e) => e.frame != null).map((e, i) => <div key={i} className="absolute top-0 h-2 w-0.5 bg-indigo-600" style={{ left: pct(e.frame!) }} title={`${e.op} @ ${e.frame}`} />)}
        {Array.from({ length: Math.floor((frames - 1) / fps) + 1 }, (_, s) => <div key={s} className="absolute bottom-0 h-1.5 w-px bg-slate-400" style={{ left: pct(s * fps) }} />)}
        <div className="absolute inset-y-0 w-0.5 bg-rose-600" style={{ left: pct(frame) }} />
      </div>
      {kinds.map((k) => (
        <div key={k} className="flex items-center gap-2">
          <span className="w-24 text-[10px] text-slate-500">{k.replace(/_/g, " ")} ({flags.counts[k]})</span>
          <div className="relative h-2 flex-1 rounded bg-slate-50">
            {flags.flags[k].map(([a, b]: number[], i: number) => (
              <div key={i} className="absolute inset-y-0 cursor-pointer rounded-sm" title={`${k}: frames ${a}–${b}`} onClick={() => setFrame(a)}
                style={{ left: pct(a), width: `max(2px, calc(${pct(b)} - ${pct(a)}))`, background: FLAG_COLORS[k] || "#64748b" }} />
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}

function RobotMeshes({ rk, kin, q, ghost = false }: { rk: { robot: Robot; geoms: Map<string, THREE.BufferGeometry> }; kin: Kinematics; q: ArrayLike<number>; ghost?: boolean }) {
  const groups = useRef<(THREE.Group | null)[]>([]);
  useEffect(() => {
    kin.update(q);
    kin.world.forEach((w, i) => { const g = groups.current[i]; if (g) { g.matrix.copy(w); g.matrixWorldNeedsUpdate = true; } });
  });
  const mats = useMemo(() => new Map<string, THREE.Material>(), []);
  const mat = (rgba: number[]) => {
    const k = ghost ? "ghost" : rgba.join(",");
    if (!mats.has(k)) mats.set(k, ghost ? new THREE.MeshStandardMaterial({ color: "#60a5fa", transparent: true, opacity: 0.25, depthWrite: false })
      : new THREE.MeshStandardMaterial({ color: new THREE.Color(rgba[0], rgba[1], rgba[2]), roughness: 0.6, metalness: 0.1 }));
    return mats.get(k)!;
  };
  return (
    <>
      {rk.robot.bodies.map((b, i) => (
        <group key={b.id} ref={(el) => { groups.current[i] = el; }} matrixAutoUpdate={false}>
          {b.geoms.map((g, j) => (
            <mesh key={j} geometry={rk.geoms.get(g.mesh)} material={mat(g.rgba)} position={g.pos as any} quaternion={mjQuat(g.quat)} castShadow={!ghost} />
          ))}
        </group>
      ))}
    </>
  );
}

function Scene({ rk, kin, q, ghost, skeleton, gizmo, onIK }: {
  rk: { robot: Robot; geoms: Map<string, THREE.BufferGeometry> }; kin: Kinematics; q: ArrayLike<number>; ghost: ArrayLike<number> | null;
  skeleton: { pts: number[][]; names: string[]; bones: string[][] } | null; gizmo: string | null; onIK: (body: string, p: THREE.Vector3) => void;
}) {
  const ghostKin = useMemo(() => new Kinematics(rk.robot), [rk]);
  const target = useRef<THREE.Mesh>(null!);
  const [tObj, setTObj] = useState<THREE.Mesh | null>(null);
  kin.update(q);
  const gpos = gizmo ? kin.pos(gizmo) : null;
  const root = kin.pos("pelvis");
  useEffect(() => { if (target.current && gpos) target.current.position.copy(gpos); });
  const idx = skeleton ? new Map(skeleton.names.map((n, i) => [n, i])) : null;
  return (
    <>
      <ambientLight intensity={0.6} />
      <directionalLight position={[3, -3, 5]} intensity={1.2} castShadow />
      <Grid args={[20, 20]} rotation={[Math.PI / 2, 0, 0]} cellColor="#cbd5e1" sectionColor="#94a3b8" infiniteGrid fadeDistance={25} position={[0, 0, 0]} />
      <RobotMeshes rk={rk} kin={kin} q={q} />
      {ghost && <RobotMeshes rk={rk} kin={ghostKin} q={ghost} ghost />}
      {skeleton && idx && skeleton.bones.map(([a, b], i) => {
        const pa = skeleton.pts[idx.get(a)!], pb = skeleton.pts[idx.get(b)!];
        return pa && pb ? <Line key={i} points={[pa as any, pb as any]} color="#10b981" lineWidth={2} /> : null;
      })}
      {gizmo && gpos && (
        <>
          <mesh ref={(el) => { target.current = el!; if (el && el !== tObj) setTObj(el); }} position={gpos}>
            <sphereGeometry args={[0.035, 16, 16]} /><meshBasicMaterial color="#facc15" />
          </mesh>
          {tObj && <TransformControls object={tObj} mode="translate" size={0.6} onMouseUp={() => onIK(gizmo, tObj.position.clone())} />}
        </>
      )}
      <OrbitControls makeDefault target={[root.x, root.y, 0.75]} />
    </>
  );
}
