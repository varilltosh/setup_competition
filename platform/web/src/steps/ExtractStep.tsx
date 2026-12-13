import { useEffect, useRef, useState } from "react";
import { api, fileUrl } from "../api";
import { JobPanel } from "../components/JobPanel";
import { Collapsible, ErrorBox, Num, Stat, UploadBox } from "../components/ui";
import type { StepProps } from "../pages/Project";

export default function ExtractStep({ pid, st, reload }: StepProps) {
  const [opts, setOpts] = useState<any>(null);
  const [p, setP] = useState({ start_s: 0, end_s: NaN, fps: 50, stance_scale: 1.0, backend: "mediapipe", moving_cam: false, f_mm: NaN });
  const [err, setErr] = useState<unknown>(null);
  const [quality, setQuality] = useState<any>(null);
  const vid = useRef<HTMLVideoElement>(null);
  const [dur, setDur] = useState<number | null>(null);
  useEffect(() => { api("options").then(setOpts).catch(() => {}); }, []);
  const job = st.jobs.find((j: any) => j.kind === "extract" || j.kind === "retarget");
  useEffect(() => {
    if (st.files.quality) api(`projects/${pid}/json/motions/quality.json`).then(setQuality).catch(() => setQuality(null));
  }, [st.files.quality, job?.status]);  // eslint-disable-line
  const run = async () => {
    setErr(null);
    try {
      await api(`projects/${pid}/extract`, { json: { ...p, start_s: p.start_s || null, end_s: isFinite(p.end_s) ? p.end_s : null, f_mm: isFinite(p.f_mm) ? p.f_mm : null } });
      reload();
    } catch (e) { setErr(e); }
  };
  const busy = job && (job.status === "queued" || job.status === "running");
  const backends = opts?.backends || { mediapipe: { available: true, label: "MediaPipe" } };
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div className="space-y-4">
        <div className="card space-y-3">
          <h2 className="h2">Dance video</h2>
          {st.files.video ? (
            <video ref={vid} src={fileUrl(pid, st.files.video)} controls className="w-full rounded bg-black"
              onLoadedMetadata={(e) => setDur((e.target as HTMLVideoElement).duration)} />
          ) : <p className="muted">Upload the dance video (mp4/mov/webm/mkv). Large files are uploaded in resumable chunks.</p>}
          <UploadBox pid={pid} kind="video" accept=".mp4,.mov,.webm,.mkv,.avi,.m4v" label={st.files.video ? "Replace video" : "Upload video"} onDone={reload} />
        </div>
        {st.files.video && (
          <div className="card space-y-3">
            <h2 className="h2">Extract settings</h2>
            <div className="grid grid-cols-2 gap-3">
              <div><Num label="Trim start [s]" value={p.start_s} step={0.1} min={0} onChange={(v) => setP({ ...p, start_s: v })} />
                <button className="text-xs text-indigo-600" onClick={() => vid.current && setP({ ...p, start_s: +vid.current.currentTime.toFixed(2) })}>use current video time</button></div>
              <div><Num label={`Trim end [s]${dur ? ` (video ${dur.toFixed(1)} s)` : ""}`} value={isFinite(p.end_s) ? p.end_s : undefined} step={0.1} onChange={(v) => setP({ ...p, end_s: v })} />
                <button className="text-xs text-indigo-600" onClick={() => vid.current && setP({ ...p, end_s: +vid.current.currentTime.toFixed(2) })}>use current video time</button></div>
              <Num label="Frame rate [fps]" value={p.fps} min={10} max={120} onChange={(v) => setP({ ...p, fps: v })} hint="motion & normalised video (50 = training rate)" />
              {p.backend === "gvhmr_gmr" ? <div /> :
                <Num label="Stance scale" value={p.stance_scale} step={0.05} min={0.3} max={1.5} onChange={(v) => setP({ ...p, stance_scale: v })} hint="<1 narrows the feet (as motions.py --stance-scale)" />}
              <label className="col-span-2 block"><span className="label">Pose backend</span>
                <select className="input" value={p.backend} onChange={(e) => setP({ ...p, backend: e.target.value })}>
                  {Object.entries<any>(backends).map(([k, b]) => <option key={k} value={k} disabled={!b.available}>{b.label || k}{b.available ? "" : ` — unavailable: ${b.reason}`}</option>)}
                </select></label>
              {p.backend === "gvhmr_gmr" && <>
                <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={p.moving_cam} onChange={(e) => setP({ ...p, moving_cam: e.target.checked })} />
                  Camera moves (pan/handheld)</label>
                <Num label="Focal length [mm, full-frame]" value={isFinite(p.f_mm) ? p.f_mm : undefined} min={8} max={400} onChange={(v) => setP({ ...p, f_mm: v })} hint="empty = GVHMR's estimate; phone 1x ≈ 24" />
                <p className="col-span-2 text-xs text-slate-500">GVHMR (3D human from video) + GMR (retarget to G1), the method of the original repo's reference motions. Runs on the GPU worker; a 15 s clip takes a few minutes.</p>
              </>}
            </div>
            {err != null && <ErrorBox error={err} onClose={() => setErr(null)} />}
            <button className="btn-primary" disabled={!!busy} onClick={run}>{st.files.motion_raw ? "Re-run extraction" : "Run extraction"}</button>
          </div>
        )}
        <div className="card space-y-2">
          <Collapsible title="Start from a file instead">
            <div className="space-y-3 text-sm">
              <div><div className="label">MediaPipe pose npz (poses (T,33,3), fps) → retarget only</div>
                <UploadBox pid={pid} kind="pose" accept=".npz" label="Upload pose npz" onDone={async (r) => {
                  try { await api(`projects/${pid}/retarget`, { json: { pose: r.path, stance_scale: p.stance_scale } }); reload(); } catch (e) { setErr(e); }
                }} /></div>
              <div><div className="label">Finished motion npz (qpos (T,36), qvel, fps) → skip to Correct / Train</div>
                <UploadBox pid={pid} kind="motion" accept=".npz" label="Upload motion npz" onDone={reload} /></div>
            </div>
          </Collapsible>
        </div>
      </div>
      <div className="space-y-4">
        {job && <JobPanel key={job.id} jobId={job.id} title={job.kind === "extract" ? "Extraction" : "Retarget"} onDone={reload} />}
        {quality && <QualityCard q={quality} />}
        {st.files.preview && (
          <div className="card space-y-2"><h2 className="h2">Preview: dancer | robot (open-loop kinematics)</h2>
            <video src={fileUrl(pid, st.files.preview) + `?t=${job?.finished || 0}`} controls className="w-full rounded bg-black" /></div>
        )}
        {st.files.pose_check && (
          <Collapsible title="Pose check video (MediaPipe skeleton over the dancer)" className="card">
            <video src={fileUrl(pid, st.files.pose_check) + `?t=${job?.finished || 0}`} controls className="w-full rounded bg-black" />
          </Collapsible>
        )}
        {st.files.motion_raw && (
          <div className="card flex flex-wrap gap-2 text-sm">
            <a className="btn-secondary" href={fileUrl(pid, "motions/motion_raw.npz", true)}>motion_raw.npz</a>
            {st.files.pose && <a className="btn-secondary" href={fileUrl(pid, "poses/pose.npz", true)}>pose.npz</a>}
            {st.files.quality && <a className="btn-secondary" href={fileUrl(pid, "motions/quality.json", true)}>quality.json</a>}
          </div>
        )}
      </div>
    </div>
  );
}

function QualityCard({ q }: { q: any }) {
  const sb = q.static_balance || {}, ol = q.open_loop || {}, fw = q.feet_width || {}, fl = q.flags?.counts || {};
  return (
    <div className="card space-y-2">
      <h2 className="h2">Motion quality</h2>
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        <Stat label="Frames" value={q.frames ?? q.pose?.frames ?? "–"} sub={q.fps ? `${q.fps} fps` : undefined} />
        <Stat label="Static balance" value={sb.n != null ? `${sb.ok}/${sb.n}` : "–"} sub="sampled poses held 1 s" />
        <Stat label="Open-loop" value={ol.survived ? "survived" : ol.fell_at_s != null ? `fell ${ol.fell_at_s.toFixed(2)} s` : "–"} sub="no controller (expected to fall)" />
        <Stat label="Feet width" value={fw.median_m != null ? `${(fw.median_m * 100).toFixed(0)} cm` : "–"} sub={fw.max_m != null ? `max ${(fw.max_m * 100).toFixed(0)} cm` : undefined} />
      </div>
      {Object.keys(fl).length > 0 && (
        <div className="flex flex-wrap gap-2 text-xs">
          {Object.entries<any>(fl).map(([k, v]) => <span key={k} className={`rounded px-2 py-0.5 ${v ? "bg-amber-100 text-amber-900" : "bg-emerald-50 text-emerald-800"}`}>{k.replace(/_/g, " ")}: {v} frames</span>)}
        </div>
      )}
      <p className="text-xs text-slate-500">Flagged frames can be fixed in step 2 (Correct). The robot falling open-loop is normal: the RL policy (step 3) provides the balance.</p>
    </div>
  );
}
