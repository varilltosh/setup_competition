import { useEffect, useState } from "react";
import { fileUrl, fmtBytes, fmtTime } from "../api";
import Editor from "../editor/Editor";
import { UploadBox } from "../components/ui";
import type { StepProps } from "../pages/Project";

export function MotionTable({ pid, motions }: { pid: string; motions: any[] }) {
  if (!motions.length) return <p className="muted">No motion files yet: run step 1 or upload one.</p>;
  return (
    <table className="w-full text-sm">
      <thead className="text-left text-xs uppercase text-slate-500"><tr><th>File</th><th>Kind</th><th>Frames</th><th>Duration</th><th>Size</th><th>Modified</th><th /></tr></thead>
      <tbody>{motions.map((m) => (
        <tr key={m.path} className="border-t">
          <td className="py-1 font-mono text-xs">{m.path}</td>
          <td>{m.kind === "invalid" ? <span className="text-rose-700" title={m.error}>invalid</span> : m.kind}</td>
          <td>{m.frames ?? "–"}</td><td>{m.duration_s != null ? `${m.duration_s.toFixed(1)} s` : "–"}</td>
          <td>{fmtBytes(m.size)}</td><td className="text-slate-500">{fmtTime(m.mtime)}</td>
          <td><a className="text-xs text-indigo-600" href={fileUrl(pid, m.path, true)}>download</a></td>
        </tr>
      ))}</tbody>
    </table>
  );
}

export default function CorrectStep({ pid, st, reload }: StepProps) {
  const motions = st.motions.filter((m: any) => m.kind === "motion");
  const [sel, setSel] = useState("");
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!sel && motions.length) {
      const pref = motions.find((m: any) => m.path === "motions/motion_corrected.npz") || motions.find((m: any) => m.path === "motions/motion_raw.npz") || motions[0];
      setSel(pref.path);
    }
  }, [st.motions]);  // eslint-disable-line
  return (
    <div className="space-y-4">
      <div className="card flex flex-wrap items-end gap-2">
        <label className="block flex-1"><span className="label">Motion to edit</span>
          <select className="input" value={sel} onChange={(e) => { setSel(e.target.value); setOpen(false); }}>
            {motions.length === 0 && <option value="">no motion yet: run step 1 or upload one below</option>}
            {motions.map((m: any) => <option key={m.path} value={m.path}>{m.path} ({m.frames} frames)</option>)}
          </select></label>
        <button className="btn-primary" disabled={!sel} onClick={() => setOpen(true)}>{open ? "Editing" : "Open editor"}</button>
      </div>
      {open && sel && <Editor key={sel} pid={pid} motionPath={sel} onSaved={reload} />}
      <div className="card space-y-2">
        <h2 className="h2">Motion files</h2>
        <p className="muted">Corrected versions are saved as motions/motion_corrected_vN.npz (the newest is also motion_corrected.npz). Training can use any valid motion file.</p>
        <MotionTable pid={pid} motions={st.motions} />
      </div>
      <div className="card space-y-2">
        <h2 className="h2">Upload a motion</h2>
        <p className="muted">Training-schema npz: qpos (T,36) [xyz, quat wxyz, 29 joints], qvel (T,35), fps. It is validated on upload.</p>
        <UploadBox pid={pid} kind="motion" accept=".npz" label="Upload motion npz" onDone={reload} />
      </div>
    </div>
  );
}
