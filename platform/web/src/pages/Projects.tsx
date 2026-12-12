import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, fmtTime, openSocket } from "../api";
import { Badge, ErrorBox } from "../components/ui";

const STEPS = ["extract", "correct", "train", "evaluate"];

export default function Projects() {
  const [list, setList] = useState<any[] | null>(null);
  const [name, setName] = useState("");
  const [err, setErr] = useState<unknown>(null);
  const nav = useNavigate();
  const load = () => api("projects").then(setList).catch(setErr);
  useEffect(() => { load(); return openSocket("/api/events/ws", () => load()); }, []);
  const create = async () => {
    try { const p = await api("projects", { json: { name: name || "untitled" } }); nav(`/projects/${p.id}/extract`); }
    catch (e) { setErr(e); }
  };
  return (
    <div className="space-y-4">
      <div className="flex items-end gap-2">
        <div className="flex-1"><h1 className="text-xl font-semibold">Projects</h1>
          <p className="muted">One project = one dance: video → reference motion → corrected motion → policies → evaluations. Every step can also start from an uploaded file.</p></div>
        <input className="input w-64" placeholder="new project name" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && create()} />
        <button className="btn-primary" onClick={create}>New project</button>
      </div>
      {err != null && <ErrorBox error={err} onClose={() => setErr(null)} />}
      {list === null ? <div className="muted">loading…</div> : list.length === 0 ? <div className="card muted">No projects yet.</div> : (
        <div className="card overflow-x-auto p-0">
          <table className="w-full text-sm">
            <thead className="bg-slate-50 text-left text-xs uppercase text-slate-500"><tr><th className="p-2">Name</th>{STEPS.map((s) => <th key={s} className="p-2">{s}</th>)}<th className="p-2">Created</th><th /></tr></thead>
            <tbody>
              {list.map((p) => (
                <tr key={p.id} className="border-t hover:bg-slate-50">
                  <td className="p-2"><Link className="font-medium text-indigo-700" to={`/projects/${p.id}`}>{p.name}</Link></td>
                  {STEPS.map((s) => <td key={s} className="p-2"><Link to={`/projects/${p.id}/${s}`}><Badge status={p.steps[s]} /></Link></td>)}
                  <td className="p-2 text-slate-500">{fmtTime(p.created)}</td>
                  <td className="p-2 text-right">
                    <button className="text-xs text-rose-600" onClick={async () => {
                      if (!confirm(`Delete project "${p.name}" and all its files?`)) return;
                      try { await api(`projects/${p.id}`, { method: "DELETE" }); load(); } catch (e) { setErr(e); }
                    }}>delete</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
