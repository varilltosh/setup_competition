import { Fragment, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtDur, fmtTime, Job, openSocket } from "../api";
import { JobPanel } from "../components/JobPanel";
import { Badge, ErrorBox, Progress } from "../components/ui";

const STEP_OF: Record<string, string> = { extract: "extract", retarget: "extract", train: "train", export: "train", calibrate: "train", mjlab_motion: "train", eval: "evaluate" };

export default function Jobs() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [filter, setFilter] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const load = () => api<Job[]>(`jobs?limit=300${filter ? `&status=${filter}` : ""}`).then(setJobs).catch(setErr);
  useEffect(() => { load(); const c = openSocket("/api/events/ws", () => load()); const t = setInterval(load, 10000); return () => { c(); clearInterval(t); }; }, [filter]);
  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <h1 className="flex-1 text-xl font-semibold">Jobs</h1>
        <select className="input w-48" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="">all</option><option value="queued,running">active</option><option value="failed,interrupted">failed</option><option value="done">done</option>
        </select>
      </div>
      {err != null && <ErrorBox error={err} />}
      <div className="card overflow-x-auto p-0">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left text-xs uppercase text-slate-500"><tr><th className="p-2">Job</th><th className="p-2">Kind</th><th className="p-2">Project</th><th className="p-2">Status</th><th className="p-2 w-48">Progress</th><th className="p-2">Created</th><th className="p-2">Duration</th><th /></tr></thead>
          <tbody>
            {(jobs || []).map((j) => (
              <Fragment key={j.id}>
                <tr className="cursor-pointer border-t hover:bg-slate-50" onClick={() => setOpen(open === j.id ? null : j.id)}>
                  <td className="p-2 font-mono text-xs">{j.id}</td>
                  <td className="p-2">{j.kind}{j.params?.backend ? ` (${j.params.backend})` : ""}</td>
                  <td className="p-2"><Link onClick={(e) => e.stopPropagation()} className="text-indigo-700" to={`/projects/${j.project_id}/${STEP_OF[j.kind] || ""}`}>{j.project_name || j.project_id}</Link></td>
                  <td className="p-2"><Badge status={j.status} /></td>
                  <td className="p-2">{j.status === "running" ? <div><Progress value={j.progress} /><div className="text-[11px] text-slate-500">{(j.progress ?? 0).toFixed(0)}% {j.stage}</div></div> : j.error ? <span className="text-xs text-rose-700">{j.error.slice(0, 80)}</span> : null}</td>
                  <td className="p-2 text-slate-500">{fmtTime(j.created)}</td>
                  <td className="p-2 text-slate-500">{j.started ? fmtDur((j.finished || Date.now() / 1000) - j.started) : "–"}</td>
                  <td className="p-2 text-right">{(j.status === "queued" || j.status === "running") && <button className="text-xs text-rose-600" onClick={(e) => { e.stopPropagation(); api(`jobs/${j.id}/cancel`, { method: "POST" }).then(load); }}>cancel</button>}</td>
                </tr>
                {open === j.id && <tr><td colSpan={8} className="bg-slate-50 p-2"><JobPanel jobId={j.id} /></td></tr>}
              </Fragment>
            ))}
          </tbody>
        </table>
        {jobs && jobs.length === 0 && <div className="p-4 muted">No jobs.</div>}
      </div>
    </div>
  );
}
