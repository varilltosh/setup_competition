// Live view of one job: status, progress/stage, ETA, log tail (WebSocket, polling fallback), error + traceback, cancel.
import { useEffect, useRef, useState } from "react";
import { api, fmtDur, Job, openSocket } from "../api";
import { Badge, ErrorBox, Progress } from "./ui";

export function useJob(jobId: string | null | undefined, onMetric?: (m: any) => void) {
  const [job, setJob] = useState<Job | null>(null);
  const [lines, setLines] = useState<string[]>([]);
  const [live, setLive] = useState(false);
  const metricRef = useRef(onMetric);
  metricRef.current = onMetric;
  useEffect(() => {
    if (!jobId) return;
    setLines([]); setJob(null);
    let stop = false;
    const refresh = () => api<Job>(`jobs/${jobId}`).then((j) => !stop && setJob(j)).catch(() => {});
    refresh();
    const close = openSocket(`/api/jobs/${jobId}/ws`, (m) => {
      if (m.type === "snapshot") { setJob(m.job); setLines(m.lines || []); }
      else if (m.type === "log") setLines((l) => (l.length > 3000 ? l.slice(-2000) : l).concat(m.line));
      else if (m.type === "progress") setJob((j) => (j ? { ...j, progress: m.progress, stage: m.stage ?? j.stage } : j));
      else if (m.type === "metric") metricRef.current?.(m.values);
      else if (m.type === "status") refresh();
    }, setLive);
    const t = setInterval(() => { if (!stop) refresh(); }, 15000);
    return () => { stop = true; close(); clearInterval(t); };
  }, [jobId]);
  return { job, lines, live, setJob };
}

export function JobPanel({ jobId, title, onDone, showLog = true }: { jobId: string; title?: string; onDone?: (j: Job) => void; showLog?: boolean }) {
  const { job, lines, live } = useJob(jobId);
  const [showAll, setShowAll] = useState(false);
  const logRef = useRef<HTMLPreElement>(null);
  const doneRef = useRef<string | null>(null);
  useEffect(() => {
    if (job && ["done", "failed", "cancelled", "interrupted"].includes(job.status) && doneRef.current !== job.status) {
      doneRef.current = job.status;
      onDone?.(job);
    }
  }, [job?.status]);  // eslint-disable-line
  useEffect(() => { const el = logRef.current; if (el) el.scrollTop = el.scrollHeight; }, [lines.length]);
  if (!job) return <div className="card muted">loading job…</div>;
  const elapsed = (job.finished || Date.now() / 1000) - (job.started || job.created);
  const p = job.progress ?? 0;
  const eta = job.status === "running" && p > 1 && job.started ? (elapsed * (100 - p)) / p : null;
  const active = job.status === "queued" || job.status === "running";
  return (
    <div className="card space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="font-medium">{title || job.kind}</span>
          <Badge status={job.status} />
          <span className="text-xs text-slate-400">job {job.id}{live ? " · live" : ""}</span>
        </div>
        {active && (
          <button className="btn-secondary" onClick={() => api(`jobs/${job.id}/cancel`, { method: "POST" })}>
            {job.kind === "train" ? "Stop (keeps checkpoints)" : "Cancel"}
          </button>
        )}
      </div>
      {active && (
        <div>
          <Progress value={job.status === "queued" ? 0 : p} />
          <div className="mt-1 flex justify-between text-xs text-slate-500">
            <span>{job.status === "queued" ? "waiting for a worker…" : `${p.toFixed(1)}% · ${job.stage || ""}`}</span>
            <span>elapsed {fmtDur(elapsed)}{eta != null && ` · ETA ${fmtDur(eta)}`}</span>
          </div>
        </div>
      )}
      {!active && <div className="text-xs text-slate-500">took {fmtDur(elapsed)}{job.attempts ? ` · attempts ${job.attempts}` : ""}</div>}
      {(job.status === "failed" || job.status === "interrupted") && <ErrorBox error={job.error || job.status} traceback={job.traceback} />}
      {showLog && lines.length > 0 && (
        <div>
          <pre ref={logRef} className={`overflow-auto whitespace-pre-wrap rounded bg-slate-900 p-2 font-mono text-[11px] leading-4 text-slate-100 ${showAll ? "max-h-[32rem]" : "max-h-40"}`}>
            {lines.slice(showAll ? -3000 : -60).join("\n")}
          </pre>
          <div className="mt-1 flex gap-3 text-xs">
            <button className="text-indigo-600" onClick={() => setShowAll(!showAll)}>{showAll ? "less" : "more"}</button>
            <a className="text-indigo-600" href={`/api/jobs/${job.id}/log?tail=100000`} target="_blank" rel="noreferrer">full log</a>
          </div>
        </div>
      )}
    </div>
  );
}
