import { useEffect, useState } from "react";
import { api } from "../api";
import { HardwarePanel } from "../components/Hardware";
import { Badge, ErrorBox } from "../components/ui";

export default function System() {
  const [s, setS] = useState<any>(null);
  const [cal, setCal] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  useEffect(() => {
    const load = () => { api("system").then(setS).catch(setErr); api("calibration").then(setCal).catch(() => {}); };
    load();
    const t = setInterval(load, 10000);
    return () => clearInterval(t);
  }, []);
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold">System</h1>
      {err != null && <ErrorBox error={err} />}
      <HardwarePanel g={s} />
      <div className="card">
        <h3 className="mb-2 font-medium">Workers</h3>
        {s?.workers_error && <ErrorBox error={s.workers_error} />}
        <table className="w-full text-sm">
          <thead className="text-left text-xs uppercase text-slate-500"><tr><th>Name</th><th>Queues</th><th>State</th><th>Last heartbeat</th></tr></thead>
          <tbody>{(s?.workers || []).map((w: any) => (
            <tr key={w.name} className="border-t"><td className="py-1 font-mono text-xs">{w.name}</td><td>{w.queues.join(", ")}</td>
              <td><Badge status={w.state === "busy" ? "running" : "done"}>{w.state}</Badge></td><td className="text-slate-500">{w.last_heartbeat}</td></tr>
          ))}</tbody>
        </table>
        {s && (s.workers || []).length === 0 && <div className="muted">no workers connected</div>}
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div className="card text-sm">
          <h3 className="mb-2 font-medium">Storage & limits</h3>
          <div>Max upload: {s?.limits?.max_upload_mb} MB (chunks of {s?.limits?.upload_chunk_mb} MB)</div>
          <div>S3 copy of results: {s?.s3?.enabled ? `on (${s.s3.bucket})` : "off"}</div>
        </div>
        <div className="card text-sm">
          <h3 className="mb-2 font-medium">Calibration (estimator)</h3>
          {["mjlab", "sb3"].map((b) => (
            <div key={b}>{b}: {cal?.[b] ? <span className="text-slate-600">{cal[b].device || "cpu"}, {new Date((cal[b].ts || 0) * 1000).toLocaleString()}</span> : <span className="text-slate-400">not calibrated (Train step → Calibrate)</span>}</div>
          ))}
        </div>
      </div>
    </div>
  );
}
