// Project stepper: Extract -> Correct -> Train -> Evaluate. Each step works on its own (upload instead of the previous step).
import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, openSocket } from "../api";
import { Badge, ErrorBox } from "../components/ui";
import ExtractStep from "../steps/ExtractStep";
import CorrectStep from "../steps/CorrectStep";
import TrainStep from "../steps/TrainStep";
import EvalStep from "../steps/EvalStep";

const STEPS = [
  { id: "extract", label: "1 · Extract", desc: "video → reference motion" },
  { id: "correct", label: "2 · Correct", desc: "fix poses in 3D" },
  { id: "train", label: "3 · Train", desc: "RL policy → ONNX" },
  { id: "evaluate", label: "4 · Evaluate", desc: "simulation scores" },
];

export type StepProps = { pid: string; st: any; reload: () => void };

export default function Project() {
  const { pid = "", step } = useParams();
  const nav = useNavigate();
  const [st, setSt] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const reload = useCallback(() => api(`projects/${pid}`).then(setSt).catch(setErr), [pid]);
  useEffect(() => {
    reload();
    return openSocket("/api/events/ws", (m) => { if (m.project_id === pid) reload(); });
  }, [pid, reload]);
  useEffect(() => { if (!step) nav(`/projects/${pid}/extract`, { replace: true }); }, [step]);  // eslint-disable-line
  if (err) return <ErrorBox error={err} />;
  if (!st) return <div className="muted">loading…</div>;
  const cur = step || "extract";
  return (
    <div className="space-y-4">
      <div className="flex items-baseline gap-3">
        <Link to="/" className="text-sm text-indigo-600">← Projects</Link>
        <h1 className="text-xl font-semibold">{st.project.name}</h1>
        <span className="font-mono text-xs text-slate-400">{pid}</span>
      </div>
      <nav className="grid grid-cols-4 gap-2">
        {STEPS.map((s) => (
          <Link key={s.id} to={`/projects/${pid}/${s.id}`}
            className={`rounded-lg border p-3 ${cur === s.id ? "border-indigo-500 bg-indigo-50" : "border-slate-200 bg-white hover:bg-slate-50"}`}>
            <div className="flex items-center justify-between"><span className="font-medium">{s.label}</span><Badge status={st.steps[s.id]} /></div>
            <div className="text-xs text-slate-500">{s.desc}</div>
          </Link>
        ))}
      </nav>
      {cur === "extract" && <ExtractStep pid={pid} st={st} reload={reload} />}
      {cur === "correct" && <CorrectStep pid={pid} st={st} reload={reload} />}
      {cur === "train" && <TrainStep pid={pid} st={st} reload={reload} />}
      {cur === "evaluate" && <EvalStep pid={pid} st={st} reload={reload} />}
    </div>
  );
}
