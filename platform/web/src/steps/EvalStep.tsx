// Pipeline 4: choose / upload a policy, conditions (frozen dr_v1, dr_v2, latency sweep, custom stress domains),
// episodes + seeds, score weights, baseline champion gate; results with sub-scores, report.md, videos, downloads.
import { useEffect, useState } from "react";
import { api, fileUrl } from "../api";
import { JobPanel } from "../components/JobPanel";
import { Badge, Collapsible, ErrorBox, Num, Toggle, UploadBox } from "../components/ui";
import type { StepProps } from "../pages/Project";

const CUSTOM_EXAMPLE = `{
  "slippery_floor": {"friction": [0.2, 0.4]},
  "heavy_push": {"push": {"vel": 0.8, "interval": [1.5, 3.0]}},
  "slope_5deg": {"slope_deg": [3, 5]},
  "weak_motors": {"motor_strength": [0.7, 0.85], "latency_steps": [0, 2]}
}`;

export default function EvalStep({ pid, st, reload }: StepProps) {
  const [opts, setOpts] = useState<any>(null);
  const [policy, setPolicy] = useState("");
  const [motion, setMotion] = useState("");
  const [conds, setConds] = useState<string[]>(["nominal", "dr_v1"]);
  const [sweep, setSweep] = useState(false);
  const [custom, setCustom] = useState("");
  const [episodes, setEpisodes] = useState(20);
  const [seed, setSeed] = useState(1000);
  const [w, setW] = useState({ accuracy: 0.4, continuity: 0.3, balance: 0.3 });
  const [baseline, setBaseline] = useState("");
  const [videos, setVideos] = useState(false);   // metrics only unless asked
  const [mode, setMode] = useState<"stress" | "standard">("stress");
  const [err, setErr] = useState<unknown>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [pjName, setPjName] = useState("uploaded");
  useEffect(() => { api("options").then(setOpts).catch(setErr); }, []);
  useEffect(() => { if (!policy && st.policies.length) setPolicy(st.policies[0].path); }, [st.policies]);  // eslint-disable-line
  const motions = st.motions.filter((m: any) => m.kind === "motion");
  const reports = st.evals.filter((e: any) => e.report);
  const run = async () => {
    setErr(null);
    let customObj = {};
    if (custom.trim()) {
      try { customObj = JSON.parse(custom); } catch (e: any) { setErr(new Error(`custom domains: invalid JSON (${e.message})`)); return; }
    }
    try {
      const j = await api(`projects/${pid}/eval`, { json: {
        policy, motion: motion || null, mode, conditions: conds, custom: customObj, latency_sweep_ms: sweep ? [0, 20, 40, 60] : [],
        episodes, seed, weights: w, baseline: baseline || null, videos } });
      setSel(j.params.eval_id); reload();
    } catch (e) { setErr(e); }
  };
  const dr = opts?.dr_sets || {};
  const cur = st.evals.find((e: any) => e.eval_id === (sel || st.evals[0]?.eval_id));
  return (
    <div className="space-y-4">
      <div className="grid gap-4 xl:grid-cols-2">
        <div className="card space-y-3">
          <h2 className="h2">Evaluate a policy</h2>
          <label className="block"><span className="label">Policy</span>
            <select className="input" value={policy} onChange={(e) => setPolicy(e.target.value)}>
              {st.policies.length === 0 && <option value="">no policy yet (train one or upload)</option>}
              {st.policies.map((p: any) => <option key={p.path} value={p.path}>{p.source === "baseline" ? "baseline · " : ""}{p.path} ({p.type || "?"})</option>)}
            </select></label>
          <label className="block"><span className="label">Reference motion (default: the one in policy.json)</span>
            <select className="input" value={motion} onChange={(e) => setMotion(e.target.value)}>
              <option value="">policy default</option>
              {motions.map((m: any) => <option key={m.path} value={m.path}>{m.path}</option>)}
            </select></label>
          <div className="flex gap-4 text-sm">
            <label><input type="radio" checked={mode === "stress"} onChange={() => setMode("stress")} /> Stress evaluation (metrics, sub-scores, champion gate)</label>
            <label><input type="radio" checked={mode === "standard"} onChange={() => setMode("standard")} /> Original evaluate.py (dr_v1 headline)</label>
          </div>
          {mode === "stress" && <>
            <div>
              <span className="label">Conditions</span>
              <div className="grid grid-cols-2 gap-1">
                {Object.keys(dr).map((k) => (
                  <Toggle key={k} label={<span>{k}{k === "dr_v1" && <span className="ml-1 text-xs text-slate-400">(frozen, comparable with the research runs)</span>}</span>}
                    checked={conds.includes(k)} onChange={(v) => setConds(v ? [...conds, k] : conds.filter((c) => c !== k))} />
                ))}
                <Toggle label="Latency sweep 0/20/40/60 ms" checked={sweep} onChange={setSweep} />
              </div>
            </div>
            <Collapsible title="Custom stress domains (random-domain mode)">
              <textarea className="input h-32 font-mono text-xs" placeholder={CUSTOM_EXAMPLE} value={custom} onChange={(e) => setCustom(e.target.value)} />
              <p className="text-xs text-slate-500">JSON {"{name: spec}"}; any key of dr_v2 can be used (friction, mass_scale, torso_com, kp_scale, kd_scale, motor_strength, joint_offset, obs_noise (scale), latency_steps (5 ms physics steps), push {"{"}vel, interval{"}"}, slope_deg). Unspecified keys are nominal.</p>
              <button className="text-xs text-indigo-600" onClick={() => setCustom(CUSTOM_EXAMPLE)}>insert example</button>
            </Collapsible>
          </>}
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Num label="Episodes / condition" value={episodes} min={1} onChange={setEpisodes} />
            <Num label="Base seed" value={seed} onChange={setSeed} hint="episode i uses seed + i (fixed)" />
            {mode === "stress" && <div className="col-span-2 flex items-end"><Toggle label="Also render example videos (best / median / worst; slow, optional)" checked={videos} onChange={setVideos} /></div>}
          </div>
          {mode === "stress" && <Collapsible title="Score weights & champion gate">
            <div className="grid grid-cols-3 gap-3">
              <Num label="Accuracy" value={w.accuracy} step={0.05} onChange={(v) => setW({ ...w, accuracy: v })} />
              <Num label="Continuity" value={w.continuity} step={0.05} onChange={(v) => setW({ ...w, continuity: v })} />
              <Num label="Balance" value={w.balance} step={0.05} onChange={(v) => setW({ ...w, balance: v })} />
            </div>
            <label className="mt-2 block"><span className="label">Baseline for the champion gate</span>
              <select className="input" value={baseline} onChange={(e) => setBaseline(e.target.value)}>
                <option value="">none</option>
                {reports.map((e: any) => <option key={e.eval_id} value={`eval/${e.eval_id}/report.json`}>eval {e.eval_id} · {e.report.policy.split("/").slice(-2).join("/")} · {e.report.overall_score.toFixed(1)}</option>)}
              </select></label>
            <p className="text-xs text-slate-500">Gate passes if the candidate's dr_v1 overall ≥ baseline and its dr_v1 fall rate is not worse by more than 2 points (same motion required).</p>
          </Collapsible>}
          {err != null && <ErrorBox error={err} onClose={() => setErr(null)} />}
          <button className="btn-primary" disabled={!policy || (mode === "stress" && conds.length === 0 && !sweep && !custom.trim())} onClick={run}>Run evaluation</button>
        </div>
        <div className="card space-y-3">
          <h2 className="h2">Upload a policy</h2>
          <p className="muted">ONNX policy + its policy.json (type mjlab_onnx or sb3_onnx, as written by the exporters). Upload both under the same name.</p>
          <label className="block"><span className="label">Name</span><input className="input" value={pjName} onChange={(e) => setPjName(e.target.value)} /></label>
          <UploadBox pid={pid} kind="policy_onnx" accept=".onnx" name={pjName} label="policy.onnx" onDone={reload} />
          <UploadBox pid={pid} kind="policy_json" accept=".json" name={pjName} label="policy.json" onDone={(r) => { if (r.warnings?.length) setErr(new Error(r.warnings.join("; "))); reload(); }} />
          <div className="mt-2">
            <h3 className="mb-1 text-sm font-medium">Evaluations</h3>
            {st.evals.length === 0 && <p className="muted">none yet</p>}
            <ul className="space-y-1">{st.evals.map((e: any) => (
              <li key={e.eval_id}><button onClick={() => setSel(e.eval_id)} className={`flex w-full items-center justify-between rounded px-2 py-1 text-left text-sm ${cur?.eval_id === e.eval_id ? "bg-indigo-50" : "hover:bg-slate-50"}`}>
                <span><span className="font-mono text-xs">{e.eval_id}</span> <span className="text-xs text-slate-500">{(e.request?.policy || e.report?.policy || "").split("/").slice(-2).join("/")}</span></span>
                <span className="flex items-center gap-2">{e.report && <b>{e.report.overall_score.toFixed(1)}</b>}{e.report?.gate != null && <Badge status={e.report.gate ? "done" : "failed"}>{e.report.gate ? "champion" : "gate ✕"}</Badge>}{e.job && <Badge status={e.job.status} />}</span>
              </button></li>
            ))}</ul>
          </div>
        </div>
      </div>
      {cur && <EvalView pid={pid} ev={cur} reload={reload} />}
    </div>
  );
}

function EvalView({ pid, ev, reload }: { pid: string; ev: any; reload: () => void }) {
  const [md, setMd] = useState<string | null>(null);
  const [full, setFull] = useState<any>(null);
  useEffect(() => {
    setMd(null); setFull(null);
    if (ev.has_report_md) api(`projects/${pid}/text/eval/${ev.eval_id}/report.md`).then((r) => setMd(r.text)).catch(() => {});
    if (ev.report) api(`projects/${pid}/json/eval/${ev.eval_id}/report.json`).then(setFull).catch(() => {});
  }, [ev.eval_id, ev.report?.overall_score]);  // eslint-disable-line
  const base = `eval/${ev.eval_id}`;
  return (
    <div className="card space-y-3">
      <div className="flex items-center gap-2"><h2 className="h2 mb-0">Evaluation {ev.eval_id}</h2>
        {ev.report && <span className="text-2xl font-semibold text-indigo-700">{ev.report.overall_score.toFixed(1)}<span className="text-sm text-slate-400"> / 100</span></span>}</div>
      {ev.job && (ev.job.status !== "done" || !ev.report) && <JobPanel key={ev.job.id} jobId={ev.job.id} title="Evaluation" onDone={reload} />}
      {ev.report && (
        <table className="w-full text-sm">
          <thead className="text-left text-xs uppercase text-slate-500"><tr><th>Condition</th><th>Overall</th><th>Accuracy</th><th>Continuity</th><th>Balance</th><th>Success</th><th>Fall rate</th></tr></thead>
          <tbody>{Object.entries<any>(ev.report.conditions).map(([c, v]) => (
            <tr key={c} className="border-t">
              <td className="py-1 font-medium">{c}</td>
              <td><ScoreBar v={v.scores.overall} /></td><td>{v.scores.accuracy.toFixed(1)}</td><td>{v.scores.continuity.toFixed(1)}</td><td>{v.scores.balance.toFixed(1)}</td>
              <td>{(100 * v.success).toFixed(0)}%</td><td>{(100 * (v.scores.fall_rate ?? 1 - v.success)).toFixed(0)}%</td>
            </tr>
          ))}</tbody>
        </table>
      )}
      {full?.champion_gate && (
        <div className={`rounded p-2 text-sm ${full.champion_gate.pass_ ? "bg-emerald-50 text-emerald-900" : "bg-rose-50 text-rose-900"}`}>
          Champion gate: <b>{full.champion_gate.pass_ ? "PASS" : "FAIL"}</b> — {(full.champion_gate.reasons || []).join("; ")}
        </div>
      )}
      {ev.videos.length > 0 && (
        <div className="grid gap-3 md:grid-cols-3">
          {ev.videos.map((v: string) => (
            <div key={v}><div className="mb-1 text-xs text-slate-600">{v.split("/").pop()} <span className="text-slate-400">(dancer | robot | reference)</span></div>
              <video src={fileUrl(pid, v)} controls className="w-full rounded bg-black" /></div>
          ))}
        </div>
      )}
      <div className="flex flex-wrap gap-2 text-sm">
        {["report.json", "report.md", "episodes.csv", "dr_breakdown.md"].map((f) => <a key={f} className="btn-secondary" href={fileUrl(pid, `${base}/${f}`, true)}>{f}</a>)}
      </div>
      {md && <Collapsible title="report.md"><pre className="max-h-[36rem] overflow-auto whitespace-pre-wrap rounded bg-slate-50 p-3 text-xs">{md}</pre></Collapsible>}
    </div>
  );
}

function ScoreBar({ v }: { v: number }) {
  const c = v >= 70 ? "bg-emerald-500" : v >= 40 ? "bg-amber-500" : "bg-rose-500";
  return <div className="flex items-center gap-2"><div className="h-2 w-24 rounded bg-slate-200"><div className={`h-2 rounded ${c}`} style={{ width: `${v}%` }} /></div><span>{v.toFixed(1)}</span></div>;
}
