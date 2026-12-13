// Pipeline 3: hardware panel, presets, config form + domain randomization, VRAM budget / estimator / auto-fit,
// start, live charts, stop / resume, ONNX export of any checkpoint, downloads.
import { useEffect, useMemo, useState } from "react";
import { api, fileUrl, fmtTime } from "../api";
import { MetricCharts } from "../components/Charts";
import { HardwarePanel, useGpu } from "../components/Hardware";
import { JobPanel, useJob } from "../components/JobPanel";
import { Badge, Collapsible, ErrorBox, Num, Range2, Toggle } from "../components/ui";
import type { StepProps } from "../pages/Project";

type Cfg = Record<string, any>;
const clone = <T,>(x: T): T => JSON.parse(JSON.stringify(x));

export default function TrainStep({ pid, st, reload }: StepProps) {
  const gpu = useGpu();
  const [presets, setPresets] = useState<any>(null);
  const [backend, setBackend] = useState<"mjlab" | "sb3">("sb3");
  const [preset, setPreset] = useState("quick");
  const [cfg, setCfg] = useState<Cfg>({});
  const [motion, setMotion] = useState("");
  const [name, setName] = useState("");
  const [est, setEst] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const [selRun, setSelRun] = useState<string | null>(null);
  const hasGpu = !!gpu?.gpu?.available;
  const motions = st.motions.filter((m: any) => m.kind === "motion");

  useEffect(() => { api("presets").then(setPresets).catch(setErr); }, []);
  useEffect(() => { if (gpu) setBackend(hasGpu ? "mjlab" : "sb3"); }, [gpu?.online, hasGpu]);  // eslint-disable-line
  // fill_gpu: size num_envs on the server so the GPU memory reaches GPU_TARGET_PERCENT (off for the tiny quick test)
  useEffect(() => { if (presets) setCfg({ ...clone(presets[preset][backend]), ...(backend === "mjlab" && preset !== "quick" ? { fill_gpu: true } : {}) }); }, [presets, preset, backend]);
  useEffect(() => {
    if (!motion && motions.length) {
      const pref = motions.find((m: any) => m.path === "motions/motion_corrected.npz") || motions.find((m: any) => m.path === "motions/motion_raw.npz") || motions[0];
      setMotion(pref.path);
    }
  }, [st.motions]);  // eslint-disable-line
  useEffect(() => {
    const t = setTimeout(() => api("estimate", { json: { backend, config: cfg } }).then(setEst).catch(() => setEst(null)), 400);
    return () => clearTimeout(t);
  }, [backend, JSON.stringify(cfg)]);  // eslint-disable-line

  const set = (k: string, v: any) => setCfg((c) => ({ ...c, [k]: v }));
  const setDr = (k: string, v: any) => setCfg((c) => ({ ...c, dr: { ...c.dr, [k]: { ...c.dr[k], ...v } } }));
  const calJob = st.jobs.find((j: any) => j.kind === "calibrate" && (j.status === "running" || j.status === "queued"));
  const start = async () => {
    setErr(null);
    try {
      const j = await api(`projects/${pid}/train`, { json: { backend, motion, config: cfg, name: name || undefined } });
      setSelRun(j.params.run_id); reload();
    } catch (e) { setErr(e); }
  };
  const calibrate = async () => {
    setErr(null);
    try { await api(`projects/${pid}/calibrate`, { json: { backend, motion, config: cfg } }); reload(); } catch (e) { setErr(e); }
  };
  const vramFree = hasGpu ? Math.max(...gpu.gpu.gpus.map((g: any) => g.memory_free_gb)) : 0;

  return (
    <div className="space-y-4">
      <HardwarePanel g={gpu} />
      <div className="grid gap-4 xl:grid-cols-[1fr_380px]">
        <div className="card space-y-4">
          <div className="flex flex-wrap items-end gap-3">
            <label className="block"><span className="label">Backend</span>
              <select className="input w-56" value={backend} onChange={(e) => setBackend(e.target.value as any)}>
                <option value="mjlab" disabled={!hasGpu}>mjlab (GPU, unitree_rl_mjlab){hasGpu ? "" : " — needs a GPU"}</option>
                <option value="sb3">SB3 PPO (CPU envs)</option>
              </select></label>
            <label className="block"><span className="label">Preset</span>
              <select className="input w-48" value={preset} onChange={(e) => setPreset(e.target.value)}>
                {presets && Object.entries<any>(presets).map(([k, p]) => <option key={k} value={k}>{p.label}</option>)}
              </select></label>
            <label className="block flex-1"><span className="label">Reference motion</span>
              <select className="input" value={motion} onChange={(e) => setMotion(e.target.value)}>
                {motions.length === 0 && <option value="">no motion yet (step 1 / 2 or upload)</option>}
                {motions.map((m: any) => <option key={m.path} value={m.path}>{m.path} ({m.frames} frames)</option>)}
              </select></label>
            <label className="block"><span className="label">Run name (optional)</span>
              <input className="input w-40" value={name} onChange={(e) => setName(e.target.value)} /></label>
          </div>

          {backend === "mjlab" ? <MjlabForm cfg={cfg} set={set} setDr={setDr} /> : <Sb3Form cfg={cfg} set={set} />}

          <div className="rounded-md bg-slate-50 p-3">
            <div className="mb-2 font-medium">Resources</div>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {backend === "mjlab" && (
                <div className="col-span-2 md:col-span-4">
                  <Toggle label={`Fill the GPU (size num_envs so ${est?.fill?.pct ?? 70} % of the GPU memory is in use)`} checked={!!cfg.fill_gpu} onChange={(v) => set("fill_gpu", v)} />
                  {cfg.fill_gpu && est?.fill?.num_envs && <p className="text-xs text-slate-600">
                    → num_envs = <b>{est.fill.num_envs}</b>, VRAM budget {est.fill.budget_gb.toFixed(1)} GB of {est.fill.total_gb.toFixed(1)} GB (chosen when you press Start, from the memory free at that moment)</p>}
                  {cfg.fill_gpu && est && !est.fill?.num_envs && <p className="text-xs text-rose-700">
                    {est.available === false ? "Run 'Calibrate estimator' once so the GPU can be filled to the target." : "No room: GPU memory is already above the target or too little is left."}</p>}
                </div>)}
              {backend === "mjlab" && !cfg.fill_gpu && <Num label={`VRAM budget [GB]${hasGpu ? ` (free ${vramFree.toFixed(1)})` : ""}`} value={cfg.vram_budget_gb} step={0.5} min={0}
                onChange={(v) => set("vram_budget_gb", isFinite(v) && v > 0 ? v : undefined)} hint="enforced: the job stops if it exceeds the budget" />}
              <Num label="RAM limit [GB] (warning only)" value={cfg.max_ram_gb} step={1} min={0} onChange={(v) => set("max_ram_gb", isFinite(v) && v > 0 ? v : undefined)} />
            </div>
            <Estimate est={est} cfg={cfg} backend={backend} onFit={(n) => set("num_envs", n)} />
            <div className="mt-2 flex items-center gap-2">
              <button className="btn-secondary" disabled={!motion || !!calJob} onClick={calibrate}>{calJob ? "calibrating…" : "Calibrate estimator"}</button>
              <span className="text-xs text-slate-500">short runs at a few env counts → measured VRAM, RAM and speed (≈1–3 min)</span>
            </div>
            {calJob && <div className="mt-2"><JobPanel jobId={calJob.id} title="Calibration" onDone={reload} showLog={false} /></div>}
          </div>
          {err != null && <ErrorBox error={err} onClose={() => setErr(null)} />}
          <button className="btn-primary" disabled={!motion || (backend === "mjlab" && !hasGpu) || (!cfg.fill_gpu && est?.over_budget && !!cfg.vram_budget_gb) || (!!cfg.fill_gpu && backend === "mjlab" && !est?.fill?.num_envs)} onClick={start}>Start training</button>
        </div>
        <div className="space-y-3">
          <div className="card">
            <h3 className="mb-2 font-medium">Runs</h3>
            {st.runs.length === 0 && <p className="muted">No runs yet.</p>}
            <ul className="space-y-1">
              {st.runs.map((r: any) => (
                <li key={r.run_id}>
                  <button onClick={() => setSelRun(r.run_id)} className={`w-full rounded px-2 py-1 text-left text-sm ${selRun === r.run_id ? "bg-indigo-50" : "hover:bg-slate-50"}`}>
                    <div className="flex items-center justify-between"><span className="font-mono text-xs">{r.run_id}</span>
                      <Badge status={r.job?.status || (r.final_policy ? "done" : "interrupted")} /></div>
                    <div className="text-xs text-slate-500">{r.backend} · {r.motion?.path?.split("/").pop()} {r.final_policy ? "· policy.onnx ✓" : ""}</div>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
      {(selRun || st.runs[0]) && <RunView pid={pid} run={st.runs.find((r: any) => r.run_id === (selRun || st.runs[0]?.run_id)) || st.runs[0]} reload={reload} />}
    </div>
  );
}

function Estimate({ est, cfg, backend, onFit }: { est: any; cfg: Cfg; backend: string; onFit: (n: number) => void }) {
  if (!est) return null;
  if (!est.available) return <p className="mt-2 text-xs text-slate-500">Estimate: {est.reason}</p>;
  return (
    <div className="mt-2 grid grid-cols-2 gap-2 text-sm md:grid-cols-4">
      <div>ETA <b>{est.eta_human}</b></div>
      {backend === "mjlab" && <div className={est.over_budget ? "text-rose-700" : ""}>VRAM ≈ <b>{est.vram_gb.toFixed(1)} GB</b>{est.over_budget && " (over budget)"}</div>}
      <div className={est.over_ram ? "text-rose-700" : ""}>RAM ≈ <b>{est.ram_gb.toFixed(1)} GB</b></div>
      <div>{Math.round(est.steps_per_s).toLocaleString()} env steps/s</div>
      {backend === "mjlab" && est.fit_num_envs != null && est.fit_num_envs !== cfg.num_envs && (
        <button className="col-span-2 text-left text-xs text-indigo-600" onClick={() => onFit(est.fit_num_envs)}>
          Auto-fit: use num_envs = {est.fit_num_envs} (largest that fits {cfg.vram_budget_gb ? "the budget" : "free VRAM"})
        </button>
      )}
    </div>
  );
}

function MjlabForm({ cfg, set, setDr }: { cfg: Cfg; set: (k: string, v: any) => void; setDr: (k: string, v: any) => void }) {
  if (!cfg.dr) return null;
  const dr = cfg.dr;
  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Num label="Parallel envs" value={cfg.num_envs} step={64} min={1} onChange={(v) => set("num_envs", v)} />
        <Num label="Iterations" value={cfg.max_iterations} min={1} onChange={(v) => set("max_iterations", v)} />
        <Num label="Steps / env / iteration" value={cfg.num_steps_per_env} min={1} onChange={(v) => set("num_steps_per_env", v)} />
        <Num label="Checkpoint every (it)" value={cfg.save_interval} min={1} onChange={(v) => set("save_interval", v)} />
        <Num label="Episode length [s]" value={cfg.episode_length_s} step={0.5} onChange={(v) => set("episode_length_s", v)} />
        <Num label="Seed" value={cfg.seed} onChange={(v) => set("seed", v)} />
        <Num label="Action scale ×" value={cfg.action_scale_mult} step={0.05} onChange={(v) => set("action_scale_mult", v)} hint="multiplies mjlab's per-joint scale" />
        <label className="block"><span className="label">Hidden layers</span>
          <input className="input" value={(cfg.hidden_dims || []).join(",")} onChange={(e) => set("hidden_dims", e.target.value.split(",").map(Number).filter((x) => x > 0))} /></label>
      </div>
      <Collapsible title="PPO hyper-parameters">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Num label="Learning rate" value={cfg.learning_rate} step={0.0001} onChange={(v) => set("learning_rate", v)} />
          <Num label="Gamma" value={cfg.gamma} step={0.001} onChange={(v) => set("gamma", v)} />
          <Num label="Clip" value={cfg.clip_param} step={0.01} onChange={(v) => set("clip_param", v)} />
          <Num label="Entropy coef" value={cfg.entropy_coef} step={0.001} onChange={(v) => set("entropy_coef", v)} />
          <Num label="Mini-batches" value={cfg.num_mini_batches} onChange={(v) => set("num_mini_batches", v)} />
          <Num label="Epochs" value={cfg.num_learning_epochs} onChange={(v) => set("num_learning_epochs", v)} />
        </div>
      </Collapsible>
      <div className="rounded-md border border-slate-200 p-3">
        <div className="mb-2 font-medium">Domain randomization (training)</div>
        <div className="grid gap-3 md:grid-cols-2">
          <div className="space-y-1">
            <Toggle label="Control latency" hint="random per-env actuator delay, as experiment E003 (default on)" checked={dr.latency.enabled} onChange={(v) => setDr("latency", { enabled: v })} />
            {dr.latency.enabled && <Range2 label="delay [ms] (5 ms steps)" step={5} value={[dr.latency.min_ms, dr.latency.max_ms]} onChange={([a, b]) => setDr("latency", { min_ms: a, max_ms: b })} />}
          </div>
          <div className="space-y-1">
            <Toggle label="Pushes" checked={dr.push.enabled} onChange={(v) => setDr("push", { enabled: v })} />
            {dr.push.enabled && <div className="grid grid-cols-2 gap-2"><Num label="push velocity [m/s]" step={0.1} value={dr.push.vel_xy} onChange={(v) => setDr("push", { vel_xy: v })} />
              <Range2 label="interval [s]" step={0.5} value={dr.push.interval_s} onChange={(v) => setDr("push", { interval_s: v })} /></div>}
          </div>
          <div className="space-y-1">
            <Toggle label="Foot friction" checked={dr.friction.enabled} onChange={(v) => setDr("friction", { enabled: v })} />
            {dr.friction.enabled && <Range2 label="friction range" value={dr.friction.range} onChange={(v) => setDr("friction", { range: v })} />}
          </div>
          <div className="space-y-1">
            <Toggle label="Mass scale (all bodies)" checked={dr.mass.enabled} onChange={(v) => setDr("mass", { enabled: v })} />
            {dr.mass.enabled && <Range2 label="mass × range" value={dr.mass.range} onChange={(v) => setDr("mass", { range: v })} />}
          </div>
          <div className="space-y-1">
            <Toggle label="Torso CoM offset" checked={dr.com.enabled} onChange={(v) => setDr("com", { enabled: v })} />
            {dr.com.enabled && <label className="block"><span className="label">± x,y,z [m]</span><input className="input" value={dr.com.xyz.join(",")} onChange={(e) => setDr("com", { xyz: e.target.value.split(",").map(Number) })} /></label>}
          </div>
          <div className="space-y-1">
            <Toggle label="PD gains" checked={dr.pd_gains.enabled} onChange={(v) => setDr("pd_gains", { enabled: v })} />
            {dr.pd_gains.enabled && <div className="grid grid-cols-2 gap-2"><Range2 label="kp ×" value={dr.pd_gains.kp} onChange={(v) => setDr("pd_gains", { kp: v })} /><Range2 label="kd ×" value={dr.pd_gains.kd} onChange={(v) => setDr("pd_gains", { kd: v })} /></div>}
          </div>
          <div className="space-y-1">
            <Toggle label="Encoder bias" checked={dr.encoder_bias.enabled} onChange={(v) => setDr("encoder_bias", { enabled: v })} />
            {dr.encoder_bias.enabled && <Range2 label="bias [rad]" step={0.005} value={dr.encoder_bias.range} onChange={(v) => setDr("encoder_bias", { range: v })} />}
          </div>
          <div className="space-y-1">
            <Toggle label="Observation noise" checked={dr.obs_noise.enabled} onChange={(v) => setDr("obs_noise", { enabled: v })} />
            {dr.obs_noise.enabled && <Num label="noise scale ×" step={0.1} value={dr.obs_noise.scale} onChange={(v) => setDr("obs_noise", { scale: v })} />}
          </div>
        </div>
      </div>
    </>
  );
}

function Sb3Form({ cfg, set }: { cfg: Cfg; set: (k: string, v: any) => void }) {
  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Num label="Total env steps" value={cfg.total_steps} step={10000} onChange={(v) => set("total_steps", v)} />
        <Num label="Parallel envs (processes)" value={cfg.num_envs} onChange={(v) => set("num_envs", v)} />
        <Num label="Checkpoint every (steps)" value={cfg.save_every} step={10000} onChange={(v) => set("save_every", v)} />
        <Num label="Seed" value={cfg.seed} onChange={(v) => set("seed", v)} />
        <Num label="Action scale [rad]" value={cfg.action_scale} step={0.05} onChange={(v) => set("action_scale", v)} hint="max correction on top of the dance" />
        <Num label="Episode length [s]" value={cfg.episode_length_s} step={0.5} onChange={(v) => set("episode_length_s", v)} />
        <Num label="Max yaw error [deg]" value={cfg.max_yaw_err} onChange={(v) => set("max_yaw_err", v)} />
        <label className="block"><span className="label">Hidden layers</span>
          <input className="input" value={(cfg.hidden_dims || []).join(",")} onChange={(e) => set("hidden_dims", e.target.value.split(",").map(Number).filter((x) => x > 0))} /></label>
      </div>
      <Collapsible title="PPO hyper-parameters">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <Num label="Learning rate" value={cfg.learning_rate} step={0.0001} onChange={(v) => set("learning_rate", v)} />
          <Num label="Gamma" value={cfg.gamma} step={0.001} onChange={(v) => set("gamma", v)} />
          <Num label="Clip" value={cfg.clip} step={0.01} onChange={(v) => set("clip", v)} />
          <Num label="Entropy" value={cfg.entropy} step={0.001} onChange={(v) => set("entropy", v)} />
          <Num label="Rollout steps / env" value={cfg.n_steps} onChange={(v) => set("n_steps", v)} />
          <Num label="Minibatch" value={cfg.batch} onChange={(v) => set("batch", v)} />
          <Num label="Epochs" value={cfg.epochs} onChange={(v) => set("epochs", v)} />
          <Num label="Initial log std" value={cfg.log_std} step={0.1} onChange={(v) => set("log_std", v)} />
        </div>
      </Collapsible>
      <p className="text-xs text-slate-500">SB3 uses g1_dance_env's own randomization; the domain randomization panel applies to mjlab. Both are evaluated with the same frozen dr_v1 in step 4.</p>
    </>
  );
}

function RunView({ pid, run, reload }: { pid: string; run: any; reload: () => void }) {
  const [metrics, setMetrics] = useState<any[]>([]);
  const [err, setErr] = useState<unknown>(null);
  const jobId = run?.job?.id;
  const { job } = useJob(jobId, (m) => setMetrics((x) => (x.length && x[x.length - 1].step === m.step ? x : x.concat(m))));
  useEffect(() => { setMetrics([]); if (jobId) api(`jobs/${jobId}/metrics`).then(setMetrics).catch(() => {}); }, [jobId]);
  const status = job?.status || run.job?.status;
  const active = status === "running" || status === "queued";
  const data = useMemo(() => metrics.filter((m) => m.step != null), [metrics]);
  if (!run) return null;
  const act = async (fn: () => Promise<any>) => { setErr(null); try { await fn(); reload(); } catch (e) { setErr(e); } };
  return (
    <div className="card space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="h2 mb-0">Run {run.run_id}</h2><span className="text-sm text-slate-500">{run.backend} · {fmtTime(run.created)}</span>
        <div className="flex-1" />
        {!active && <button className="btn-secondary" onClick={() => act(() => api(`projects/${pid}/train/${run.run_id}/resume`, { method: "POST" }))}>Resume from last checkpoint</button>}
        <a className="btn-secondary" href="/tensorboard/" target="_blank" rel="noreferrer">TensorBoard ↗</a>
      </div>
      {err != null && <ErrorBox error={err} onClose={() => setErr(null)} />}
      {jobId && <JobPanel key={jobId} jobId={jobId} title="Training" onDone={reload} />}
      <MetricCharts data={data} />
      <div className="grid gap-3 md:grid-cols-2">
        <div>
          <h3 className="mb-1 text-sm font-medium">Checkpoints ({run.checkpoints.length})</h3>
          <div className="max-h-48 overflow-auto text-sm">
            {run.checkpoints.slice().reverse().map((c: string) => (
              <div key={c} className="flex items-center justify-between border-t py-1">
                <span className="font-mono text-xs">{c}</span>
                <button className="text-xs text-indigo-600" onClick={() => act(() => api(`projects/${pid}/train/${run.run_id}/export`, { json: { checkpoint: c } }))}>export ONNX</button>
              </div>
            ))}
          </div>
        </div>
        <div>
          <h3 className="mb-1 text-sm font-medium">ONNX exports</h3>
          {run.exports.length === 0 && <p className="muted">none yet (the final policy is exported when training finishes)</p>}
          {run.exports.map((e: any) => (
            <div key={e.dir} className="border-t py-1 text-sm">
              <div className="flex items-center gap-2"><span className="font-mono text-xs">{e.name}</span>
                {e.parity && Object.keys(e.parity).length > 0 && <Badge status={(e.parity.pass_ ?? e.parity.pass_A) ? "done" : "failed"}>parity {Number(e.parity.max_abs_diff ?? e.parity.A_onnx_vs_torch_max ?? 0).toExponential(1)}</Badge>}</div>
              {e.has_onnx && <div className="flex gap-2 text-xs">
                <a className="text-indigo-600" href={fileUrl(pid, `${e.dir}/policy.onnx`, true)}>policy.onnx</a>
                <a className="text-indigo-600" href={fileUrl(pid, `${e.dir}/policy.json`, true)}>policy.json</a>
                <a className="text-indigo-600" href={fileUrl(pid, `${e.dir}/parity.md`, true)}>parity.md</a></div>}
            </div>
          ))}
          <div className="mt-2 flex gap-2 text-xs">
            <a className="text-indigo-600" href={fileUrl(pid, `train/${run.run_id}/config.json`, true)}>config.json (settings, commits, motion SHA256)</a>
          </div>
        </div>
      </div>
    </div>
  );
}
