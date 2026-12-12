import { ReactNode, useRef, useState } from "react";
import { ApiError, fmtBytes } from "../api";
import { uploadFile, UploadKind } from "../upload";

const STATUS: Record<string, string> = {
  queued: "bg-slate-200 text-slate-700", running: "bg-blue-100 text-blue-800", done: "bg-emerald-100 text-emerald-800",
  failed: "bg-rose-100 text-rose-800", cancelled: "bg-amber-100 text-amber-800", interrupted: "bg-orange-100 text-orange-800",
  todo: "bg-slate-100 text-slate-500",
};

export function Badge({ status, children }: { status: string; children?: ReactNode }) {
  return <span className={`inline-block rounded-full px-2 py-0.5 text-xs font-medium ${STATUS[status] || "bg-slate-100"}`}>{children ?? status}</span>;
}

export function Progress({ value, className = "" }: { value: number | null | undefined; className?: string }) {
  const v = Math.max(0, Math.min(100, value ?? 0));
  return (
    <div className={`h-2 w-full overflow-hidden rounded bg-slate-200 ${className}`}>
      <div className="h-full bg-indigo-500 transition-all" style={{ width: `${v}%` }} />
    </div>
  );
}

export function Collapsible({ title, children, open = false, className = "" }: { title: ReactNode; children: ReactNode; open?: boolean; className?: string }) {
  const [o, setO] = useState(open);
  return (
    <div className={className}>
      <button type="button" className="flex items-center gap-1 text-sm font-medium text-slate-700 hover:text-slate-900" onClick={() => setO(!o)}>
        <span className="inline-block w-3">{o ? "▾" : "▸"}</span>{title}
      </button>
      {o && <div className="mt-2">{children}</div>}
    </div>
  );
}

export function ErrorBox({ error, traceback, onClose }: { error: unknown; traceback?: string | null; onClose?: () => void }) {
  if (!error && !traceback) return null;
  const e = error as any;
  const msg = e instanceof ApiError || e instanceof Error ? e.message : String(error ?? "");
  const problems: string[] = e instanceof ApiError ? e.problems : [];
  return (
    <div className="rounded-md border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900">
      <div className="flex items-start justify-between gap-2">
        <div className="font-medium">{msg || "error"}</div>
        {onClose && <button className="text-rose-500" onClick={onClose}>✕</button>}
      </div>
      {problems.length > 0 && <ul className="ml-4 mt-1 list-disc">{problems.map((p, i) => <li key={i}>{p}</li>)}</ul>}
      {traceback && (
        <Collapsible title="Traceback" className="mt-2">
          <pre className="max-h-80 overflow-auto whitespace-pre-wrap rounded bg-white p-2 text-xs text-slate-800">{traceback}</pre>
        </Collapsible>
      )}
    </div>
  );
}

export function Spinner() {
  return <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-indigo-500 border-t-transparent align-middle" />;
}

export function Num({ label, value, onChange, step = 1, min, max, hint, disabled }: {
  label: string; value: number | undefined; onChange: (v: number) => void; step?: number; min?: number; max?: number; hint?: string; disabled?: boolean;
}) {
  return (
    <label className="block">
      <span className="label">{label}</span>
      <input type="number" className="input" value={value ?? ""} step={step} min={min} max={max} disabled={disabled}
        onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))} />
      {hint && <span className="text-[11px] text-slate-400">{hint}</span>}
    </label>
  );
}

export function Toggle({ label, checked, onChange, hint }: { label: ReactNode; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="flex cursor-pointer items-start gap-2 text-sm">
      <input type="checkbox" className="mt-0.5 h-4 w-4 accent-indigo-600" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{label}{hint && <span className="block text-[11px] text-slate-400">{hint}</span>}</span>
    </label>
  );
}

export function Range2({ label, value, onChange, step = 0.01 }: { label: string; value: number[]; onChange: (v: number[]) => void; step?: number }) {
  return (
    <div>
      <span className="label">{label}</span>
      <div className="flex gap-1">
        <input type="number" className="input" step={step} value={value[0]} onChange={(e) => onChange([Number(e.target.value), value[1]])} />
        <input type="number" className="input" step={step} value={value[1]} onChange={(e) => onChange([value[0], Number(e.target.value)])} />
      </div>
    </div>
  );
}

/** File picker + chunked upload with progress; accepts drag & drop. */
export function UploadBox({ pid, kind, accept, label, onDone, name }: {
  pid: string; kind: UploadKind; accept: string; label: string; onDone: (r: { path: string; info?: any; warnings?: string[] }) => void; name?: string;
}) {
  const [prog, setProg] = useState<number | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [drag, setDrag] = useState(false);
  const ctl = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const start = async (f: File) => {
    setErr(null); setFile(f); setProg(0);
    ctl.current = new AbortController();
    try {
      const r = await uploadFile(pid, kind, f, setProg, { signal: ctl.current.signal, name });
      setProg(null); setFile(null);
      onDone(r);
    } catch (e) { setErr(e); setProg(null); }
  };
  return (
    <div onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
      onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) start(f); }}
      className={`rounded-md border-2 border-dashed p-3 text-sm ${drag ? "border-indigo-500 bg-indigo-50" : "border-slate-300"}`}>
      <input ref={input} type="file" className="hidden" accept={accept} onChange={(e) => { const f = e.target.files?.[0]; if (f) start(f); e.target.value = ""; }} />
      {prog === null ? (
        <div className="flex items-center gap-2">
          <button type="button" className="btn-secondary" onClick={() => input.current?.click()}>{label}</button>
          <span className="muted">or drop a file here ({accept})</span>
        </div>
      ) : (
        <div className="space-y-1">
          <div className="flex justify-between text-xs"><span>{file?.name} ({fmtBytes(file?.size || 0)})</span><span>{Math.round(prog * 100)}%</span></div>
          <Progress value={prog * 100} />
          <button type="button" className="text-xs text-slate-500 underline" onClick={() => ctl.current?.abort()}>pause (choose the same file again to resume)</button>
        </div>
      )}
      {err != null && <div className="mt-2"><ErrorBox error={err} onClose={() => setErr(null)} /></div>}
    </div>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: ReactNode }) {
  return (
    <div className="rounded-md bg-slate-50 px-3 py-2">
      <div className="text-[11px] uppercase tracking-wide text-slate-500">{label}</div>
      <div className="text-lg font-semibold">{value}</div>
      {sub && <div className="text-xs text-slate-500">{sub}</div>}
    </div>
  );
}
