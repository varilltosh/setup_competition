import { FormEvent, useState } from "react";
import { api } from "../api";
import { ErrorBox } from "../components/ui";

export default function Login({ info, onLogin }: { info: { authenticated: boolean; password_configured: boolean }; onLogin: () => void }) {
  const [pw, setPw] = useState("");
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const next = new URLSearchParams(location.search).get("next") || "/";
  const safeNext = next.startsWith("/") && !next.startsWith("//") ? next : "/";
  if (info.authenticated) { location.replace(safeNext); return null; }
  const submit = async (e: FormEvent) => {
    e.preventDefault(); setBusy(true); setErr(null);
    try { await api("auth/login", { json: { password: pw } }); onLogin(); location.replace(safeNext); }
    catch (x) { setErr(x); } finally { setBusy(false); }
  };
  return (
    <div className="flex min-h-screen items-center justify-center bg-slate-100">
      <form onSubmit={submit} className="card w-80 space-y-3">
        <h1 className="text-lg font-semibold">OPH platform</h1>
        {!info.password_configured && <ErrorBox error="APP_PASSWORD is not set on the server: add it to .env and restart (docker compose up -d)." />}
        <label className="block"><span className="label">Password</span>
          <input type="password" autoFocus className="input" value={pw} onChange={(e) => setPw(e.target.value)} /></label>
        {err != null && <ErrorBox error={err} />}
        <button className="btn-primary w-full justify-center" disabled={busy || !pw}>Log in</button>
      </form>
    </div>
  );
}
