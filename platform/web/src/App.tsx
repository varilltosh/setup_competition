import { useEffect, useState } from "react";
import { Link, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { api } from "./api";
import Login from "./pages/Login";
import Projects from "./pages/Projects";
import Project from "./pages/Project";
import Jobs from "./pages/Jobs";
import System from "./pages/System";

export default function App() {
  const [auth, setAuth] = useState<null | { authenticated: boolean; auth_disabled: boolean; password_configured: boolean }>(null);
  const loc = useLocation();
  useEffect(() => { api("auth/me").then(setAuth).catch(() => setAuth({ authenticated: false, auth_disabled: false, password_configured: true })); }, [loc.pathname === "/login"]);
  if (!auth) return <div className="p-8 muted">loading…</div>;
  if (loc.pathname === "/login") return <Login info={auth} onLogin={() => setAuth({ ...auth, authenticated: true })} />;
  if (!auth.authenticated) return <Navigate to={`/login?next=${encodeURIComponent(loc.pathname + loc.search)}`} replace />;
  const nav = ({ isActive }: { isActive: boolean }) => `rounded px-3 py-1.5 text-sm ${isActive ? "bg-indigo-700 text-white" : "text-indigo-100 hover:bg-indigo-500"}`;
  return (
    <div className="min-h-screen">
      <header className="bg-indigo-600">
        <div className="mx-auto flex max-w-7xl items-center gap-2 px-4 py-2">
          <Link to="/" className="mr-4 font-semibold text-white">OPH · video → G1 dance</Link>
          <NavLink to="/" end className={nav}>Projects</NavLink>
          <NavLink to="/jobs" className={nav}>Jobs</NavLink>
          <NavLink to="/system" className={nav}>System</NavLink>
          <a href="/tensorboard/" target="_blank" rel="noreferrer" className="rounded px-3 py-1.5 text-sm text-indigo-100 hover:bg-indigo-500">TensorBoard ↗</a>
          <div className="flex-1" />
          {!auth.auth_disabled && (
            <button className="text-sm text-indigo-100 hover:text-white" onClick={async () => { await api("auth/logout", { method: "POST" }); location.href = "/login"; }}>Log out</button>
          )}
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6">
        <Routes>
          <Route path="/" element={<Projects />} />
          <Route path="/projects/:pid" element={<Project />} />
          <Route path="/projects/:pid/:step" element={<Project />} />
          <Route path="/jobs" element={<Jobs />} />
          <Route path="/system" element={<System />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}
