// Thin fetch wrapper: JSON in/out, cookie auth, 401 -> login page, FastAPI error details kept for display.
export class ApiError extends Error {
  status: number;
  problems: string[];
  constructor(status: number, message: string, problems: string[] = []) {
    super(message);
    this.status = status;
    this.problems = problems;
  }
}

function detailOf(body: any): { message: string; problems: string[] } {
  const d = body?.detail;
  if (!d) return { message: typeof body === "string" ? body : "request failed", problems: [] };
  if (typeof d === "string") return { message: d, problems: [] };
  if (Array.isArray(d)) return { message: "invalid request", problems: d.map((e: any) => `${(e.loc || []).join(".")}: ${e.msg}`) };
  return { message: d.message || JSON.stringify(d), problems: d.problems || [] };
}

export async function api<T = any>(path: string, opts: RequestInit & { json?: any } = {}): Promise<T> {
  const init: RequestInit = { credentials: "same-origin", ...opts };
  if (opts.json !== undefined) {
    init.body = JSON.stringify(opts.json);
    init.headers = { "content-type": "application/json", ...(opts.headers || {}) };
    init.method = opts.method || "POST";
  }
  const r = await fetch(path.startsWith("/") ? path : `/api/${path}`, init);
  const text = await r.text();
  let body: any = null;
  try { body = text ? JSON.parse(text) : null; } catch { body = text; }
  if (!r.ok) {
    if (r.status === 401 && !path.includes("/auth/") && location.pathname !== "/login") {
      location.href = `/login?next=${encodeURIComponent(location.pathname + location.search)}`;
    }
    const { message, problems } = detailOf(body);
    throw new ApiError(r.status, message, problems);
  }
  return body as T;
}

export const fileUrl = (pid: string, rel: string, download = false) =>
  `/api/projects/${pid}/files/${rel.split("/").map(encodeURIComponent).join("/")}${download ? "?download=1" : ""}`;

export function wsUrl(path: string) {
  return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`;
}

/** Reconnecting WebSocket; returns a close function. */
export function openSocket(path: string, onMessage: (m: any) => void, onState?: (open: boolean) => void) {
  let ws: WebSocket | null = null;
  let closed = false;
  let delay = 1000;
  const connect = () => {
    ws = new WebSocket(wsUrl(path));
    ws.onopen = () => { delay = 1000; onState?.(true); };
    ws.onmessage = (e) => { try { const m = JSON.parse(e.data); if (m.type !== "ping") onMessage(m); } catch { /* ignore */ } };
    ws.onclose = (e) => {
      onState?.(false);
      if (closed) return;
      if (e.code === 4401) { location.href = "/login"; return; }
      setTimeout(connect, delay);
      delay = Math.min(delay * 2, 15000);
    };
  };
  connect();
  return () => { closed = true; ws?.close(); };
}

export type Job = {
  id: string; kind: string; status: string; progress: number | null; stage: string | null; project_id: string;
  project_name?: string; created: number; started: number | null; finished: number | null; error: string | null;
  traceback?: string | null; params: any; result: any; attempts?: number; worker?: string;
};

export const fmtTime = (t?: number | null) => (t ? new Date(t * 1000).toLocaleString() : "–");
export const fmtDur = (s?: number | null) => {
  if (s == null || !isFinite(s)) return "–";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = Math.floor(s % 60);
  return h ? `${h} h ${m} min` : m ? `${m} min ${x} s` : `${x} s`;
};
export const fmtBytes = (b: number) =>
  b > 2 ** 30 ? `${(b / 2 ** 30).toFixed(2)} GB` : b > 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MB` : `${(b / 1024).toFixed(0)} kB`;
