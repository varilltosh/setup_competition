// Chunked, resumable upload. The upload id is remembered per (project, kind, file name, size, mtime) in localStorage:
// choosing the same file again after a dropped connection / closed tab continues where it stopped.
import { api, ApiError } from "./api";

export type UploadKind = "video" | "motion" | "pose" | "mjlab_motion" | "policy_onnx" | "policy_json";

export async function uploadFile(pid: string, kind: UploadKind, file: File, onProgress: (frac: number) => void,
                                 opts: { name?: string; signal?: AbortSignal } = {}) {
  const key = `oph-upload:${pid}:${kind}:${file.name}:${file.size}:${file.lastModified}`;
  let id = localStorage.getItem(key);
  let chunk = 0;
  let offset = 0;
  if (id) {
    try {
      const s = await api(`uploads/${id}`);
      offset = s.received; chunk = s.chunk_size;
    } catch { id = null; }
  }
  if (!id) {
    const s = await api("uploads", { json: { project_id: pid, kind, filename: file.name, size: file.size } });
    id = s.id as string; chunk = s.chunk_size; offset = 0;
    localStorage.setItem(key, id);
  }
  let retries = 0;
  while (offset < file.size) {
    if (opts.signal?.aborted) throw new ApiError(0, "upload paused");
    const blob = file.slice(offset, Math.min(file.size, offset + chunk));
    try {
      const r = await fetch(`/api/uploads/${id}?offset=${offset}`, {
        method: "PUT", body: blob, credentials: "same-origin", signal: opts.signal,
        headers: { "content-type": "application/octet-stream" },
      });
      if (r.status === 409) { offset = (await r.json()).detail.received; continue; }
      if (!r.ok) {
        let msg = `upload failed (${r.status})`;
        try { const b = await r.json(); msg = typeof b.detail === "string" ? b.detail : msg; } catch { /* */ }
        if (r.status >= 500 && retries < 8) throw new Error(msg);
        localStorage.removeItem(key);
        throw new ApiError(r.status, msg);
      }
      offset = (await r.json()).received;
      retries = 0;
      onProgress(offset / file.size);
    } catch (e) {
      if (e instanceof ApiError || opts.signal?.aborted) throw e;
      if (++retries > 8) throw new ApiError(0, `network error, upload paused at ${Math.round(100 * offset / file.size)}% — choose the file again to resume`);
      await new Promise((res) => setTimeout(res, Math.min(30000, 1000 * 2 ** retries)));
      try { offset = (await api(`uploads/${id}`)).received; } catch { /* retry */ }
    }
  }
  try {
    const res = await api(`uploads/${id}/complete`, { json: { name: opts.name } });
    localStorage.removeItem(key);
    return res as { path: string; info?: any; warnings?: string[] };
  } catch (e) {
    localStorage.removeItem(key);
    throw e;
  }
}
