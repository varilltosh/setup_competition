// GPU / CPU / RAM / disk panel (from the train worker's report, refreshed every 10 s).
import { useEffect, useState } from "react";
import { api } from "../api";
import { Stat } from "./ui";

export function useGpu() {
  const [g, setG] = useState<any>(null);
  useEffect(() => {
    const load = () => api("gpu").then(setG).catch(() => {});
    load();
    const t = setInterval(load, 10000);
    return () => clearInterval(t);
  }, []);
  return g;
}

export function HardwarePanel({ g }: { g: any }) {
  if (!g) return <div className="card muted">reading hardware…</div>;
  const h = g.host || {};
  return (
    <div className="card space-y-2">
      <div className="flex items-center justify-between">
        <h3 className="font-medium">Hardware</h3>
        <span className="text-xs text-slate-400">{g.online ? "reported by the train worker" : "train worker offline"}</span>
      </div>
      {g.gpu?.available ? g.gpu.gpus.map((x: any) => (
        <div key={x.index} className="grid grid-cols-2 gap-2 md:grid-cols-5">
          <Stat label={`GPU ${x.index}`} value={<span className="text-sm">{x.name}</span>} sub={`driver ${g.gpu.driver_version} · CUDA ${g.gpu.cuda_driver_version}`} />
          <Stat label="VRAM free" value={`${x.memory_free_gb.toFixed(1)} GB`} sub={`of ${x.memory_total_gb.toFixed(1)} GB`} />
          <Stat label="GPU util" value={`${x.utilization_pct ?? "–"}%`} />
          <Stat label="Temp" value={`${x.temperature_c ?? "–"} °C`} />
          <Stat label="Power" value={x.power_w != null ? `${x.power_w.toFixed(0)} W` : "–"} />
        </div>
      )) : (
        <div className="rounded bg-amber-50 p-2 text-sm text-amber-900">No GPU available for training: {g.gpu?.reason || "unknown"}. The SB3 backend (CPU) still works; mjlab needs a GPU.</div>
      )}
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
        <Stat label="CPU cores" value={h.cpu_cores ?? "–"} sub={h.cpu_percent != null ? `${h.cpu_percent.toFixed(0)}% busy` : undefined} />
        <Stat label="RAM free" value={h.ram_available_gb != null ? `${h.ram_available_gb.toFixed(1)} GB` : "–"} sub={h.ram_total_gb ? `of ${h.ram_total_gb.toFixed(1)} GB` : undefined} />
        <Stat label="Disk free" value={h.disk_free_gb != null ? `${h.disk_free_gb.toFixed(0)} GB` : "–"} sub={h.disk_path} />
        <Stat label="Software" value={<span className="text-sm">{g.software?.torch ? `torch ${g.software.torch}` : "–"}</span>} sub={g.software?.mujoco ? `mujoco ${g.software.mujoco}` : undefined} />
      </div>
    </div>
  );
}
