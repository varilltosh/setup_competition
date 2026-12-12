// Live training charts (one small line chart per metric present in the data).
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

const LABELS: Record<string, string> = {
  reward: "Mean reward", episode_length: "Episode length", fall_rate: "Fall rate", survive_seconds: "Survive time [s]",
  tracking_error_body_pos_m: "Tracking error, body pos [m]", tracking_error_joint_pos: "Tracking error, joint pos [rad]",
  fps: "Env steps / s", action_std: "Action std", learning_rate: "Learning rate", vram_gb: "VRAM used [GB]",
};

export function MetricCharts({ data }: { data: any[] }) {
  if (!data.length) return <p className="muted">Charts appear after the first training iterations are logged.</p>;
  const keys = Object.keys(LABELS).filter((k) => data.some((d) => typeof d[k] === "number"));
  const fmt = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(0)}k` : Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(1) : +v.toFixed(3) + "");
  return (
    <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
      {keys.map((k) => (
        <div key={k} className="rounded border border-slate-100 p-2">
          <div className="mb-1 text-xs font-medium text-slate-600">{LABELS[k]}</div>
          <ResponsiveContainer width="100%" height={150}>
            <LineChart data={data} margin={{ left: 0, right: 8, top: 4, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#eef" />
              <XAxis dataKey="step" tickFormatter={fmt} fontSize={10} type="number" domain={["dataMin", "dataMax"]} />
              <YAxis tickFormatter={fmt} fontSize={10} width={42} domain={["auto", "auto"]} />
              <Tooltip formatter={(v: any) => (typeof v === "number" ? v.toPrecision(4) : v)} labelFormatter={(l) => `step ${l}`} />
              <Line dataKey={k} dot={false} stroke="#4f46e5" strokeWidth={1.5} isAnimationActive={false} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ))}
    </div>
  );
}
