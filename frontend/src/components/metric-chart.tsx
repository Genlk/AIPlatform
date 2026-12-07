import { METRIC_NAME } from "@/lib/labels";
import type { Metric } from "@/lib/types";

export function MetricChart({ metrics }: { metrics: Metric[] }) {
  if (metrics.length === 0) {
    return <p className="text-sm text-muted-foreground">还没有指标。任务开始后会按轮次更新。</p>;
  }
  const losses = metrics.map((item) => item.loss);
  const max = Math.max(...losses, 0.001);
  const width = 360;
  const height = 120;
  const points = losses
    .map((loss, index) => {
      const x = losses.length === 1 ? width / 2 : (index / (losses.length - 1)) * (width - 24) + 12;
      const y = height - 16 - (loss / max) * (height - 40);
      return `${x},${y}`;
    })
    .join(" ");
  const latest = metrics[metrics.length - 1];
  const extras = Object.entries(latest).filter(([key]) => key in METRIC_NAME && key !== "loss");

  return (
    <div className="grid gap-3">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full rounded-lg bg-[#241f1a]">
        <polyline points={points} fill="none" stroke="#e7b089" strokeWidth="2.5" />
        <text x="12" y="14" fill="#d9cfc2" fontSize="11">
          损失
        </text>
      </svg>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="损失" value={latest.loss.toFixed(4)} />
        {extras.map(([key, value]) => (
          <Stat key={key} label={METRIC_NAME[key] ?? key} value={Number(value).toFixed(4)} />
        ))}
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border border-border bg-card px-3 py-2">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="font-mono text-sm">{value}</div>
    </div>
  );
}
