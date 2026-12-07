"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { ACTION_NAME, formatTime } from "@/lib/labels";

type Monitor = {
  training: Record<string, number>;
  gates: Record<string, number>;
  registry: { series: number; releases: number };
  events: { id: string; action: string; actor_name: string; target: string; detail: string; created_at: string }[];
};

const TRAIN_LABELS: [string, string][] = [
  ["queued", "排队"],
  ["running", "运行中"],
  ["succeeded", "已完成"],
  ["failed", "失败"],
  ["cancelled", "已取消"],
];

export default function MonitorPage() {
  const [data, setData] = useState<Monitor | null>(null);
  const [error, setError] = useState("");

  function load() {
    setError("");
    api<Monitor>("/api/monitor")
      .then(setData)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }

  useEffect(load, []);

  if (error) return <ErrorBlock message={error} onRetry={load} />;
  if (!data) return <LoadingBlock label="正在读取监控" />;

  const cards = [
    ["训练排队 / 运行", `${data.training.queued ?? 0} / ${data.training.running ?? 0}`],
    ["训练完成 / 失败", `${data.training.succeeded ?? 0} / ${data.training.failed ?? 0}`],
    ["门禁通过 / 未过", `${data.gates.passed ?? 0} / ${data.gates.failed ?? 0}`],
    ["模型系列 / 版本", `${data.registry.series} / ${data.registry.releases}`],
  ];

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-heading text-3xl tracking-tight">监控</h1>
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
            训练状态、门禁通过或失败、导出和模型登记，都来自现有的任务记录和审计。这里不另起一套观测系统。
          </p>
        </div>
        <Link href="/training" className="text-sm text-primary underline">
          打开训练
        </Link>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {cards.map(([label, value]) => (
          <Card key={label}>
            <CardHeader>
              <CardTitle className="text-sm text-muted-foreground">{label}</CardTitle>
            </CardHeader>
            <CardContent className="font-mono text-2xl">{value}</CardContent>
          </Card>
        ))}
      </div>
      <Card>
        <CardHeader>
          <CardTitle>训练状态</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-wrap gap-2 text-sm">
          {TRAIN_LABELS.map(([key, label]) => (
            <span key={key} className="rounded-full border border-border px-3 py-1">
              {label} {data.training[key] ?? 0}
            </span>
          ))}
          <span className="rounded-full border border-border px-3 py-1">待评估 {data.gates.pending ?? 0}</span>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <CardTitle>最近的训练、门禁和登记</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-2">
          {data.events.length === 0 ? <p className="text-sm text-muted-foreground">还没有这些事件。</p> : null}
          {data.events.map((event) => (
            <article key={event.id} className="grid gap-1 rounded-lg border border-border px-3 py-2 text-sm md:grid-cols-[9rem_minmax(0,1fr)_auto] md:items-center">
              <div>{ACTION_NAME[event.action] ?? event.action}</div>
              <div className="text-muted-foreground">
                {event.actor_name || "系统"}
                {event.detail ? ` · ${event.detail}` : ""}
                {event.action === "train.start" || event.action === "gate.evaluate" || event.action === "model.export" ? (
                  <>
                    {" "}
                    <Link className="text-primary underline" href={`/training/${event.target}`}>
                      查看
                    </Link>
                  </>
                ) : null}
                {event.action === "model.register" || event.action === "model.rollback" ? (
                  <>
                    {" "}
                    <Link className="text-primary underline" href={`/registry/${event.target}`}>
                      模型库
                    </Link>
                  </>
                ) : null}
              </div>
              <div className="text-xs text-muted-foreground">{formatTime(event.created_at)}</div>
            </article>
          ))}
        </CardContent>
      </Card>
    </div>
  );
}
