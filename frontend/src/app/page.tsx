"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { GateBadge, StatusBadge } from "@/components/status-badge";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { formatTime, taskName } from "@/lib/labels";
import type { Overview } from "@/lib/types";

const STEPS = [
  ["数据", "图像、视频、文本、页面"],
  ["训练", "同一套适配器"],
  ["门禁", "不过就不能导出"],
  ["导出", "发布 ONNX"],
  ["转换", "FP16 或 INT8"],
  ["登记", "版本可回滚"],
];

export default function HomePage() {
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState("");

  function load() {
    setError("");
    api<Overview>("/api/overview")
      .then(setData)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }

  useEffect(load, []);

  if (error) return <ErrorBlock message={error} onRetry={load} />;
  if (!data) return <LoadingBlock label="正在读取工作台" />;

  const stats = [
    ["数据集", data.datasets],
    ["进行中的训练", data.running_jobs],
    ["门禁通过", data.gates_passed ?? 0],
    ["门禁未过", data.gates_failed ?? 0],
    ["ONNX 产物", data.artifacts],
    ["转换任务", data.convert_jobs],
    ["已登记模型", data.registered_models ?? 0],
  ];

  return (
    <div className="mx-auto grid max-w-6xl gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs tracking-[0.18em] text-primary">KMLOPS</p>
          <h1 className="mt-1 font-heading text-3xl tracking-tight md:text-4xl">训练、过门禁，再登记可回滚的模型</h1>
          <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
            图像、视频和文本文档共用同一套版本、训练接口和门禁。评估通过后才能导出 ONNX、做芯片转换，并把产物登记成可以回滚的版本。
          </p>
        </div>
        <div className="flex gap-2">
          {data.sample_dataset_id ? (
            <Button variant="outline" nativeButton={false} render={<Link href={`/datasets/${data.sample_dataset_id}`} />}>
              打开示例数据
            </Button>
          ) : null}
          <Button variant="outline" nativeButton={false} render={<Link href="/monitor" />}>
            监控
          </Button>
          <Button nativeButton={false} render={<Link href="/training" />}>开始训练</Button>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {stats.map(([label, value]) => (
          <Card key={String(label)}>
            <CardHeader>
              <CardTitle className="text-sm text-muted-foreground">{label}</CardTitle>
            </CardHeader>
            <CardContent className="font-mono text-3xl">{value}</CardContent>
          </Card>
        ))}
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
        {STEPS.map(([title, body], index) => (
          <div key={title} className="rounded-xl border border-border bg-card px-4 py-3">
            <div className="font-mono text-xs text-primary">0{index + 1}</div>
            <div className="mt-1 font-medium">{title}</div>
            <p className="mt-1 text-sm text-muted-foreground">{body}</p>
          </div>
        ))}
      </div>

      <Card>
        <CardHeader>
          <CardTitle>最近的训练</CardTitle>
        </CardHeader>
        <CardContent>
          {data.recent_jobs.length === 0 ? (
            <p className="text-sm text-muted-foreground">还没有训练任务。从示例数据跑一次图像分类，过门禁后就能导出 ONNX。</p>
          ) : (
            <div className="grid gap-2">
              {data.recent_jobs.map((job) => (
                <Link key={job.id} href={`/training/${job.id}`} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2 text-sm hover:bg-muted">
                  <span>
                    {taskName(job.task)} · {job.dataset_name || "数据集"} · v{job.version}
                  </span>
                  <span className="flex items-center gap-2">
                    <span className="text-xs text-muted-foreground">{formatTime(job.created_at)}</span>
                    <GateBadge status={job.gate_status} />
                    <StatusBadge status={job.status} />
                  </span>
                </Link>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>模型库</CardTitle>
        </CardHeader>
        <CardContent>
          {(data.recent_releases ?? []).length === 0 ? (
            <p className="text-sm text-muted-foreground">还没有登记的版本。导出或转换完成后，可以在训练详情里登记，之后也能回滚。</p>
          ) : (
            <div className="grid gap-2">
              {data.recent_releases?.map((item) => (
                <Link
                  key={`${item.series_id}-${item.version}-${item.kind}`}
                  href={`/registry/${item.series_id}`}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2 text-sm hover:bg-muted"
                >
                  <span>
                    {item.name} · v{item.version} · {item.kind === "package" ? "芯片包" : "ONNX"}
                  </span>
                  <span className="text-xs text-muted-foreground">{item.active ? "当前版本" : "历史版本"}</span>
                </Link>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
