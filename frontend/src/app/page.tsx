"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { StatusBadge } from "@/components/status-badge";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { formatTime, taskName } from "@/lib/labels";
import type { Overview } from "@/lib/types";

const STEPS = [
  ["数据集", "一份 COCO，可选折线"],
  ["任务", "按任务过滤或派生几何"],
  ["训练", "适配器导出 ONNX"],
  ["转换", "插件打成芯片侧的包"],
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
    ["ONNX 产物", data.artifacts],
    ["转换任务", data.convert_jobs],
  ];

  return (
    <div className="mx-auto grid max-w-6xl gap-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs tracking-[0.18em] text-primary">KMLOPS</p>
          <h1 className="mt-1 font-heading text-3xl tracking-tight md:text-4xl">一份标注，训练到可部署的 ONNX</h1>
          <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
            在笔记本或几台机器上管理数据集、选择任务、用可替换的训练框架导出 ONNX，再按插件转换到不同芯片。示例数据已经放在库里。
          </p>
        </div>
        <div className="flex gap-2">
          {data.sample_dataset_id ? (
            <Button variant="outline" nativeButton={false} render={<Link href={`/datasets/${data.sample_dataset_id}`} />}>
              打开示例数据
            </Button>
          ) : null}
          <Button nativeButton={false} render={<Link href="/training" />}>开始训练</Button>
        </div>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {stats.map(([label, value]) => (
          <Card key={String(label)}>
            <CardHeader>
              <CardTitle className="text-sm text-muted-foreground">{label}</CardTitle>
            </CardHeader>
            <CardContent className="font-mono text-3xl">{value}</CardContent>
          </Card>
        ))}
      </div>

      <div className="grid gap-3 md:grid-cols-4">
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
            <p className="text-sm text-muted-foreground">还没有训练任务。从示例数据跑一次图像分类，就能得到 ONNX。</p>
          ) : (
            <div className="grid gap-2">
              {data.recent_jobs.map((job) => (
                <Link key={job.id} href={`/training/${job.id}`} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2 text-sm hover:bg-muted">
                  <span>
                    {taskName(job.task)} · {job.dataset_name || "数据集"} · v{job.version}
                  </span>
                  <span className="flex items-center gap-2">
                    <span className="text-xs text-muted-foreground">{formatTime(job.created_at)}</span>
                    <StatusBadge status={job.status} />
                  </span>
                </Link>
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
