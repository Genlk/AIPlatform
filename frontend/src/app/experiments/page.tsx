"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { GateBadge, StatusBadge } from "@/components/status-badge";
import { EmptyBlock, ErrorBlock, LoadingBlock } from "@/components/states";
import { api } from "@/lib/api";
import { formatTime, metricName, taskName } from "@/lib/labels";
import type { TrainJob } from "@/lib/types";

export default function ExperimentsPage() {
  const [rows, setRows] = useState<TrainJob[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<TrainJob[]>("/api/experiments")
      .then(setRows)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!rows) return <LoadingBlock label="正在读取实验记录" />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">实验</h1>
        <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
          每次训练都留下数据集版本、任务、框架、超参、指标和产物。评估通过后才能导出，导出后才能登记到模型库。
        </p>
      </div>
      {rows.length === 0 ? (
        <EmptyBlock title="还没有实验" body="去训练页选一个图像任务。提交后，这条记录会出现在这里。" />
      ) : (
        <div className="grid gap-2">
          {rows.map((job) => {
            const last = job.metrics.length ? job.metrics[job.metrics.length - 1] : undefined;
            const summary = last
              ? Object.entries(last)
                  .filter(([key]) => key !== "epoch" && key !== "epochs")
                  .map(([key, value]) => `${metricName(key)} ${value}`)
                  .join(" · ")
              : "还没有指标";
            const hyper = job.hyperparameters ?? job.config;
            return (
              <Link key={job.id} href={`/training/${job.id}`} className="rounded-xl border border-border bg-card px-4 py-3 hover:bg-muted">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-medium">
                    {taskName(job.task)} · {job.dataset_name} · v{job.version}
                  </span>
                  <span className="flex items-center gap-2">
                    <GateBadge status={job.gate_status} />
                    <StatusBadge status={job.status} />
                  </span>
                </div>
                <div className="mt-1 text-xs text-muted-foreground">
                  {job.framework} · 轮次 {String(hyper.epochs ?? "—")} · 学习率 {String(hyper.learning_rate ?? "—")} ·{" "}
                  {job.task === "text_classification" || job.task === "sequence_labeling" ? "序列长度" : "边长"}{" "}
                  {String(
                    job.task === "text_classification" || job.task === "sequence_labeling"
                      ? (hyper.max_len ?? hyper.image_size ?? "—")
                      : (hyper.image_size ?? "—"),
                  )}{" "}
                  · {formatTime(job.created_at)}
                </div>
                <div className="mt-1 text-xs text-muted-foreground">
                  {summary}
                  {job.exported ? " · 已导出" : job.gate_status === "passed" ? " · 可导出" : ""}
                </div>
              </Link>
            );
          })}
        </div>
      )}
    </div>
  );
}
