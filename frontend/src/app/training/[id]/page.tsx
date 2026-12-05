"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { MetricChart } from "@/components/metric-chart";
import { StatusBadge } from "@/components/status-badge";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { api, mediaUrl } from "@/lib/api";
import { formatBytes, formatTime, taskName } from "@/lib/labels";
import type { TrainJob } from "@/lib/types";

export default function TrainingDetailPage() {
  const params = useParams<{ id: string }>();
  const [job, setJob] = useState<TrainJob | null>(null);
  const [log, setLog] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let stop = false;
    let timer = 0;
    const load = async () => {
      try {
        const [nextJob, nextLog] = await Promise.all([
          api<TrainJob>(`/api/jobs/${params.id}`),
          api<{ text: string }>(`/api/jobs/${params.id}/log`),
        ]);
        if (stop) return;
        setJob(nextJob);
        setLog(nextLog.text);
        if (nextJob.status === "queued" || nextJob.status === "running") {
          timer = window.setTimeout(load, 2000);
        }
      } catch (reason) {
        if (!stop) setError(reason instanceof Error ? reason.message : "加载失败");
      }
    };
    load();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [params.id]);

  async function cancel() {
    const next = await api<TrainJob>(`/api/jobs/${params.id}/cancel`, { method: "POST" });
    setJob(next);
  }

  if (error && !job) return <ErrorBlock message={error} />;
  if (!job) return <LoadingBlock label="正在读取训练任务" />;

  return (
    <div className="mx-auto grid max-w-4xl gap-5">
      <div>
        <Link href="/training" className="text-xs text-muted-foreground hover:text-foreground">
          返回训练
        </Link>
        <div className="mt-1 flex flex-wrap items-center gap-3">
          <h1 className="font-heading text-3xl tracking-tight">{taskName(job.task)}</h1>
          <StatusBadge status={job.status} />
        </div>
        <p className="mt-1 text-sm text-muted-foreground">
          {job.dataset_name} · v{job.version} · {job.framework} · {formatTime(job.created_at)}
        </p>
      </div>
      <div className="flex flex-wrap gap-2">
        {job.status === "queued" || job.status === "running" ? (
          <Button variant="outline" onClick={cancel}>
            取消
          </Button>
        ) : null}
        {job.artifact_id ? (
          <>
            <Button nativeButton={false} render={<a href={mediaUrl(`/api/artifacts/${job.artifact_id}/download`)} />}>下载 ONNX</Button>
            <Button variant="outline" nativeButton={false} render={<Link href={`/convert?artifact=${job.artifact_id}`} />}>
              去做芯片转换
            </Button>
          </>
        ) : null}
      </div>
      {job.error ? <p className="text-sm text-destructive">{job.error}</p> : null}
      {job.artifact_id ? <p className="text-xs text-muted-foreground">产物大小 {formatBytes(job.artifact_size)}</p> : null}
      <MetricChart metrics={job.metrics} />
      <pre className="max-h-80 overflow-auto rounded-xl bg-[#241f1a] p-4 font-mono text-xs leading-5 text-[#f3efe6]">{log || "日志还是空的。"}</pre>
    </div>
  );
}
