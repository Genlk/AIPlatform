"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { StatusBadge } from "@/components/status-badge";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { api, mediaUrl } from "@/lib/api";
import { formatTime } from "@/lib/labels";
import type { ConvertJob, Plugin } from "@/lib/types";

export default function ConvertDetailPage() {
  const params = useParams<{ id: string }>();
  const [job, setJob] = useState<ConvertJob | null>(null);
  const [plugins, setPlugins] = useState<Plugin[]>([]);
  const [log, setLog] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    api<Plugin[]>("/api/plugins").then(setPlugins).catch(() => setPlugins([]));
  }, []);

  useEffect(() => {
    let stop = false;
    let timer = 0;
    const load = async () => {
      try {
        const [nextJob, nextLog] = await Promise.all([
          api<ConvertJob>(`/api/convert-jobs/${params.id}`),
          api<{ text: string }>(`/api/convert-jobs/${params.id}/log`),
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

  if (error && !job) return <ErrorBlock message={error} />;
  if (!job) return <LoadingBlock label="正在读取转换任务" />;
  const plugin = plugins.find((item) => item.id === job.plugin_id);

  return (
    <div className="mx-auto grid max-w-4xl gap-5">
      <div>
        <Link href="/convert" className="text-xs text-muted-foreground hover:text-foreground">
          返回芯片转换
        </Link>
        <div className="mt-1 flex flex-wrap items-center gap-3">
          <h1 className="font-heading text-3xl tracking-tight">{plugin?.name ?? job.plugin_id}</h1>
          <StatusBadge status={job.status} />
        </div>
        <p className="mt-1 text-sm text-muted-foreground">{formatTime(job.created_at)}</p>
      </div>
      <div className="flex flex-wrap gap-2">
        {job.ready ? (
          <Button nativeButton={false} render={<a href={mediaUrl(`/api/convert-jobs/${job.id}/download`)} />}>
            下载转换包
          </Button>
        ) : null}
        {job.ready && job.job_id ? (
          <Button variant="outline" nativeButton={false} render={<Link href={`/training/${job.job_id}`} />}>
            回到训练并登记
          </Button>
        ) : null}
      </div>
      {job.error ? <p className="text-sm text-destructive">{job.error}</p> : null}
      <pre className="max-h-80 overflow-auto rounded-xl bg-[#241f1a] p-4 font-mono text-xs leading-5 text-[#f3efe6]">{log || "日志还是空的。"}</pre>
    </div>
  );
}
