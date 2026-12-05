"use client";

import { useCallback, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { annotationStatusName, formatTime } from "@/lib/labels";
import { useSession } from "@/lib/session";
import type { AnnotationService, AnnotationTask } from "@/lib/types";

export function AnnotationPanel({
  datasetId,
  version,
  kind,
  onChanged,
}: {
  datasetId: string;
  version: number;
  kind: string;
  onChanged?: () => void;
}) {
  const { user } = useSession();
  const canWrite = user?.role === "admin" || user?.role === "member";
  const [service, setService] = useState<AnnotationService | null>(null);
  const [tasks, setTasks] = useState<AnnotationTask[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");

  const load = useCallback(() => {
    Promise.all([
      api<AnnotationService>("/api/annotation/status"),
      api<AnnotationTask[]>(`/api/annotation-tasks?dataset_id=${datasetId}`),
    ])
      .then(([status, rows]) => {
        setService(status);
        setTasks(rows);
      })
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载标注任务失败"));
  }, [datasetId]);

  useEffect(load, [load]);

  async function run(label: string, action: () => Promise<void>) {
    setBusy(label);
    setError("");
    try {
      await action();
      load();
      onChanged?.();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "操作失败");
    } finally {
      setBusy("");
    }
  }

  const reachable = Boolean(service?.reachable);

  return (
    <section className="grid gap-3 rounded-xl border border-border bg-card px-4 py-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="font-heading text-lg">标注</h2>
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
            {reachable
              ? "标注画在外部标注服务里。任务或作业完成后，平台会导出并冻结一个新版本。"
              : "当前没有连上标注服务。可以先做一次演练冻结，确认回写；真正画框需要把标注服务和平台一起启动。"}
          </p>
        </div>
        {canWrite ? (
          <Button
            disabled={Boolean(busy)}
            onClick={() =>
              run("create", () =>
                api(`/api/datasets/${datasetId}/annotation-tasks`, {
                  method: "POST",
                  body: JSON.stringify({ version, mode: reachable ? "" : "simulate" }),
                }),
              )
            }
          >
            {busy === "create" ? "正在创建" : reachable ? "创建标注任务" : "创建演练任务"}
          </Button>
        ) : (
          <p className="text-xs text-muted-foreground">标注员可以打开已有任务，创建和冻结需要成员或管理员。</p>
        )}
      </div>
      {service && !service.webhook_configured && reachable ? (
        <p className="text-xs text-muted-foreground">自动回调还没配齐。标注完成后用「手动导出并冻结」。</p>
      ) : null}
      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      {tasks.length === 0 ? <p className="text-sm text-muted-foreground">这个数据集还没有标注任务。</p> : null}
      <div className="grid gap-2">
        {tasks.map((task) => (
          <div key={task.id} className="grid gap-2 rounded-lg border border-border px-3 py-3 text-sm md:grid-cols-[minmax(0,1fr)_auto] md:items-center">
            <div>
              <div>
                v{task.version} · {annotationStatusName(task.status)} · {task.mode === "simulate" ? "演练" : "标注服务"}
                {task.result_version ? ` · 已写入 v${task.result_version}` : ""}
              </div>
              <div className="mt-1 text-xs text-muted-foreground">{formatTime(task.created_at)}</div>
              {task.webhook_note ? <p className="mt-1 text-xs text-muted-foreground">{task.webhook_note}</p> : null}
              {task.error ? <p className="mt-1 text-xs text-destructive">{task.error}</p> : null}
            </div>
            <div className="flex flex-wrap gap-2">
              {task.cvat_url ? (
                <Button size="sm" variant="outline" nativeButton={false} render={<a href={task.cvat_url} target="_blank" rel="noreferrer" />}>
                  打开标注任务
                </Button>
              ) : null}
              {canWrite && task.mode === "live" ? (
                <Button size="sm" variant="outline" disabled={Boolean(busy)} onClick={() => run(task.id + "refresh", () => api(`/api/annotation-tasks/${task.id}/refresh`, { method: "POST" }))}>
                  刷新状态
                </Button>
              ) : null}
              {canWrite && task.mode === "live" ? (
                <Button size="sm" variant="outline" disabled={Boolean(busy)} onClick={() => run(task.id + "sync", () => api(`/api/annotation-tasks/${task.id}/sync`, { method: "POST" }))}>
                  手动导出并冻结
                </Button>
              ) : null}
              {canWrite && (task.mode === "simulate" || !reachable) ? (
                <Button size="sm" variant="outline" disabled={Boolean(busy)} onClick={() => run(task.id + "sim", () => api(`/api/annotation-tasks/${task.id}/simulate`, { method: "POST" }))}>
                  演练冻结
                </Button>
              ) : null}
            </div>
          </div>
        ))}
      </div>
      {kind === "video" ? <p className="text-xs text-muted-foreground">视频会连同帧级跟踪和片段标签一起版本化。这一阶段不训练视频。</p> : null}
    </section>
  );
}
