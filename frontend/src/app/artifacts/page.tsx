"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { EmptyBlock, ErrorBlock, LoadingBlock } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api, mediaUrl } from "@/lib/api";
import { categoryName, formatBytes, formatTime, taskName } from "@/lib/labels";
import type { Artifact } from "@/lib/types";

export default function ArtifactsPage() {
  const [rows, setRows] = useState<Artifact[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<Artifact[]>("/api/artifacts")
      .then(setRows)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!rows) return <LoadingBlock label="正在读取产物" />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">产物</h1>
        <p className="mt-1 text-sm text-muted-foreground">训练和部署的边界是 ONNX。没有通过评估并导出之前，文件不能下载，也不能拿去转换。</p>
      </div>
      {rows.length === 0 ? (
        <EmptyBlock title="还没有 ONNX" body="先完成一次训练。成功后模型会出现在这里，也可以直接下载。" />
      ) : (
        <div className="grid gap-3">
          {rows.map((artifact) => (
            <div key={artifact.id} className="rounded-xl border border-border bg-card px-4 py-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-medium">
                    {taskName(artifact.task)} · {artifact.framework}
                  </div>
                  <div className="text-xs text-muted-foreground">
                    {artifact.dataset_name} · v{artifact.version} · {formatBytes(artifact.size_bytes)} · {formatTime(artifact.created_at)}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant={artifact.released ? "default" : "secondary"}>{artifact.released ? "已导出" : "未导出"}</Badge>
                  {artifact.released ? (
                    <>
                      <Button size="sm" variant="outline" nativeButton={false} render={<a href={mediaUrl(`/api/artifacts/${artifact.id}/download`)} />}>
                        下载
                      </Button>
                      <Button size="sm" nativeButton={false} render={<Link href={`/convert?artifact=${artifact.id}`} />}>
                        转换
                      </Button>
                    </>
                  ) : (
                    <Button size="sm" variant="outline" nativeButton={false} render={<Link href={`/training/${artifact.job_id}`} />}>
                      去评估
                    </Button>
                  )}
                </div>
              </div>
              <div className="mt-2 text-xs text-muted-foreground">
                输入 {artifact.image_size ?? "?"}×{artifact.image_size ?? "?"} RGB · 输出 {artifact.outputs.join("、") || "—"} · 类别{" "}
                {artifact.classes.map((item) => categoryName(item.name)).join("、") || "—"}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
