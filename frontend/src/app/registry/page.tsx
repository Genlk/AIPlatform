"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { EmptyBlock, ErrorBlock, LoadingBlock } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { api } from "@/lib/api";
import { formatTime, releaseKindName, taskName } from "@/lib/labels";
import type { ModelSeries } from "@/lib/types";

export default function RegistryPage() {
  const [rows, setRows] = useState<ModelSeries[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<ModelSeries[]>("/api/registry")
      .then(setRows)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!rows) return <LoadingBlock label="正在读取模型库" />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">模型库</h1>
        <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
          通过评估并导出的 ONNX，以及之后的芯片转换包，按名称登记成版本。当前版本可以回退到更早的一版，历史文件仍可下载。
        </p>
      </div>
      {rows.length === 0 ? (
        <EmptyBlock title="还没有登记的模型" body="完成训练、通过门禁并导出后，在训练详情里登记。" />
      ) : (
        <div className="grid gap-2">
          {rows.map((series) => (
            <Link key={series.id} href={`/registry/${series.id}`} className="rounded-xl border border-border bg-card px-4 py-3 hover:bg-muted">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium">{series.name}</span>
                <Badge>当前 v{series.active_version || "—"}</Badge>
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                {taskName(series.task)} · {series.version_count} 个版本
                {series.active ? ` · ${releaseKindName(series.active.kind)}` : ""} · {formatTime(series.created_at)}
              </div>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
