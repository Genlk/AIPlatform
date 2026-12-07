"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { ImportDialog } from "@/components/import-dialog";
import { MediaImport } from "@/components/media-import";
import { EmptyBlock, ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { formatTime, kindName } from "@/lib/labels";
import type { Dataset } from "@/lib/types";

export default function DatasetsPage() {
  const router = useRouter();
  const [rows, setRows] = useState<Dataset[] | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    setError("");
    api<Dataset[]>("/api/datasets")
      .then(setRows)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }, []);

  useEffect(load, [load]);

  if (error) return <ErrorBlock message={error} onRetry={load} />;
  if (!rows) return <LoadingBlock label="正在读取数据集" />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-heading text-3xl tracking-tight">数据集</h1>
          <p className="mt-1 text-sm text-muted-foreground">图像、视频、文本和页面放在同一份目录里。训练按数据种类选择任务，不改原始标注。</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <ImportDialog trigger={<Button>导入图像</Button>} onDone={(dataset) => router.push(`/datasets/${dataset.id}`)} />
          <MediaImport kind="video" trigger={<Button variant="outline">导入视频</Button>} onDone={(dataset) => router.push(`/datasets/${dataset.id}`)} />
          <MediaImport kind="text" trigger={<Button variant="outline">导入文本</Button>} onDone={(dataset) => router.push(`/datasets/${dataset.id}`)} />
          <MediaImport kind="page" trigger={<Button variant="outline">导入页面</Button>} onDone={(dataset) => router.push(`/datasets/${dataset.id}`)} />
          <Button
            variant="outline"
            onClick={() => {
              void api<Dataset>("/api/datasets/sample-video", { method: "POST" })
                .then((dataset) => router.push(`/datasets/${dataset.id}`))
                .catch((reason) => setError(reason instanceof Error ? reason.message : "无法载入示例短片"));
            }}
          >
            示例短片
          </Button>
          <Button
            variant="outline"
            onClick={() => {
              void api<Dataset>("/api/datasets/sample-text", { method: "POST" })
                .then((dataset) => router.push(`/datasets/${dataset.id}`))
                .catch((reason) => setError(reason instanceof Error ? reason.message : "无法载入示例短文"));
            }}
          >
            示例短文
          </Button>
          <Button
            variant="outline"
            onClick={() => {
              void api<Dataset>("/api/datasets/sample-page", { method: "POST" })
                .then((dataset) => router.push(`/datasets/${dataset.id}`))
                .catch((reason) => setError(reason instanceof Error ? reason.message : "无法载入示例页面"));
            }}
          >
            示例页面
          </Button>
        </div>
      </div>
      {rows.length === 0 ? (
        <EmptyBlock title="还没有数据集" body="导入 COCO 压缩包，或载入内置的常见物体示例。" />
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          {rows.map((dataset) => (
            <Card key={dataset.id}>
              <CardHeader>
                <CardTitle className="flex items-center justify-between gap-2">
                  <span>{dataset.name}</span>
                  <span className="text-xs font-normal text-muted-foreground">{kindName(dataset.kind || "image")}</span>
                </CardTitle>
              </CardHeader>
              <CardContent className="grid gap-3">
                <p className="text-sm text-muted-foreground">{dataset.description || "没有说明"}</p>
                <div className="grid grid-cols-3 gap-2 text-sm">
                  <Count
                    label={dataset.kind === "video" ? "视频" : dataset.kind === "text" ? "文档" : dataset.kind === "page" ? "页面" : "图片"}
                    value={dataset.image_count}
                  />
                  <Count label="标注" value={dataset.annotation_count} />
                  <Count label="版本" value={dataset.version_count} />
                </div>
                <div className="flex items-center justify-between text-xs text-muted-foreground">
                  <span>{formatTime(dataset.created_at)}</span>
                  <Button size="sm" variant="outline" nativeButton={false} render={<Link href={`/datasets/${dataset.id}`} />}>
                    打开
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}

function Count({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded-lg bg-muted px-2 py-2">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="font-mono">{value}</div>
    </div>
  );
}
