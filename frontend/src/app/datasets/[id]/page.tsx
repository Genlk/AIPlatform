"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { AnnotationPanel } from "@/components/annotation-panel";
import { AnnotationStage } from "@/components/annotation-stage";
import { Choice } from "@/components/choice";
import { ImportDialog } from "@/components/import-dialog";
import { ModalityView } from "@/components/modality-view";
import { EmptyBlock, ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, mediaUrl } from "@/lib/api";
import { categoryName, formatTime, taskName } from "@/lib/labels";
import { useSession } from "@/lib/session";
import type { Annotation, Dataset, Projection, VersionDetail } from "@/lib/types";

const TASKS = ["detection", "segmentation", "classification", "keypoints", "line_detection"];

function versionLabel(item: { version: number; note: string }) {
  const note = item.note.replace(/\s+/g, " ").trim();
  const short = note.length > 8 ? `${note.slice(0, 8)}…` : note;
  return short ? `v${item.version} · ${short}` : `v${item.version}`;
}

export default function DatasetDetailPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const { user } = useSession();
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [version, setVersion] = useState<number | null>(null);
  const [detail, setDetail] = useState<VersionDetail | null>(null);
  const [imageId, setImageId] = useState<number | null>(null);
  const [annotations, setAnnotations] = useState<Annotation[]>([]);
  const [task, setTask] = useState("detection");
  const [projection, setProjection] = useState<Projection | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let stop = false;
    api<Dataset>(`/api/datasets/${params.id}`)
      .then((body) => {
        if (stop) return;
        setDataset(body);
        setVersion(body.latest_version);
      })
      .catch((reason) => {
        if (!stop) setError(reason instanceof Error ? reason.message : "加载失败");
      });
    return () => {
      stop = true;
    };
  }, [params.id]);

  useEffect(() => {
    if (!version || (dataset?.kind && dataset.kind !== "image")) return;
    let stop = false;
    api<VersionDetail>(`/api/datasets/${params.id}/versions/${version}`)
      .then((body) => {
        if (stop) return;
        setDetail(body);
        setImageId((current) => current ?? body.images[0]?.id ?? null);
      })
      .catch((reason) => {
        if (!stop) setError(reason instanceof Error ? reason.message : "加载失败");
      });
    return () => {
      stop = true;
    };
  }, [params.id, version, dataset?.kind]);

  useEffect(() => {
    if (!version || imageId == null || (dataset?.kind && dataset.kind !== "image")) return;
    let stop = false;
    api<{ annotations: Annotation[] }>(`/api/datasets/${params.id}/versions/${version}/images/${imageId}`)
      .then((body) => {
        if (!stop) setAnnotations(body.annotations);
      })
      .catch((reason) => {
        if (!stop) setError(reason instanceof Error ? reason.message : "加载失败");
      });
    return () => {
      stop = true;
    };
  }, [params.id, version, imageId, dataset?.kind]);

  useEffect(() => {
    if (!version || (dataset?.kind && dataset.kind !== "image")) return;
    let stop = false;
    api<Projection>(`/api/datasets/${params.id}/versions/${version}/projection?task=${task}`)
      .then((body) => {
        if (!stop) setProjection(body);
      })
      .catch((reason) => {
        if (!stop) setError(reason instanceof Error ? reason.message : "投影失败");
      });
    return () => {
      stop = true;
    };
  }, [params.id, version, task, dataset?.kind]);

  async function remove() {
    if (!dataset || !window.confirm(`删除数据集「${dataset.name}」？版本文件会一并移除。`)) return;
    await api(`/api/datasets/${dataset.id}`, { method: "DELETE" });
    router.push("/datasets");
  }

  if (error && !dataset) return <ErrorBlock message={error} />;
  if (!dataset) return <LoadingBlock label="正在读取版本" />;
  if (dataset.kind && dataset.kind !== "image") return <ModalityView dataset={dataset} />;
  if (!detail) return <LoadingBlock label="正在读取版本" />;
  if (detail.images.length === 0) {
    return <EmptyBlock title="这个版本没有图片" body="导入时需要带上 COCO 里引用的图片文件。" />;
  }
  if (imageId == null) return <LoadingBlock label="正在读取图片" />;

  const image = detail.images.find((item) => item.id === imageId) ?? detail.images[0];
  const projected = projection?.coco.annotations.filter((item) => item.image_id === image?.id) ?? [];

  function downloadProjection() {
    if (!projection) return;
    const blob = new Blob([JSON.stringify(projection.coco, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${task}-v${detail?.version}.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <Link href="/datasets" className="text-xs text-muted-foreground hover:text-foreground">
            返回数据集
          </Link>
          <h1 className="mt-1 font-heading text-3xl tracking-tight">{dataset.name}</h1>
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">{dataset.description || "没有说明"}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" nativeButton={false} render={<a href={mediaUrl(`/api/datasets/${dataset.id}/versions/${detail.version}/coco`)} />}>
            下载 COCO
          </Button>
          <ImportDialog datasetId={dataset.id} trigger={<Button variant="outline">追加版本</Button>} onDone={() => window.location.reload()} />
          {user?.role !== "annotator" ? (
            <Button variant="outline" nativeButton={false} render={<Link href={`/training?dataset=${dataset.id}`} />}>
              用此数据训练
            </Button>
          ) : null}
          {user?.role === "admin" ? (
            <Button variant="destructive" onClick={remove}>
              删除
            </Button>
          ) : null}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3 text-sm">
        <span className="text-muted-foreground">版本</span>
        <div className="w-48">
          <Choice
            value={String(detail.version)}
            onChange={(value) => {
              setVersion(Number(value));
              setImageId(null);
            }}
            options={(dataset.versions ?? []).map((item) => ({ value: String(item.version), label: versionLabel(item) }))}
            placeholder="选择版本"
          />
        </div>
        <span className="text-muted-foreground">
          {detail.image_count} 张图片 · {detail.annotation_count} 条标注 · {detail.category_count} 个类别
        </span>
      </div>

      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      <AnnotationPanel
        datasetId={dataset.id}
        version={detail.version}
        kind="image"
        onChanged={() => {
          api<Dataset>(`/api/datasets/${dataset.id}`).then((body) => {
            setDataset(body);
            if (body.latest_version && body.latest_version !== detail.version) {
              setVersion(body.latest_version);
              setImageId(null);
            }
          });
        }}
      />

      <Tabs defaultValue="browse">
        <TabsList>
          <TabsTrigger value="browse">浏览标注</TabsTrigger>
          <TabsTrigger value="project">任务视图</TabsTrigger>
          <TabsTrigger value="versions">版本记录</TabsTrigger>
        </TabsList>
        <TabsContent value="browse" className="grid gap-4">
          <div className="flex gap-2 overflow-x-auto pb-1">
            {detail.images.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setImageId(item.id)}
                className={`w-24 shrink-0 overflow-hidden rounded-lg border ${item.id === image?.id ? "border-primary" : "border-border"}`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={mediaUrl(item.url)} alt={item.file_name} className="aspect-[4/3] w-full object-cover" />
                <span className="block truncate px-1 py-1 text-left text-[11px] text-muted-foreground">{item.file_name.split("/").pop()}</span>
              </button>
            ))}
          </div>
          {image ? <AnnotationStage image={image} annotations={annotations} categories={detail.categories} /> : null}
        </TabsContent>
        <TabsContent value="project" className="grid gap-4">
          <div className="flex flex-wrap items-end gap-3">
            <div className="w-56">
              <Choice
                value={task}
                onChange={setTask}
                options={TASKS.map((item) => ({ value: item, label: taskName(item) }))}
                placeholder="选择任务"
              />
            </div>
            <Button variant="outline" onClick={downloadProjection} disabled={!projection}>
              下载任务视图
            </Button>
          </div>
          {projection ? (
            <div className="grid gap-2 rounded-xl border border-border bg-card px-4 py-3 text-sm">
              <div>
                保留 {projection.summary.annotations_out} / {projection.summary.annotations_in} 条，派生框 {projection.summary.derived_bbox}，丢弃 {projection.summary.dropped}
              </div>
              {projection.summary.notes.map((note) => (
                <p key={note} className="text-muted-foreground">
                  {note}
                </p>
              ))}
            </div>
          ) : null}
          {image ? <AnnotationStage image={image} annotations={projected} categories={detail.categories} /> : null}
          <p className="text-xs text-muted-foreground">虚线框表示这个框不是原始标注，而是从更丰富的几何派生出来的。</p>
        </TabsContent>
        <TabsContent value="versions" className="grid gap-2">
          {(dataset.versions ?? []).map((item) => (
            <div key={item.version} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-card px-3 py-2 text-sm">
              <span>
                v{item.version} · {item.note || "无备注"} · {item.image_count} 张图片
              </span>
              <span className="text-xs text-muted-foreground">{formatTime(item.created_at)}</span>
            </div>
          ))}
          <div className="text-xs text-muted-foreground">
            类别：{detail.categories.map((item) => categoryName(item.name)).join("、")}
          </div>
        </TabsContent>
      </Tabs>
    </div>
  );
}
