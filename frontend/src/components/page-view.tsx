"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState, type ReactNode } from "react";
import { Choice } from "@/components/choice";
import { MediaImport } from "@/components/media-import";
import { Button } from "@/components/ui/button";
import { api, mediaUrl } from "@/lib/api";
import { taskName } from "@/lib/labels";
import { useSession } from "@/lib/session";
import type { Dataset, PageExpression, PageGeometry, PageMark, Projection, VersionDetail } from "@/lib/types";

const PAGE_TASKS = ["page_preprocess", "layout_analysis", "script_recognition", "expression_recognition"];

export function PageView({ dataset }: { dataset: Dataset }) {
  const router = useRouter();
  const { user } = useSession();
  const [current, setCurrent] = useState(dataset);
  const [version, setVersion] = useState(dataset.latest_version);
  const [detail, setDetail] = useState<VersionDetail | null>(null);
  const [imageId, setImageId] = useState<number | null>(null);
  const [task, setTask] = useState(PAGE_TASKS[0]);
  const [projection, setProjection] = useState<Projection | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!version) return;
    let stop = false;
    api<VersionDetail>(`/api/datasets/${dataset.id}/versions/${version}`)
      .then((body) => {
        if (stop) return;
        setDetail(body);
        setImageId((currentId) => currentId ?? body.images[0]?.id ?? null);
      })
      .catch((reason) => {
        if (!stop) setError(reason instanceof Error ? reason.message : "加载失败");
      });
    return () => {
      stop = true;
    };
  }, [dataset.id, version]);

  useEffect(() => {
    if (!version) return;
    let stop = false;
    api<Projection>(`/api/datasets/${dataset.id}/versions/${version}/projection?task=${task}`)
      .then((body) => {
        if (!stop) setProjection(body);
      })
      .catch((reason) => {
        if (!stop) setError(reason instanceof Error ? reason.message : "投影失败");
      });
    return () => {
      stop = true;
    };
  }, [dataset.id, version, task]);

  async function remove() {
    if (!window.confirm(`删除数据集「${dataset.name}」？版本文件会一并移除。`)) return;
    await api(`/api/datasets/${dataset.id}`, { method: "DELETE" });
    router.push("/datasets");
  }

  const image = detail?.images.find((item) => item.id === imageId) ?? detail?.images[0];
  const marks = (detail?.annotations ?? []).filter((item) => item.image_id === image?.id);
  const page = (detail?.pages ?? []).find((item) => item.image_id === image?.id);
  const expressions = (detail?.expressions ?? []).filter((item) => item.image_id === image?.id);

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <Link href="/datasets" className="text-xs text-muted-foreground hover:text-foreground">
            返回数据集
          </Link>
          <h1 className="mt-1 font-heading text-3xl tracking-tight">{current.name}</h1>
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">页面 · {current.description || "没有说明"}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          {detail ? (
            <Button variant="outline" nativeButton={false} render={<a href={mediaUrl(`/api/datasets/${dataset.id}/versions/${detail.version}/coco`)} />}>
              下载标注
            </Button>
          ) : null}
          {user?.role === "annotator" ? null : (
            <Button variant="outline" nativeButton={false} render={<Link href={`/training?dataset=${dataset.id}`} />}>
              去训练
            </Button>
          )}
          <MediaImport
            kind="page"
            datasetId={dataset.id}
            trigger={<Button variant="outline">追加版本</Button>}
            onDone={() => window.location.reload()}
          />
          {user?.role === "admin" ? (
            <Button variant="destructive" onClick={remove}>
              删除
            </Button>
          ) : null}
        </div>
      </div>
      <p className="text-sm text-muted-foreground">
        这里只查看页边、版面、文本行和表达式标注。训练、门禁、导出和芯片转换仍使用原来的入口。
      </p>
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <span className="text-muted-foreground">版本</span>
        <div className="w-56">
          <Choice
            value={String(version ?? "")}
            onChange={(value) => {
              setVersion(Number(value));
              setImageId(null);
            }}
            options={(current.versions ?? []).map((item) => ({
              value: String(item.version),
              label: item.note ? `v${item.version} · ${item.note.slice(0, 12)}` : `v${item.version}`,
            }))}
            placeholder="选择版本"
          />
        </div>
      </div>
      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      {detail ? (
        <div className="flex gap-2 overflow-x-auto pb-1">
          {detail.images.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setImageId(item.id)}
              className={`w-24 shrink-0 overflow-hidden rounded-lg border ${item.id === image?.id ? "border-primary" : "border-border"}`}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={mediaUrl(item.url)} alt={item.file_name} className="aspect-square w-full object-cover" />
              <span className="block truncate px-1 py-1 text-left text-[11px] text-muted-foreground">{item.file_name.split("/").pop()}</span>
            </button>
          ))}
        </div>
      ) : null}
      {image ? (
        <div className="grid gap-3 md:grid-cols-2">
          <article className="rounded-xl border border-border bg-card p-4 text-sm">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={mediaUrl(image.url)} alt={image.file_name} className="max-h-80 w-full rounded-lg bg-muted object-contain" />
          </article>
          <div className="grid content-start gap-3">
            <Record title="页边" empty="这张图没有页边目标">
              {page ? <QuadLine page={page} /> : null}
            </Record>
            <Record title="版面区域" empty="这张图没有版面区域">
              {marks.filter((item) => item.role).map((item) => (
                <RegionLine key={item.id} mark={item} />
              ))}
            </Record>
            <Record title="文本行" empty="这张图没有文本行">
              {marks.filter((item) => item.text).map((item) => (
                <p key={item.id}>
                  {item.text} · {item.script === "handwritten" ? "手写" : "印刷"} · {item.lang} · 框 {formatBox(item.bbox)}
                </p>
              ))}
            </Record>
            <Record title="表达式" empty="这张图没有表达式">
              {expressions.map((item) => (
                <ExpressionLine key={item.id} item={item} />
              ))}
            </Record>
          </div>
        </div>
      ) : null}
      <section className="grid gap-2 rounded-xl border border-border bg-card px-4 py-3 text-sm">
        <div className="flex flex-wrap items-end gap-3">
          <div className="w-56">
            <Choice
              value={task}
              onChange={setTask}
              options={PAGE_TASKS.map((item) => ({ value: item, label: taskName(item) }))}
              placeholder="选择任务"
            />
          </div>
          <span className="text-muted-foreground">任务视图只过滤标注，不改原文件。</span>
        </div>
        {projection ? (
          <div className="grid gap-1">
            <div>
              保留 {projection.summary.annotations_out} / {projection.summary.annotations_in} 条，丢弃 {projection.summary.dropped}
            </div>
            {projection.summary.notes.map((note) => (
              <p key={note} className="text-muted-foreground">
                {note}
              </p>
            ))}
          </div>
        ) : null}
      </section>
    </div>
  );
}

function QuadLine({ page }: { page: PageGeometry }) {
  const corners = [];
  for (let index = 0; index < page.quad.length; index += 2) {
    corners.push(`${page.quad[index]},${page.quad[index + 1]}`);
  }
  return (
    <p>
      四角 {corners.join(" · ")}
      {page.shadow?.length ? ` · 阴影 ${page.shadow.length} 块` : " · 无阴影"}
    </p>
  );
}

function RegionLine({ mark }: { mark: PageMark }) {
  return (
    <p>
      {mark.role} · 顺序 {mark.reading_order ?? "—"} · 栏 {mark.column_id ?? "—"}
      {mark.parent_id ? ` · 父级 ${mark.parent_id}` : ""} · 框 {formatBox(mark.bbox)}
    </p>
  );
}

function ExpressionLine({ item }: { item: PageExpression }) {
  const structure =
    item.kind === "formula"
      ? item.latex
      : item.kind === "vertical"
        ? `${item.vertical?.operands?.join(",")} ${item.vertical?.operator} → ${item.vertical?.result}`
        : item.expression?.op;
  return (
    <p>
      {item.kind} · {structure} · 符号 {(item.tokens ?? []).join(" ")}
    </p>
  );
}

function Record({ title, empty, children }: { title: string; empty: string; children: ReactNode }) {
  const items = Array.isArray(children) ? children.filter(Boolean) : children ? [children] : [];
  return (
    <section className="grid gap-1 rounded-xl border border-border bg-card px-4 py-3 text-sm">
      <h2 className="font-heading text-lg">{title}</h2>
      {items.length === 0 ? <p className="text-muted-foreground">{empty}</p> : items}
    </section>
  );
}

function formatBox(box?: number[]) {
  if (!box || box.length < 4) return "—";
  return box.map((value) => Number(value).toFixed(0)).join(",");
}
