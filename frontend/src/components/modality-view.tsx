"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { AnnotationPanel } from "@/components/annotation-panel";
import { Choice } from "@/components/choice";
import { MediaImport } from "@/components/media-import";
import { PageView } from "@/components/page-view";
import { Button } from "@/components/ui/button";
import { api, mediaUrl } from "@/lib/api";
import { categoryName, kindName } from "@/lib/labels";
import { useSession } from "@/lib/session";
import type { Dataset, VersionDetail } from "@/lib/types";

export function ModalityView({ dataset }: { dataset: Dataset }) {
  const router = useRouter();
  const { user } = useSession();
  const [current, setCurrent] = useState(dataset);
  const [version, setVersion] = useState(dataset.latest_version);
  const [detail, setDetail] = useState<VersionDetail | null>(null);
  const [error, setError] = useState("");
  const [handoff, setHandoff] = useState("");

  useEffect(() => {
    if (!version) return;
    let stop = false;
    api<VersionDetail>(`/api/datasets/${dataset.id}/versions/${version}`)
      .then((body) => {
        if (!stop) setDetail(body);
      })
      .catch((reason) => {
        if (!stop) setError(reason instanceof Error ? reason.message : "加载失败");
      });
    return () => {
      stop = true;
    };
  }, [dataset.id, version]);

  async function remove() {
    if (!window.confirm(`删除数据集「${dataset.name}」？版本文件会一并移除。`)) return;
    await api(`/api/datasets/${dataset.id}`, { method: "DELETE" });
    router.push("/datasets");
  }

  async function askExternal() {
    setHandoff("");
    try {
      await api(`/api/datasets/${dataset.id}/text-annotation`, { method: "POST", body: JSON.stringify({ annotator_id: "external" }) });
    } catch (reason) {
      setHandoff(reason instanceof Error ? reason.message : "外部标注器没有接入");
    }
  }

  const kind = dataset.kind || "image";
  if (kind === "page") return <PageView dataset={dataset} />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <Link href="/datasets" className="text-xs text-muted-foreground hover:text-foreground">
            返回数据集
          </Link>
          <h1 className="mt-1 font-heading text-3xl tracking-tight">{dataset.name}</h1>
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
            {kindName(kind)}
            {dataset.text_kind === "ocr" ? " · 图像文字" : dataset.text_kind === "document" ? " · 文档" : ""} · {dataset.description || "没有说明"}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {detail ? (
            <Button variant="outline" nativeButton={false} render={<a href={mediaUrl(`/api/datasets/${dataset.id}/versions/${detail.version}/coco`)} />}>
              下载标注
            </Button>
          ) : null}
          {dataset.text_kind === "ocr" ? null : (
            <Button variant="outline" nativeButton={false} render={<Link href={`/training?dataset=${dataset.id}`} />}>
              去训练
            </Button>
          )}
          <MediaImport kind={kind === "video" ? "video" : "text"} datasetId={dataset.id} trigger={<Button variant="outline">追加版本</Button>} onDone={() => window.location.reload()} />
          {user?.role === "admin" ? (
            <Button variant="destructive" onClick={remove}>
              删除
            </Button>
          ) : null}
        </div>
      </div>
      <p className="text-sm text-muted-foreground">
        {kind === "video"
          ? "视频和图像、文本共用同一套版本。训练可以选择逐帧检测与跟踪，或视频分类。"
          : dataset.text_kind === "ocr"
            ? "图像里的文字保存在这里，标注和训练仍走图像数据集上的 CVAT 与图像任务。"
            : "纯文本可以继续导入 JSONL，也可以送到 Label Studio。训练支持文本分类和序列标注。"}
      </p>
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <span className="text-muted-foreground">版本</span>
        <div className="w-48">
          <Choice
            value={String(version ?? "")}
            onChange={(value) => setVersion(Number(value))}
            options={(current.versions ?? []).map((item) => ({
            value: String(item.version),
            label: item.note ? `v${item.version} · ${item.note.slice(0, 8)}${item.note.length > 8 ? "…" : ""}` : `v${item.version}`,
          }))}
            placeholder="选择版本"
          />
        </div>
      </div>
      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      {version ? (
        <AnnotationPanel
          datasetId={dataset.id}
          version={version}
          kind={kind}
          textKind={dataset.text_kind}
          onChanged={() => {
            api<Dataset>(`/api/datasets/${dataset.id}`).then((body) => {
              setCurrent(body);
              if (body.latest_version) setVersion(body.latest_version);
            });
          }}
        />
      ) : null}
      {kind === "text" ? (
        <div className="grid gap-2 rounded-xl border border-border bg-card px-4 py-4 text-sm">
          <div className="font-heading text-lg">未接入的外部标注器</div>
          <p className="text-muted-foreground">
            {dataset.text_kind === "ocr"
              ? "图像文字不交给文本标注器。external 仍会明确拒绝。"
              : "Label Studio 在上面创建任务。名为 external 的适配器仍然拒绝，用来说明没有接入的实现不会编造标注。JSONL 导入保持可用。"}
          </p>
          <div>
            <Button variant="outline" onClick={askExternal}>
              查看接入说明
            </Button>
          </div>
          {handoff ? <p className="text-muted-foreground">{handoff}</p> : null}
        </div>
      ) : null}
      {detail && kind === "video" ? (
        <div className="grid gap-4">
          {detail.videos?.map((video) => (
            <article key={video.id} className="grid gap-2 rounded-xl border border-border bg-card p-4">
              <div className="text-sm">
                {video.file_name} · {video.width ?? "?"}×{video.height ?? "?"} · {video.fps ? `${video.fps} fps` : "帧率未填"}
              </div>
              {video.url ? <video className="max-h-64 w-full rounded-lg bg-muted" controls src={mediaUrl(video.url)} /> : null}
            </article>
          ))}
          <RecordList title="帧级跟踪" empty="没有跟踪">
            {(detail.tracks ?? []).map((track) => (
              <div key={track.id} className="text-sm">
                轨迹 {track.track_id ?? track.id} · {categoryName(detail.categories.find((item) => item.id === track.category_id)?.name ?? "")} · {track.frames.length} 帧
              </div>
            ))}
          </RecordList>
          <RecordList title="片段分类" empty="没有片段">
            {(detail.segments ?? []).map((segment) => (
              <div key={segment.id} className="text-sm">
                {segment.label || categoryName(detail.categories.find((item) => item.id === segment.category_id)?.name ?? "")} · {segment.start_sec}s – {segment.end_sec}s
              </div>
            ))}
          </RecordList>
        </div>
      ) : null}
      {detail && kind === "text" ? (
        <div className="grid gap-2">
          {(detail.documents ?? []).map((document) => (
            <article key={String(document.id)} className="rounded-xl border border-border bg-card px-4 py-3 text-sm">
              <div className="text-xs text-muted-foreground">{String(document.id)}</div>
              <p className="mt-1 whitespace-pre-wrap">{document.text}</p>
              <div className="mt-2 text-xs text-muted-foreground">
                {(document.labels ?? []).join("、")}
                {(document.spans ?? []).map((span) => ` · ${span.label}「${document.text.slice(span.start, span.end)}」`).join("")}
                {document.image ? ` · 图像 ${document.image}` : ""}
              </div>
            </article>
          ))}
          {(detail.document_count ?? 0) > (detail.documents?.length ?? 0) ? (
            <p className="text-xs text-muted-foreground">只显示前 {detail.documents?.length} 条，完整内容在下载的标注文件里。</p>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function RecordList({ title, empty, children }: { title: string; empty: string; children: React.ReactNode }) {
  const items = Array.isArray(children) ? children : [children];
  return (
    <section className="grid gap-2 rounded-xl border border-border bg-card px-4 py-3">
      <h2 className="font-heading text-lg">{title}</h2>
      {items.length === 0 ? <p className="text-sm text-muted-foreground">{empty}</p> : items}
    </section>
  );
}
