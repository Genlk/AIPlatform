"use client";

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { api, ApiError } from "@/lib/api";
import type { Dataset } from "@/lib/types";

export function MediaImport({
  kind,
  datasetId,
  trigger,
  onDone,
}: {
  kind: "video" | "text";
  datasetId?: string;
  trigger: React.ReactElement;
  onDone: (dataset: Dataset) => void;
}) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [textKind, setTextKind] = useState<"document" | "ocr">("document");
  const [annotation, setAnnotation] = useState<File | null>(null);
  const [videos, setVideos] = useState<File[]>([]);
  const [example, setExample] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!open) return;
    const path = kind === "video" ? "/api/schemas/video" : "/api/schemas/text";
    api<{ example: unknown }>(path)
      .then((body) => setExample(JSON.stringify(body.example, null, 2)))
      .catch(() => setExample(""));
  }, [open, kind]);

  async function submit() {
    setBusy(true);
    setError("");
    try {
      if (!annotation) throw new ApiError(kind === "video" ? "请选择视频标注 JSON" : "请选择 JSON 或 JSONL");
      const form = new FormData();
      form.set("name", name);
      form.set("description", description);
      form.set("note", datasetId ? "追加版本" : kind === "video" ? "导入视频" : "导入文本");
      if (datasetId) form.set("dataset_id", datasetId);
      if (kind === "video") {
        form.set("annotation", annotation);
        videos.forEach((file) => form.append("videos", file));
      } else {
        form.set("text_kind", textKind);
        form.set("documents", annotation);
      }
      const dataset = await api<Dataset>(kind === "video" ? "/api/datasets/import-video" : "/api/datasets/import-text", {
        method: "POST",
        body: form,
      });
      setOpen(false);
      onDone(dataset);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "导入失败");
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger render={trigger} />
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{kind === "video" ? "导入视频" : "导入文本"}</DialogTitle>
          <DialogDescription>
            {kind === "video"
              ? "一份 JSON 描述视频文件、帧级跟踪和片段分类。训练时还需要 frames/<视频名>/ 下的帧图，或本机的 ffmpeg。"
              : "JSONL 或 JSON 数组。文档和图像文字都可以导入。图像里的文字也可以留在图像数据集上，走标注服务。"}
          </DialogDescription>
        </DialogHeader>
        <div className="grid max-h-[65vh] gap-3 overflow-y-auto pr-1">
          {!datasetId ? (
            <>
              <div className="grid gap-1.5">
                <Label htmlFor="media-name">名称</Label>
                <Input id="media-name" value={name} onChange={(event) => setName(event.target.value)} />
              </div>
              <div className="grid gap-1.5">
                <Label htmlFor="media-desc">说明</Label>
                <Textarea id="media-desc" value={description} onChange={(event) => setDescription(event.target.value)} />
              </div>
            </>
          ) : null}
          {kind === "text" ? (
            <div className="flex gap-2">
              <Button type="button" size="sm" variant={textKind === "document" ? "default" : "outline"} onClick={() => setTextKind("document")}>
                文档
              </Button>
              <Button type="button" size="sm" variant={textKind === "ocr" ? "default" : "outline"} onClick={() => setTextKind("ocr")}>
                图像文字
              </Button>
            </div>
          ) : null}
          <div className="grid gap-1.5">
            <Label htmlFor="media-json">{kind === "video" ? "标注 JSON" : "JSON / JSONL"}</Label>
            <Input id="media-json" type="file" accept=".json,.jsonl,application/json" onChange={(event) => setAnnotation(event.target.files?.[0] ?? null)} />
          </div>
          {kind === "video" ? (
            <div className="grid gap-1.5">
              <Label htmlFor="media-videos">视频文件</Label>
              <Input id="media-videos" type="file" accept="video/*,.mp4,.mov,.avi,.mkv" multiple onChange={(event) => setVideos(Array.from(event.target.files ?? []))} />
            </div>
          ) : null}
          {example ? <pre className="overflow-x-auto rounded-lg bg-muted p-3 text-[11px] leading-5">{example}</pre> : null}
          {error ? <p className="text-sm text-destructive">{error}</p> : null}
        </div>
        <DialogFooter>
          <Button onClick={submit} disabled={busy}>
            {busy ? "正在导入" : "开始导入"}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
