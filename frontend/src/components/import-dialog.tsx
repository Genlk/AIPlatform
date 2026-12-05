"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { api, ApiError } from "@/lib/api";
import type { Dataset } from "@/lib/types";

export function ImportDialog({
  datasetId,
  trigger,
  onDone,
}: {
  datasetId?: string;
  trigger: React.ReactElement;
  onDone: (dataset: Dataset) => void;
}) {
  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<"zip" | "files" | "sample">(datasetId ? "zip" : "sample");
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [archive, setArchive] = useState<File | null>(null);
  const [annotation, setAnnotation] = useState<File | null>(null);
  const [images, setImages] = useState<File[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit() {
    setBusy(true);
    setError("");
    try {
      let dataset: Dataset;
      if (mode === "sample") {
        dataset = await api<Dataset>("/api/datasets/sample", { method: "POST" });
      } else {
        const form = new FormData();
        form.set("name", name);
        form.set("description", description);
        form.set("note", datasetId ? "追加版本" : "手动导入");
        if (datasetId) form.set("dataset_id", datasetId);
        if (mode === "zip") {
          if (!archive) throw new ApiError("请选择 ZIP 文件");
          form.set("archive", archive);
        } else {
          if (!annotation) throw new ApiError("请选择 COCO JSON");
          form.set("annotation", annotation);
          images.forEach((file) => form.append("images", file));
        }
        dataset = await api<Dataset>("/api/datasets/import", { method: "POST", body: form });
      }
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
          <DialogTitle>{datasetId ? "追加一个版本" : "导入数据集"}</DialogTitle>
          <DialogDescription>
            接受标准 COCO JSON。标注上可以带可选的 polyline 折线，其余字段保持不变。
          </DialogDescription>
        </DialogHeader>
        <div className="grid gap-3">
          <div className="flex flex-wrap gap-2">
            {(
              [
                ["sample", "内置示例"],
                ["zip", "ZIP"],
                ["files", "JSON + 图片"],
              ] as const
            )
              .filter(([key]) => (datasetId ? key !== "sample" : true))
              .map(([key, label]) => (
                <Button key={key} type="button" size="sm" variant={mode === key ? "default" : "outline"} onClick={() => setMode(key)}>
                  {label}
                </Button>
              ))}
          </div>
          {mode !== "sample" ? (
            <>
              <div className="grid gap-1.5">
                <Label htmlFor="dataset-name">名称</Label>
                <Input id="dataset-name" value={name} onChange={(event) => setName(event.target.value)} placeholder={datasetId ? "留空则保持原名" : "例如：常见物体"} />
              </div>
              <div className="grid gap-1.5">
                <Label htmlFor="dataset-desc">说明</Label>
                <Textarea id="dataset-desc" value={description} onChange={(event) => setDescription(event.target.value)} placeholder="这份数据包含哪些物体" />
              </div>
            </>
          ) : (
            <p className="text-sm text-muted-foreground">
              内置示例是程序绘制的人、自行车、汽车、狗和瓶子，带有框、多边形、关键点和折线。
            </p>
          )}
          {mode === "zip" ? (
            <div className="grid gap-1.5">
              <Label htmlFor="archive">ZIP 压缩包</Label>
              <Input
                id="archive"
                type="file"
                accept=".zip,application/zip"
                onChange={(event) => setArchive(event.target.files?.[0] ?? null)}
              />
              <p className="text-xs text-muted-foreground">包内需要有一个 COCO JSON，以及 file_name 对应的图片。</p>
            </div>
          ) : null}
          {mode === "files" ? (
            <>
              <div className="grid gap-1.5">
                <Label htmlFor="coco-json">COCO JSON</Label>
                <Input id="coco-json" type="file" accept="application/json,.json" onChange={(event) => setAnnotation(event.target.files?.[0] ?? null)} />
              </div>
              <div className="grid gap-1.5">
                <Label htmlFor="coco-images">图片</Label>
                <Input id="coco-images" type="file" accept="image/*" multiple onChange={(event) => setImages(Array.from(event.target.files ?? []))} />
              </div>
            </>
          ) : null}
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
