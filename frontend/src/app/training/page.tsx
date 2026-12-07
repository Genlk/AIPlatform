"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { Choice } from "@/components/choice";
import { GateFields } from "@/components/gate-fields";
import { GateBadge, StatusBadge } from "@/components/status-badge";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api } from "@/lib/api";
import { formatTime, kindName, taskName } from "@/lib/labels";
import type { Dataset, Framework, GateCatalog, GateCheck, TaskInfo, TrainJob } from "@/lib/types";

function TrainingHome() {
  const router = useRouter();
  const search = useSearchParams();
  const preset = search.get("dataset") ?? "";
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [catalog, setCatalog] = useState<TaskInfo[]>([]);
  const [frameworks, setFrameworks] = useState<Framework[]>([]);
  const [jobs, setJobs] = useState<TrainJob[]>([]);
  const [datasetId, setDatasetId] = useState(preset);
  const [version, setVersion] = useState("");
  const [task, setTask] = useState("classification");
  const [framework, setFramework] = useState("pytorch");
  const [epochs, setEpochs] = useState("4");
  const [batch, setBatch] = useState("4");
  const [imageSize, setImageSize] = useState("96");
  const [lr, setLr] = useState("0.01");
  const [checks, setChecks] = useState<GateCheck[]>([]);
  const [gateNote, setGateNote] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);

  function loadJobs() {
    api<TrainJob[]>("/api/jobs")
      .then(setJobs)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }

  useEffect(() => {
    Promise.all([
      api<Dataset[]>("/api/datasets"),
      api<Framework[]>("/api/frameworks"),
      api<TrainJob[]>("/api/jobs"),
      api<TaskInfo[]>("/api/tasks"),
    ])
      .then(([datasetRows, frameworkRows, jobRows, taskRows]) => {
        const trainable = datasetRows.filter((item) => item.kind !== "text" || item.text_kind !== "ocr");
        setDatasets(datasetRows);
        setCatalog(taskRows);
        setFrameworks(frameworkRows);
        setJobs(jobRows);
        setDatasetId((current) => {
          const preferred = current || preset;
          if (trainable.some((item) => item.id === preferred)) return preferred;
          return trainable[0]?.id || "";
        });
        setReady(true);
      })
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }, [preset]);

  const selected = datasets.find((item) => item.id === datasetId);
  const modality = selected?.kind === "video" ? "video" : selected?.kind === "text" ? "text" : selected?.kind === "page" ? "page" : "image";
  useEffect(() => {
    const options = catalog.filter((item) => (item.modality || "image") === modality);
    if (options.length && !options.some((item) => item.id === task)) setTask(options[0].id);
  }, [modality, catalog, task]);
  useEffect(() => {
    if (modality !== "page") return;
    setEpochs("12");
    setLr("0.05");
  }, [modality]);
  useEffect(() => {
    if (!selected) return;
    api<Dataset>(`/api/datasets/${selected.id}`).then((body) => {
      const latest = body.latest_version ? String(body.latest_version) : "";
      setVersion(latest);
      setDatasets((rows) => rows.map((item) => (item.id === body.id ? body : item)));
    });
  }, [selected?.id]);

  const chosenFramework = frameworks.find((item) => item.id === framework);

  useEffect(() => {
    let stop = false;
    api<GateCatalog>("/api/gates")
      .then((body) => {
        if (stop) return;
        const spec = body.tasks[task];
        setChecks(spec?.checks ?? []);
        setGateNote(spec?.description ?? "");
      })
      .catch(() => {
        if (!stop) setChecks([]);
      });
    return () => {
      stop = true;
    };
  }, [task]);

  async function submit() {
    setBusy(true);
    setError("");
    try {
      const job = await api<TrainJob>("/api/jobs", {
        method: "POST",
        body: JSON.stringify({
          dataset_id: datasetId,
          version: Number(version),
          task,
          framework,
          config: {
            epochs: Number(epochs),
            batch_size: Number(batch),
            image_size: Number(imageSize),
            max_len: Number(imageSize),
            learning_rate: Number(lr),
          },
          gate: checks.length
            ? { name: "demo", description: gateNote, task, checks }
            : undefined,
        }),
      });
      router.push(`/training/${job.id}`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "无法创建任务");
      setBusy(false);
    }
  }

  if (!ready && !error) return <LoadingBlock label="正在准备训练表单" />;
  if (error && !ready) return <ErrorBlock message={error} />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5 lg:grid-cols-[22rem_minmax(0,1fr)]">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">训练</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          图像、视频、文本和页面使用同一个训练入口。结束后按门禁评估，通过后才能导出 ONNX，再做芯片转换并登记到模型库。图像里的文字不在这里训练。
        </p>
        <Card className="mt-4">
          <CardHeader>
            <CardTitle>新建任务</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-3">
            <Field label="数据集">
              <Choice
                value={datasetId}
                onChange={setDatasetId}
                placeholder="选择数据集"
                options={datasets
                  .filter((item) => item.kind !== "text" || item.text_kind !== "ocr")
                  .map((item) => ({ value: item.id, label: `${item.name} · ${kindName(item.kind || "image")}` }))}
              />
            </Field>
            <Field label="版本">
              <Choice
                value={version}
                onChange={setVersion}
                placeholder="选择版本"
                options={(selected?.versions ?? []).map((item) => ({ value: String(item.version), label: `v${item.version}` }))}
              />
            </Field>
            <Field label="任务">
              <Choice
                value={task}
                onChange={setTask}
                placeholder="选择任务"
                options={catalog
                  .filter((item) => (item.modality || "image") === modality)
                  .map((item) => ({ value: item.id, label: item.name || taskName(item.id) }))}
              />
            </Field>
            <Field label="框架">
              <Choice
                value={framework}
                onChange={setFramework}
                placeholder="选择框架"
                options={frameworks.map((item) => ({ value: item.id, label: item.implemented ? item.name : `${item.name}（占位）` }))}
              />
            </Field>
            <div className="grid grid-cols-2 gap-2">
              <Field label="轮次">
                <Input value={epochs} onChange={(event) => setEpochs(event.target.value)} inputMode="numeric" />
              </Field>
              <Field label="批大小">
                <Input value={batch} onChange={(event) => setBatch(event.target.value)} inputMode="numeric" />
              </Field>
              <Field label={selected?.kind === "text" ? "序列长度" : "边长"}>
                <Input value={imageSize} onChange={(event) => setImageSize(event.target.value)} inputMode="numeric" />
              </Field>
              <Field label="学习率">
                <Input value={lr} onChange={(event) => setLr(event.target.value)} inputMode="decimal" />
              </Field>
            </div>
            <div className="grid gap-1.5">
              <Label>评估门禁</Label>
              <GateFields checks={checks} onChange={setChecks} />
              {gateNote ? <p className="text-xs text-muted-foreground">{gateNote} 提交前可以改阈值。</p> : null}
            </div>
            {chosenFramework ? <p className="text-xs text-muted-foreground">{chosenFramework.description}</p> : null}
            {selected?.kind === "image" && task !== "classification" ? (
              <p className="text-xs text-muted-foreground">示例网络每张图片只监督一个主实例。投影文件仍保留全部实例。</p>
            ) : null}
            {selected?.kind === "video" ? (
              <p className="text-xs text-muted-foreground">视频示例读 frames 目录里的帧图。逐帧任务只监督主框，片段分类会把若干帧取平均。</p>
            ) : null}
            {selected?.kind === "text" ? (
              <p className="text-xs text-muted-foreground">文本示例按字符训练，和 JSONL 的 labels、spans 对齐。图像里的文字仍走图像数据集。</p>
            ) : null}
            {selected?.kind === "page" ? (
              <p className="text-xs text-muted-foreground">
                页面任务只做预处理、版面结构、文字识别和表达式结构。门禁不用检测 mAP，也不把识别结果当成批改质量。合成示例用边长 96、12 个轮次。
              </p>
            ) : null}
            {error ? <p className="text-sm text-destructive">{error}</p> : null}
            <Button onClick={submit} disabled={busy || !datasetId || !version}>
              {busy ? "正在提交" : "开始训练"}
            </Button>
          </CardContent>
        </Card>
      </div>
      <div>
        <div className="mb-3 flex items-center justify-between">
          <h2 className="font-medium">任务列表</h2>
          <Button variant="outline" size="sm" onClick={loadJobs}>
            刷新
          </Button>
        </div>
        <div className="grid gap-2">
          {jobs.length === 0 ? <p className="text-sm text-muted-foreground">还没有训练任务。</p> : null}
          {jobs.map((job) => (
            <Link key={job.id} href={`/training/${job.id}`} className="rounded-xl border border-border bg-card px-4 py-3 hover:bg-muted">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium">
                  {taskName(job.task)} · {job.dataset_name}
                </span>
                <span className="flex items-center gap-2">
                  <GateBadge status={job.gate_status} />
                  <StatusBadge status={job.status} />
                </span>
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                {job.framework} · v{job.version} · {formatTime(job.created_at)}
              </div>
            </Link>
          ))}
        </div>
      </div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid gap-1.5">
      <Label>{label}</Label>
      {children}
    </div>
  );
}

export default function TrainingPage() {
  return (
    <Suspense fallback={<LoadingBlock label="正在准备训练表单" />}>
      <TrainingHome />
    </Suspense>
  );
}
