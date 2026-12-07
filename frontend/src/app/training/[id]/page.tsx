"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { GateFields } from "@/components/gate-fields";
import { MetricChart } from "@/components/metric-chart";
import { GateBadge, StatusBadge } from "@/components/status-badge";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, mediaUrl } from "@/lib/api";
import { formatBytes, formatTime, metricName, releaseKindName, taskName } from "@/lib/labels";
import { useSession } from "@/lib/session";
import type { GateCheck, ModelSeries, TrainJob } from "@/lib/types";

const STEPS = ["训练", "评估", "导出 ONNX", "芯片转换", "登记"];

export default function TrainingDetailPage() {
  const params = useParams<{ id: string }>();
  const { user } = useSession();
  const canWrite = user?.role === "admin" || user?.role === "member";
  const [job, setJob] = useState<TrainJob | null>(null);
  const [log, setLog] = useState("");
  const [checks, setChecks] = useState<GateCheck[] | null>(null);
  const [modelName, setModelName] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState("");

  useEffect(() => {
    let stop = false;
    let timer = 0;
    const load = async () => {
      try {
        const [nextJob, nextLog] = await Promise.all([
          api<TrainJob>(`/api/jobs/${params.id}`),
          api<{ text: string }>(`/api/jobs/${params.id}/log`),
        ]);
        if (stop) return;
        setJob(nextJob);
        setLog(nextLog.text);
        setChecks((current) => current ?? nextJob.gate?.checks ?? []);
        setModelName((current) => current || `${taskName(nextJob.task)}-${nextJob.dataset_name}`.slice(0, 80));
        if (nextJob.status === "queued" || nextJob.status === "running") {
          timer = window.setTimeout(load, 2000);
        }
      } catch (reason) {
        if (!stop) setError(reason instanceof Error ? reason.message : "加载失败");
      }
    };
    load();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [params.id]);

  async function run(label: string, action: () => Promise<void>) {
    setBusy(label);
    setError("");
    setNotice("");
    try {
      await action();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "操作失败");
    } finally {
      setBusy("");
    }
  }

  async function cancel() {
    await run("cancel", async () => {
      setJob(await api<TrainJob>(`/api/jobs/${params.id}/cancel`, { method: "POST" }));
    });
  }

  async function evaluate() {
    if (!job) return;
    await run("evaluate", async () => {
      const next = await api<TrainJob>(`/api/jobs/${params.id}/evaluate`, {
        method: "POST",
        body: JSON.stringify({
          gate: {
            name: job.gate?.name || "custom",
            description: job.gate?.description || "",
            task: job.task,
            checks: checks ?? job.gate?.checks ?? [],
          },
        }),
      });
      setJob(next);
      setNotice(next.gate_status === "passed" ? "门禁通过，可以导出 ONNX。" : "门禁未通过，导出和登记仍不可用。");
    });
  }

  async function exportOnnx() {
    await run("export", async () => {
      const next = await api<TrainJob>(`/api/jobs/${params.id}/export`, { method: "POST" });
      setJob(next);
      setNotice("ONNX 已导出，可以下载、转换或登记。");
    });
  }

  async function register(kind: "onnx" | "package", convertJobId = "") {
    if (!job || !modelName.trim()) return;
    await run("register", async () => {
      const series = await api<ModelSeries>("/api/registry", {
        method: "POST",
        body: JSON.stringify({
          name: modelName.trim(),
          job_id: job.id,
          kind,
          convert_job_id: convertJobId,
          note: kind === "onnx" ? "ONNX" : "芯片包",
        }),
      });
      const next = await api<TrainJob>(`/api/jobs/${params.id}`);
      setJob(next);
      setNotice(`已登记为 ${series.name} v${series.active_version}。`);
    });
  }

  if (error && !job) return <ErrorBlock message={error} />;
  if (!job) return <LoadingBlock label="正在读取训练任务" />;

  const hyper = job.hyperparameters ?? job.config;
  const passed = job.gate_status === "passed";
  const finished = ["succeeded", "failed", "cancelled"].includes(job.status);
  let step = 0;
  if (finished) step = 1;
  if (passed) step = 2;
  if (job.exported) step = 3;
  if ((job.packages ?? []).some((item) => item.ready) || (job.releases ?? []).length > 0) step = 4;

  return (
    <div className="mx-auto grid max-w-4xl gap-5">
      <div>
        <Link href="/training" className="text-xs text-muted-foreground hover:text-foreground">
          返回训练
        </Link>
        <div className="mt-1 flex flex-wrap items-center gap-3">
          <h1 className="font-heading text-3xl tracking-tight">{taskName(job.task)}</h1>
          <StatusBadge status={job.status} />
          <GateBadge status={job.gate_status} />
        </div>
        <p className="mt-1 text-sm text-muted-foreground">
          {job.dataset_name} · 数据集 v{job.version} · {job.framework} · {formatTime(job.created_at)}
        </p>
      </div>

      <ol className="grid gap-2 sm:grid-cols-5">
        {STEPS.map((label, index) => (
          <li
            key={label}
            className={`rounded-lg border px-3 py-2 text-sm ${index <= step ? "border-primary/40 bg-primary/5" : "border-border bg-card text-muted-foreground"}`}
          >
            <div className="font-mono text-xs">0{index + 1}</div>
            {label}
          </li>
        ))}
      </ol>

      <section className="rounded-xl border border-border bg-card px-4 py-3 text-sm">
        <div className="font-medium">这次实验</div>
        <dl className="mt-2 grid gap-1 text-muted-foreground sm:grid-cols-2">
          <div>数据集 {job.dataset_name} · v{job.version}</div>
          <div>任务 {taskName(job.task)}</div>
          <div>框架 {job.framework}</div>
          <div>
            超参 轮次 {String(hyper.epochs ?? "—")} · 批大小 {String(hyper.batch_size ?? "—")} ·{" "}
            {job.task === "text_classification" || job.task === "sequence_labeling" ? "序列长度" : "边长"}{" "}
            {String(
              job.task === "text_classification" || job.task === "sequence_labeling"
                ? (hyper.max_len ?? hyper.image_size ?? "—")
                : (hyper.image_size ?? "—"),
            )}{" "}
            · 学习率{" "}
            {String(hyper.learning_rate ?? "—")}
          </div>
        </dl>
      </section>

      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      {notice ? <p className="text-sm text-primary">{notice}</p> : null}
      {job.error ? <p className="text-sm text-destructive">{job.error}</p> : null}

      <section className="grid gap-3 rounded-xl border border-border bg-card px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-medium">评估门禁</h2>
          {job.status === "queued" || job.status === "running" ? (
            canWrite ? (
              <Button variant="outline" disabled={busy !== ""} onClick={cancel}>
                取消训练
              </Button>
            ) : null
          ) : null}
        </div>
        <p className="text-sm text-muted-foreground">{job.gate?.description || "全部规则都满足才算通过。未通过时不能导出、转换或登记。"}</p>
        <GateFields checks={checks ?? []} onChange={setChecks} />
        {job.gate_result?.checks?.length ? (
          <ul className="grid gap-1 text-sm">
            {job.gate_result.checks.map((check) => (
              <li key={`${check.metric}-${check.op}`} className={check.passed ? "text-primary" : "text-destructive"}>
                {metricName(check.metric)} {check.value ?? "缺失"} {check.op} {check.threshold}
                {check.passed ? " 通过" : " 未通过"}
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-sm text-muted-foreground">训练结束后会用最后一轮指标自动评估，也可以改阈值后重新评估。</p>
        )}
        {canWrite && job.status === "succeeded" ? (
          <Button className="w-fit" disabled={busy !== "" || !(checks && checks.length)} onClick={evaluate}>
            {busy === "evaluate" ? "正在评估" : "重新评估"}
          </Button>
        ) : null}
      </section>

      <section className="grid gap-3 rounded-xl border border-border bg-card px-4 py-3">
        <h2 className="font-medium">导出 ONNX</h2>
        {job.artifact_id ? <p className="text-xs text-muted-foreground">产物大小 {formatBytes(job.artifact_size)}</p> : null}
        <div className="flex flex-wrap gap-2">
          {canWrite && job.status === "succeeded" && !job.exported ? (
            <Button disabled={busy !== "" || !passed} onClick={exportOnnx}>
              {busy === "export" ? "正在导出" : "导出 ONNX"}
            </Button>
          ) : null}
          {job.exported && job.artifact_id ? (
            <Button nativeButton={false} render={<a href={mediaUrl(`/api/artifacts/${job.artifact_id}/download`)} />}>
              下载 ONNX
            </Button>
          ) : null}
          {job.exported && job.artifact_id ? (
            <Button variant="outline" nativeButton={false} render={<Link href={`/convert?artifact=${job.artifact_id}`} />}>
              去做芯片转换
            </Button>
          ) : null}
        </div>
        {!passed && job.status === "succeeded" ? <p className="text-sm text-muted-foreground">门禁未通过，导出按钮不可用。</p> : null}
      </section>

      <section className="grid gap-3 rounded-xl border border-border bg-card px-4 py-3">
        <h2 className="font-medium">芯片转换与登记</h2>
        {(job.packages ?? []).length === 0 ? (
          <p className="text-sm text-muted-foreground">{job.exported ? "还没有转换任务。导出后可以从上面进入芯片转换。" : "导出 ONNX 之后才能转换。"}</p>
        ) : (
          <ul className="grid gap-2">
            {(job.packages ?? []).map((item) => (
              <li key={item.id} className="flex flex-wrap items-center justify-between gap-2 text-sm">
                <Link href={`/convert/${item.id}`} className="underline">
                  {item.plugin_id}
                </Link>
                <span className="flex items-center gap-2">
                  <StatusBadge status={item.status} />
                  {canWrite && item.ready ? (
                    <Button size="sm" variant="outline" disabled={busy !== ""} onClick={() => register("package", item.id)}>
                      登记这个包
                    </Button>
                  ) : null}
                </span>
              </li>
            ))}
          </ul>
        )}
        {canWrite && job.exported ? (
          <div className="grid gap-2 sm:grid-cols-[minmax(0,1fr)_auto] sm:items-end">
            <div className="grid gap-1.5">
              <Label htmlFor="model-name">模型名称</Label>
              <Input id="model-name" value={modelName} onChange={(event) => setModelName(event.target.value)} />
            </div>
            <Button disabled={busy !== "" || !modelName.trim()} onClick={() => register("onnx")}>
              {busy === "register" ? "正在登记" : "登记 ONNX"}
            </Button>
          </div>
        ) : null}
        {(job.releases ?? []).length ? (
          <ul className="grid gap-1 text-sm">
            {(job.releases ?? []).map((item) => (
              <li key={`${item.series_id}-${item.kind}-${item.version}`}>
                <Link className="underline" href={`/registry/${item.series_id}`}>
                  {item.series_name} v{item.version}
                </Link>{" "}
                <span className="text-muted-foreground">
                  {releaseKindName(item.kind)}
                  {item.active ? " · 当前版本" : ""}
                </span>
              </li>
            ))}
          </ul>
        ) : null}
      </section>

      <MetricChart metrics={job.metrics} />
      <pre className="max-h-80 overflow-auto rounded-xl bg-[#241f1a] p-4 font-mono text-xs leading-5 text-[#f3efe6]">{log || "日志还是空的。"}</pre>
    </div>
  );
}
