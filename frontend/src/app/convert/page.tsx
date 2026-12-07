"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";
import { Choice } from "@/components/choice";
import { StatusBadge } from "@/components/status-badge";
import { EmptyBlock, ErrorBlock, LoadingBlock } from "@/components/states";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api } from "@/lib/api";
import { formatTime, taskName } from "@/lib/labels";
import type { Artifact, ConvertJob, Plugin } from "@/lib/types";

function ConvertHome() {
  const router = useRouter();
  const search = useSearchParams();
  const [plugins, setPlugins] = useState<Plugin[]>([]);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [jobs, setJobs] = useState<ConvertJob[]>([]);
  const [artifactId, setArtifactId] = useState(search.get("artifact") ?? "");
  const [pluginId, setPluginId] = useState("");
  const [config, setConfig] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    Promise.all([api<Plugin[]>("/api/plugins"), api<Artifact[]>("/api/artifacts"), api<ConvertJob[]>("/api/convert-jobs")])
      .then(([pluginRows, artifactRows, jobRows]) => {
        setPlugins(pluginRows);
        setArtifacts(artifactRows);
        setJobs(jobRows);
        setPluginId((current) => current || pluginRows[0]?.id || "");
        const usable = artifactRows.filter((item) => item.released);
        setArtifactId((current) => {
          if (usable.some((item) => item.id === current)) return current;
          const requested = search.get("artifact") || "";
          if (usable.some((item) => item.id === requested)) return requested;
          return usable[0]?.id || "";
        });
        setReady(true);
      })
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }, [search]);

  const plugin = plugins.find((item) => item.id === pluginId);
  const released = artifacts.filter((item) => item.released);

  useEffect(() => {
    if (!plugin) return;
    const next: Record<string, string> = {};
    plugin.config_schema.fields.forEach((field) => {
      next[field.key] = String(field.default ?? "");
    });
    setConfig(next);
  }, [pluginId]);

  async function submit() {
    if (!plugin) return;
    setBusy(true);
    setError("");
    const payload: Record<string, string | number> = {};
    plugin.config_schema.fields.forEach((field) => {
      const raw = config[field.key];
      payload[field.key] = field.type === "number" ? Number(raw) : raw;
    });
    try {
      const job = await api<ConvertJob>("/api/convert-jobs", {
        method: "POST",
        body: JSON.stringify({ artifact_id: artifactId, plugin_id: pluginId, config: payload }),
      });
      router.push(`/convert/${job.id}`);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "无法创建转换");
      setBusy(false);
    }
  }

  if (!ready && !error) return <LoadingBlock label="正在读取转换插件" />;
  if (error && !ready) return <ErrorBlock message={error} />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">芯片转换</h1>
        <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
          插件接收已导出的 ONNX、校准图片和量化配置，输出一个可下载的包。未通过门禁或尚未导出的产物不会出现在这里。
        </p>
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        {plugins.map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setPluginId(item.id)}
            className={`rounded-xl border px-4 py-3 text-left ${item.id === pluginId ? "border-primary bg-primary/5" : "border-border bg-card"}`}
          >
            <div className="font-medium">{item.name}</div>
            <div className="mt-1 text-xs text-muted-foreground">{item.soc_family}</div>
            <p className="mt-2 text-sm text-muted-foreground">{item.description}</p>
          </button>
        ))}
      </div>
      <div className="grid gap-5 lg:grid-cols-[22rem_minmax(0,1fr)]">
        <Card>
          <CardHeader>
            <CardTitle>新建转换</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-3">
            {released.length === 0 ? (
              <EmptyBlock title="还没有已导出的 ONNX" body="训练并通过评估门禁、导出之后，再回来转换。" />
            ) : (
              <>
                <div className="grid gap-1.5">
                  <Label>产物</Label>
                  <Choice
                    value={artifactId}
                    onChange={setArtifactId}
                    placeholder="选择 ONNX"
                    options={released.map((item) => ({
                      value: item.id,
                      label: `${taskName(item.task)} · ${item.dataset_name}`,
                    }))}
                  />
                </div>
                {plugin?.config_schema.fields.map((field) => (
                  <div key={field.key} className="grid gap-1.5">
                    <Label>{field.label}</Label>
                    {field.type === "select" ? (
                      <Choice
                        value={config[field.key] ?? ""}
                        onChange={(value) => setConfig((current) => ({ ...current, [field.key]: value }))}
                        placeholder={field.label}
                        options={(field.options ?? []).map((option) => ({ value: option, label: option }))}
                      />
                    ) : (
                      <Input
                        value={config[field.key] ?? ""}
                        onChange={(event) => setConfig((current) => ({ ...current, [field.key]: event.target.value }))}
                      />
                    )}
                  </div>
                ))}
                {error ? <p className="text-sm text-destructive">{error}</p> : null}
                <Button onClick={submit} disabled={busy || !artifactId || !pluginId}>
                  {busy ? "正在提交" : "开始转换"}
                </Button>
              </>
            )}
          </CardContent>
        </Card>
        <div className="grid content-start gap-2">
          {jobs.length === 0 ? <p className="text-sm text-muted-foreground">还没有转换任务。</p> : null}
          {jobs.map((job) => (
            <Link key={job.id} href={`/convert/${job.id}`} className="rounded-xl border border-border bg-card px-4 py-3 hover:bg-muted">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium">{plugins.find((item) => item.id === job.plugin_id)?.name ?? job.plugin_id}</span>
                <StatusBadge status={job.status} />
              </div>
              <div className="mt-1 text-xs text-muted-foreground">
                {taskName(job.task)} · {formatTime(job.created_at)}
              </div>
            </Link>
          ))}
        </div>
      </div>
    </div>
  );
}

export default function ConvertPage() {
  return (
    <Suspense fallback={<LoadingBlock label="正在读取转换插件" />}>
      <ConvertHome />
    </Suspense>
  );
}
