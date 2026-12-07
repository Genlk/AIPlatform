"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api, mediaUrl } from "@/lib/api";
import { formatBytes, formatTime, releaseKindName, taskName } from "@/lib/labels";
import { useSession } from "@/lib/session";
import type { ModelSeries } from "@/lib/types";

export default function RegistryDetailPage() {
  const params = useParams<{ id: string }>();
  const { user } = useSession();
  const canWrite = user?.role === "admin" || user?.role === "member";
  const [series, setSeries] = useState<ModelSeries | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  function load() {
    api<ModelSeries>(`/api/registry/${params.id}`)
      .then(setSeries)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }

  useEffect(load, [params.id]);

  async function rollback(version: number) {
    setBusy(true);
    setError("");
    try {
      setSeries(await api<ModelSeries>(`/api/registry/${params.id}/rollback`, { method: "POST", body: JSON.stringify({ version }) }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "无法回滚");
    } finally {
      setBusy(false);
    }
  }

  if (error && !series) return <ErrorBlock message={error} />;
  if (!series) return <LoadingBlock label="正在读取模型版本" />;

  return (
    <div className="mx-auto grid max-w-4xl gap-5">
      <div>
        <Link href="/registry" className="text-xs text-muted-foreground hover:text-foreground">
          返回模型库
        </Link>
        <div className="mt-1 flex flex-wrap items-center gap-3">
          <h1 className="font-heading text-3xl tracking-tight">{series.name}</h1>
          <Badge>当前 v{series.active_version}</Badge>
        </div>
        <p className="mt-1 text-sm text-muted-foreground">
          {taskName(series.task)} · {formatTime(series.created_at)}
        </p>
        {series.description ? <p className="mt-2 text-sm text-muted-foreground">{series.description}</p> : null}
      </div>
      {error ? <p className="text-sm text-destructive">{error}</p> : null}
      <div className="grid gap-2">
        {(series.versions ?? []).map((version) => (
          <article key={version.id} className="rounded-xl border border-border bg-card px-4 py-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="font-medium">
                  v{version.version} · {releaseKindName(version.kind)}
                </div>
                <div className="text-xs text-muted-foreground">
                  {formatBytes(version.size_bytes)} · {formatTime(version.created_at)}
                  {version.note ? ` · ${version.note}` : ""}
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                {version.active ? <Badge>当前</Badge> : null}
                <Button
                  size="sm"
                  variant="outline"
                  nativeButton={false}
                  render={<a href={mediaUrl(`/api/registry/${series.id}/versions/${version.version}/download`)} />}
                >
                  下载
                </Button>
                {canWrite && version.version < series.active_version ? (
                  <Button size="sm" disabled={busy} onClick={() => rollback(version.version)}>
                    回滚到此版本
                  </Button>
                ) : null}
              </div>
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
