"use client";

import { useEffect, useState } from "react";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { api } from "@/lib/api";
import { formatTime } from "@/lib/labels";

const ACTION_NAME: Record<string, string> = {
  login: "登录",
  "dataset.import": "导入数据集",
  "dataset.freeze": "冻结数据集版本",
  "annotation.create": "创建标注任务",
  "train.start": "开始训练",
  "gate.evaluate": "评估门禁",
  "gate.update": "修改默认门禁",
  "model.export": "导出 ONNX",
  "model.register": "登记模型",
  "model.rollback": "回滚模型",
  "convert.start": "开始芯片转换",
  "user.create": "创建账号",
  "text.handoff": "尝试外部文本标注",
};

type AuditRow = {
  id: string;
  actor_name: string;
  action: string;
  target: string;
  detail: string;
  created_at: string;
};

export default function AuditPage() {
  const [rows, setRows] = useState<AuditRow[] | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api<AuditRow[]>("/api/audit")
      .then(setRows)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "无法读取审计"));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!rows) return <LoadingBlock label="正在读取审计" />;

  return (
    <div className="mx-auto grid max-w-4xl gap-4">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">审计</h1>
        <p className="mt-1 text-sm text-muted-foreground">登录、导入、冻结、训练、评估、导出、登记、回滚和转换的开始，会留在这里。</p>
      </div>
      {rows.length === 0 ? <p className="text-sm text-muted-foreground">还没有记录。</p> : null}
      <div className="grid gap-2">
        {rows.map((row) => (
          <article key={row.id} className="grid gap-1 rounded-lg border border-border bg-card px-3 py-2 text-sm md:grid-cols-[9rem_minmax(0,1fr)_auto] md:items-center">
            <div>{ACTION_NAME[row.action] ?? row.action}</div>
            <div className="text-muted-foreground">
              {row.actor_name || "系统"} {row.detail ? `· ${row.detail}` : ""}
            </div>
            <div className="text-xs text-muted-foreground">{formatTime(row.created_at)}</div>
          </article>
        ))}
      </div>
    </div>
  );
}
