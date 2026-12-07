"use client";

import { useEffect, useState } from "react";
import { Choice } from "@/components/choice";
import { Input } from "@/components/ui/input";
import { metricName } from "@/lib/labels";
import type { GateCheck } from "@/lib/types";

const OPS = [">=", ">", "<=", "<", "=="];

export function GateFields({
  checks,
  onChange,
}: {
  checks: GateCheck[];
  onChange: (next: GateCheck[]) => void;
}) {
  const signature = checks.map((check, index) => `${index}:${check.metric}:${check.op}`).join("|");
  const [drafts, setDrafts] = useState<string[]>(() => checks.map((check) => String(check.threshold)));

  useEffect(() => {
    setDrafts(checks.map((check) => String(check.threshold)));
    // 只在规则本身变化时重置输入，避免小数输入被解析结果打断。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature]);

  if (checks.length === 0) return <p className="text-xs text-muted-foreground">还没有门禁规则。</p>;
  return (
    <div className="grid gap-2">
      {checks.map((check, index) => (
        <div key={`${check.metric}-${index}`} className="grid grid-cols-[minmax(0,1fr)_5.5rem_6.5rem] items-center gap-2">
          <div className="text-sm">{metricName(check.metric)}</div>
          <Choice
            value={check.op}
            onChange={(op) => onChange(checks.map((item, itemIndex) => (itemIndex === index ? { ...item, op } : item)))}
            placeholder="比较"
            options={OPS.map((op) => ({ value: op, label: op }))}
          />
          <Input
            value={drafts[index] ?? String(check.threshold)}
            inputMode="decimal"
            aria-label={`${metricName(check.metric)}阈值`}
            onChange={(event) => {
              const raw = event.target.value;
              setDrafts((current) => {
                const next = checks.map((item, itemIndex) => current[itemIndex] ?? String(item.threshold));
                next[index] = raw;
                return next;
              });
              const threshold = Number(raw);
              if (raw.trim() !== "" && Number.isFinite(threshold)) {
                onChange(checks.map((item, itemIndex) => (itemIndex === index ? { ...item, threshold } : item)));
              }
            }}
          />
        </div>
      ))}
    </div>
  );
}
