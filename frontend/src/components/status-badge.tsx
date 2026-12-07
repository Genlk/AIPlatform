import { Badge } from "@/components/ui/badge";
import { gateStatusName, statusName } from "@/lib/labels";

export function StatusBadge({ status }: { status: string }) {
  const variant = status === "failed" ? "destructive" : status === "succeeded" ? "default" : "secondary";
  return <Badge variant={variant}>{statusName(status)}</Badge>;
}

export function GateBadge({ status }: { status?: string }) {
  if (!status) return null;
  const variant = status === "failed" ? "destructive" : status === "passed" ? "default" : "secondary";
  return <Badge variant={variant}>{gateStatusName(status)}</Badge>;
}
