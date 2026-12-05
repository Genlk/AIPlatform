import { Badge } from "@/components/ui/badge";
import { statusName } from "@/lib/labels";

export function StatusBadge({ status }: { status: string }) {
  const variant = status === "failed" ? "destructive" : status === "succeeded" ? "default" : "secondary";
  return <Badge variant={variant}>{statusName(status)}</Badge>;
}
