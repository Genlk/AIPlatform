"use client";

import { useRouter } from "next/navigation";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, ApiError } from "@/lib/api";
import { useSession } from "@/lib/session";

export default function LoginPage() {
  const router = useRouter();
  const { refresh } = useSession();
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      await api("/api/auth/login", { method: "POST", body: JSON.stringify({ username, password }) });
      await refresh();
      router.replace("/");
    } catch (reason) {
      setError(reason instanceof ApiError ? reason.message : "登录失败");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="grid min-h-screen place-items-center px-4 py-10">
      <form onSubmit={submit} className="grid w-full max-w-sm gap-4 rounded-2xl border border-border bg-card p-6 shadow-sm">
        <div>
          <div className="font-heading text-2xl tracking-tight">登录 KMLOPS</div>
          <p className="mt-2 text-sm text-muted-foreground">本地工作区使用账号和口令。组织目录和单点登录以后再接。</p>
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="username">用户名</Label>
          <Input id="username" autoComplete="username" value={username} onChange={(event) => setUsername(event.target.value)} />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="password">密码</Label>
          <Input
            id="password"
            type="password"
            autoComplete="current-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        </div>
        {error ? <p className="text-sm text-destructive">{error}</p> : null}
        <Button type="submit" disabled={busy}>
          {busy ? "正在登录" : "进入工作台"}
        </Button>
        <p className="text-xs leading-5 text-muted-foreground">
          首次启动的管理员是 admin，初始密码 changeme-admin。登录后请到「账号」页修改。网页和 API 要使用同一个主机名，例如都用 127.0.0.1。
        </p>
      </form>
    </main>
  );
}
