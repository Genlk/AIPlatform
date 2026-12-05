"use client";

import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api } from "@/lib/api";
import { roleName } from "@/lib/labels";
import { useSession } from "@/lib/session";

type Account = {
  id: string;
  username: string;
  display_name: string;
  role: string;
  disabled: boolean;
};

export default function AccountPage() {
  const { user } = useSession();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [people, setPeople] = useState<Account[] | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("member");
  const [displayName, setDisplayName] = useState("");

  function loadPeople() {
    if (user?.role !== "admin") return;
    api<Account[]>("/api/users")
      .then(setPeople)
      .catch((reason) => setError(reason instanceof Error ? reason.message : "无法读取账号"));
  }

  useEffect(loadPeople, [user?.role]);

  async function changePassword(event: React.FormEvent) {
    event.preventDefault();
    setMessage("");
    setError("");
    try {
      await api("/api/auth/password", { method: "POST", body: JSON.stringify({ current_password: current, new_password: next }) });
      setCurrent("");
      setNext("");
      setMessage("密码已更新。");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "修改失败");
    }
  }

  async function createUser(event: React.FormEvent) {
    event.preventDefault();
    setError("");
    try {
      await api("/api/users", {
        method: "POST",
        body: JSON.stringify({ username, password, role, display_name: displayName }),
      });
      setUsername("");
      setPassword("");
      setDisplayName("");
      loadPeople();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "创建失败");
    }
  }

  async function updateRole(account: Account, nextRole: string) {
    setError("");
    try {
      await api(`/api/users/${account.id}`, { method: "PATCH", body: JSON.stringify({ role: nextRole }) });
      loadPeople();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "更新失败");
    }
  }

  return (
    <div className="mx-auto grid max-w-3xl gap-6">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">账号</h1>
        <p className="mt-1 text-sm text-muted-foreground">
          {user?.display_name || user?.username} · {roleName(user?.role ?? "")} · {user?.workspace_name || "默认工作区"}
        </p>
      </div>
      <form onSubmit={changePassword} className="grid gap-3 rounded-xl border border-border bg-card p-4">
        <h2 className="font-heading text-lg">修改自己的密码</h2>
        <div className="grid gap-1.5">
          <Label htmlFor="current-password">当前密码</Label>
          <Input id="current-password" type="password" value={current} onChange={(event) => setCurrent(event.target.value)} />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="next-password">新密码</Label>
          <Input id="next-password" type="password" value={next} onChange={(event) => setNext(event.target.value)} />
        </div>
        <Button type="submit">保存</Button>
        {message ? <p className="text-sm text-primary">{message}</p> : null}
      </form>
      {user?.role === "admin" ? (
        <section className="grid gap-3">
          <h2 className="font-heading text-lg">工作区成员</h2>
          <form onSubmit={createUser} className="grid gap-3 rounded-xl border border-border bg-card p-4 md:grid-cols-2">
            <div className="grid gap-1.5">
              <Label htmlFor="new-username">用户名</Label>
              <Input id="new-username" value={username} onChange={(event) => setUsername(event.target.value)} />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="new-password">初始密码</Label>
              <Input id="new-password" type="password" value={password} onChange={(event) => setPassword(event.target.value)} />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="new-display">显示名</Label>
              <Input id="new-display" value={displayName} onChange={(event) => setDisplayName(event.target.value)} />
            </div>
            <div className="grid gap-1.5">
              <Label htmlFor="new-role">角色</Label>
              <select id="new-role" className="h-9 rounded-lg border border-input bg-background px-2 text-sm" value={role} onChange={(event) => setRole(event.target.value)}>
                <option value="admin">管理员</option>
                <option value="member">成员</option>
                <option value="annotator">标注员</option>
              </select>
            </div>
            <Button type="submit" className="md:col-span-2">
              添加账号
            </Button>
          </form>
          <div className="grid gap-2">
            {(people ?? []).map((account) => (
              <div key={account.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-card px-3 py-2 text-sm">
                <div>
                  <div>{account.display_name || account.username}</div>
                  <div className="text-xs text-muted-foreground">{account.username}</div>
                </div>
                <select className="h-8 rounded-lg border border-input bg-background px-2 text-sm" value={account.role} onChange={(event) => updateRole(account, event.target.value)}>
                  <option value="admin">管理员</option>
                  <option value="member">成员</option>
                  <option value="annotator">标注员</option>
                </select>
              </div>
            ))}
          </div>
        </section>
      ) : null}
      {error ? <p className="text-sm text-destructive">{error}</p> : null}
    </div>
  );
}
