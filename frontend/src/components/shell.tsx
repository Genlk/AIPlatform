"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Boxes,
  Cpu,
  Database,
  FlaskConical,
  LayoutDashboard,
  Library,
  ListTree,
  Menu,
  Play,
  ScrollText,
  UserRound,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { LoadingBlock } from "@/components/states";
import { API_BASE, api } from "@/lib/api";
import { roleName } from "@/lib/labels";
import { SessionProvider, useSession } from "@/lib/session";
import { cn } from "@/lib/utils";

const NAV = [
  { href: "/", label: "概览", icon: LayoutDashboard, group: "工作台" },
  { href: "/monitor", label: "监控", icon: Activity, group: "工作台" },
  { href: "/datasets", label: "数据集", icon: Database, group: "数据" },
  { href: "/tasks", label: "任务目录", icon: ListTree, group: "数据" },
  { href: "/training", label: "训练", icon: Play, group: "训练" },
  { href: "/experiments", label: "实验", icon: FlaskConical, group: "训练" },
  { href: "/artifacts", label: "产物", icon: Boxes, group: "部署" },
  { href: "/convert", label: "芯片转换", icon: Cpu, group: "部署" },
  { href: "/registry", label: "模型库", icon: Library, group: "部署" },
  { href: "/account", label: "账号", icon: UserRound, group: "参考" },
  { href: "/audit", label: "审计", icon: ScrollText, group: "参考", admin: true },
  { href: "/help", label: "说明", icon: BookOpen, group: "参考" },
];

export function Shell({ children }: { children: React.ReactNode }) {
  return (
    <SessionProvider>
      <ShellFrame>{children}</ShellFrame>
    </SessionProvider>
  );
}

function ShellFrame({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const { user, loading, logout } = useSession();
  const [open, setOpen] = useState(false);
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    let stop = false;
    const ping = () => {
      api<{ status: string }>("/api/health")
        .then(() => {
          if (!stop) setOnline(true);
        })
        .catch(() => {
          if (!stop) setOnline(false);
        });
    };
    ping();
    const timer = window.setInterval(ping, 8000);
    return () => {
      stop = true;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!loading && !user && pathname !== "/login") router.replace("/login");
  }, [loading, user, pathname, router]);

  if (pathname === "/login") {
    return <div className="min-h-screen">{children}</div>;
  }
  if (loading || !user) return <LoadingBlock label="正在确认登录状态" />;

  const visible = NAV.filter((item) => !item.admin || user.role === "admin");
  const groups = visible.reduce<string[]>((acc, item) => {
    if (!acc.includes(item.group)) acc.push(item.group);
    return acc;
  }, []);

  return (
    <div className="min-h-screen md:grid md:grid-cols-[16.5rem_minmax(0,1fr)]">
      {open ? (
        <button
          aria-label="关闭导航"
          className="fixed inset-0 z-30 bg-[#1c1915]/30 md:hidden"
          onClick={() => setOpen(false)}
        />
      ) : null}
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-sidebar-border bg-sidebar px-4 py-5 transition-transform md:static md:w-auto md:translate-x-0",
          open ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <Link href="/" className="mb-6 flex items-center gap-3 px-1" onClick={() => setOpen(false)}>
          <span className="grid size-9 place-items-center rounded-lg bg-primary font-heading text-lg text-primary-foreground">
            K
          </span>
          <span>
            <span className="block font-heading text-lg leading-none tracking-tight">KMLOPS</span>
            <span className="mt-1 block text-xs text-muted-foreground">本地模型工作台</span>
          </span>
        </Link>
        <nav className="flex flex-1 flex-col gap-4 overflow-y-auto">
          {groups.map((group) => (
            <div key={group}>
              <div className="px-2 pb-1 text-[11px] tracking-widest text-muted-foreground">{group}</div>
              <div className="flex flex-col gap-0.5">
                {visible
                  .filter((item) => item.group === group)
                  .map((item) => {
                    const active = item.href === "/" ? pathname === "/" : pathname === item.href || pathname.startsWith(`${item.href}/`);
                    const Icon = item.icon;
                    return (
                      <Link
                        key={item.href}
                        href={item.href}
                        onClick={() => setOpen(false)}
                        className={cn(
                          "flex items-center gap-2 rounded-lg px-2.5 py-2 text-sm",
                          active ? "bg-primary text-primary-foreground" : "text-foreground hover:bg-sidebar-accent",
                        )}
                      >
                        <Icon className="size-4" />
                        {item.label}
                      </Link>
                    );
                  })}
              </div>
            </div>
          ))}
        </nav>
        <div className="mt-4 rounded-lg border border-sidebar-border bg-card px-3 py-2 text-xs text-muted-foreground">
          <div className="text-foreground">{user.display_name || user.username}</div>
          <div className="mt-1">
            {user.username} · {roleName(user.role)}
          </div>
        </div>
      </aside>
      <div className="min-w-0">
        <header className="sticky top-0 z-20 flex items-center justify-between gap-3 border-b border-border bg-background/90 px-4 py-3 backdrop-blur md:px-8">
          <div className="flex items-center gap-2">
            <Button variant="outline" size="icon" className="md:hidden" onClick={() => setOpen(true)} aria-label="打开导航">
              <Menu />
            </Button>
            <div className="text-sm text-muted-foreground">通用训练与部署骨架</div>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span
              className={cn(
                "inline-flex items-center gap-1.5 rounded-full border px-2 py-1",
                online ? "border-primary/30 bg-primary/10 text-primary" : "border-border text-muted-foreground",
              )}
            >
              <span className={cn("size-1.5 rounded-full", online ? "bg-primary" : "bg-destructive")} />
              {online === null ? "正在连接" : online ? "后端在线" : "后端离线"}
            </span>
            <span className="hidden font-mono text-muted-foreground sm:inline">{API_BASE.replace("http://", "")}</span>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                void logout().then(() => router.replace("/login"));
              }}
            >
              退出
            </Button>
          </div>
        </header>
        <main className="px-4 py-6 md:px-8 md:py-8">{children}</main>
      </div>
    </div>
  );
}
