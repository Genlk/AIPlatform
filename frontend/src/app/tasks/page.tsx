"use client";

import { useEffect, useState } from "react";
import { ErrorBlock, LoadingBlock } from "@/components/states";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { kindName, taskName } from "@/lib/labels";
import type { Framework, TaskInfo } from "@/lib/types";

export default function TasksPage() {
  const [tasks, setTasks] = useState<TaskInfo[] | null>(null);
  const [frameworks, setFrameworks] = useState<Framework[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([api<TaskInfo[]>("/api/tasks"), api<Framework[]>("/api/frameworks")])
      .then(([taskRows, frameworkRows]) => {
        setTasks(taskRows);
        setFrameworks(frameworkRows);
      })
      .catch((reason) => setError(reason instanceof Error ? reason.message : "加载失败"));
  }, []);

  if (error) return <ErrorBlock message={error} />;
  if (!tasks) return <LoadingBlock label="正在读取任务目录" />;

  return (
    <div className="mx-auto grid max-w-6xl gap-5">
      <div>
        <h1 className="font-heading text-3xl tracking-tight">任务目录</h1>
          <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
          图像标注按最丰富的几何保存一次。训练前，平台只取出该任务需要的部分。视频、文本和页面各自使用自己的标注，不从图像几何编造。页面任务停在识别和结构，不包含批改。
        </p>
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        {tasks.map((task) => (
          <Card key={task.id}>
            <CardHeader>
              <CardTitle>{task.name}</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-2 text-sm">
              <p>{task.summary}</p>
              <p className="text-muted-foreground">{kindName(task.modality || "image")} · 几何：{task.geometry}</p>
              <p className="text-muted-foreground">{task.derive}</p>
              <p className="text-muted-foreground">{task.limit}</p>
              <div className="flex flex-wrap gap-1 pt-1">
                {frameworks
                  .filter((item) => item.supported_tasks.includes(task.id))
                  .map((item) => (
                    <Badge key={item.id} variant={item.implemented ? "default" : "outline"}>
                      {item.name}
                      {item.implemented ? "" : " · 占位"}
                    </Badge>
                  ))}
              </div>
            </CardContent>
          </Card>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">任务标识：{tasks.map((item) => `${taskName(item.id)} = ${item.id}`).join("，")}</p>
    </div>
  );
}
