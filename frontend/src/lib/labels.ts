export const TASK_NAME: Record<string, string> = {
  detection: "目标检测",
  segmentation: "实例分割",
  classification: "图像分类",
  keypoints: "关键点",
  line_detection: "折线检测",
};

export const STATUS_NAME: Record<string, string> = {
  queued: "排队",
  running: "运行中",
  succeeded: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

export const CATEGORY_ZH: Record<string, string> = {
  person: "人",
  bicycle: "自行车",
  car: "汽车",
  dog: "狗",
  bottle: "瓶子",
};

export const KIND_NAME: Record<string, string> = {
  image: "图像",
  video: "视频",
  text: "文本",
};

export const ROLE_NAME: Record<string, string> = {
  admin: "管理员",
  member: "成员",
  annotator: "标注员",
};

export const ANNOTATION_STATUS: Record<string, string> = {
  created: "已创建",
  annotation: "标注中",
  completed: "待回写",
  frozen: "已冻结",
  failed: "失败",
};

export function taskName(id: string) {
  return TASK_NAME[id] ?? id;
}

export function kindName(id: string) {
  return KIND_NAME[id] ?? id;
}

export function roleName(id: string) {
  return ROLE_NAME[id] ?? id;
}

export function annotationStatusName(id: string) {
  return ANNOTATION_STATUS[id] ?? id;
}

export function statusName(id: string) {
  return STATUS_NAME[id] ?? id;
}

export function categoryName(name: string) {
  return CATEGORY_ZH[name] ? `${CATEGORY_ZH[name]}（${name}）` : name;
}

export function formatBytes(size: number) {
  if (!size) return "0 B";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / 1024 / 1024).toFixed(2)} MB`;
}

export function formatTime(value: string) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", { hour12: false });
}

export const METRIC_NAME: Record<string, string> = {
  loss: "损失",
  accuracy: "准确率",
  bbox_iou: "框 IoU",
  mask_iou: "掩码 IoU",
  keypoint_distance: "关键点距离",
  line_distance: "折线距离",
};

export function metricName(id: string) {
  return METRIC_NAME[id] ?? id;
}

export function gateStatusName(id: string) {
  if (id === "passed") return "门禁通过";
  if (id === "failed") return "门禁未过";
  if (id === "pending") return "待评估";
  return "";
}

export function releaseKindName(id: string) {
  if (id === "onnx") return "ONNX";
  if (id === "package") return "芯片包";
  return id;
}
