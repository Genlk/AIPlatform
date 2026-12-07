export const TASK_NAME: Record<string, string> = {
  detection: "目标检测",
  segmentation: "实例分割",
  classification: "图像分类",
  keypoints: "关键点",
  line_detection: "折线检测",
  video_tracking: "逐帧检测与跟踪",
  video_action: "视频分类",
  text_classification: "文本分类",
  sequence_labeling: "序列标注",
  page_preprocess: "页面预处理",
  layout_analysis: "版面分析与切题",
  script_recognition: "印刷与手写识别",
  expression_recognition: "公式与表达式识别",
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
  page: "页面",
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
  track_accuracy: "跟踪准确率",
  span_f1: "片段 F1",
  corner_error: "页角误差",
  page_iou: "页面重叠",
  shadow_iou: "阴影重叠",
  role_f1: "角色 F1",
  order_accuracy: "阅读顺序",
  column_accuracy: "栏号",
  region_iou: "区域重叠",
  cer: "字符错误率",
  wer: "词错误率",
  line_iou: "行框重叠",
  cer_printed: "印刷体字符错误率",
  cer_handwritten: "手写字符错误率",
  formula_token_error: "公式符号错误率",
  formula_structure: "公式结构",
  expr_structure: "表达式结构",
};

export const ACTION_NAME: Record<string, string> = {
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
