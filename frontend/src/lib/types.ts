export type Dataset = {
  id: string;
  name: string;
  description: string;
  kind?: "image" | "video" | "text" | string;
  text_kind?: string;
  created_at: string;
  latest_version: number | null;
  image_count: number;
  annotation_count: number;
  category_count: number;
  version_count: number;
  versions?: VersionMeta[];
};

export type VersionMeta = {
  version: number;
  note: string;
  created_at: string;
  image_count: number;
  annotation_count: number;
  category_count: number;
};

export type Category = {
  id: number;
  name: string;
  supercategory?: string;
  keypoints?: string[];
  skeleton?: number[][];
};

export type ImageRow = {
  id: number;
  file_name: string;
  width: number;
  height: number;
  annotation_count: number;
  url: string;
};

export type VersionDetail = {
  dataset_id: string;
  kind?: string;
  text_kind?: string;
  version: number;
  note: string;
  created_at: string;
  image_count: number;
  annotation_count: number;
  category_count: number;
  categories: Category[];
  images: ImageRow[];
  videos?: VideoRow[];
  tracks?: VideoTrack[];
  segments?: VideoSegment[];
  documents?: TextDocument[];
  document_count?: number;
  annotations?: PageMark[];
  pages?: PageGeometry[];
  expressions?: PageExpression[];
};

export type PageMark = Annotation & {
  role?: string;
  reading_order?: number;
  column_id?: number;
  parent_id?: number;
  text?: string;
  script?: string;
  lang?: string;
};

export type PageGeometry = {
  image_id: number;
  quad: number[];
  shadow?: number[][];
};

export type PageExpression = {
  id: number;
  image_id: number;
  kind: string;
  tokens?: string[];
  latex?: string;
  bbox?: number[];
  expression?: { op?: string; num?: string; args?: unknown[] };
  vertical?: { operator?: string; operands?: string[]; result?: string };
};

export type VideoRow = {
  id: number;
  file_name: string;
  fps?: number;
  frame_count?: number;
  width?: number;
  height?: number;
  duration_sec?: number;
  url?: string;
};

export type VideoTrack = {
  id: number;
  video_id: number;
  category_id: number;
  track_id?: number;
  frames: { frame: number; bbox?: number[]; polyline?: number[] }[];
};

export type VideoSegment = {
  id: number;
  video_id: number;
  category_id: number;
  start_sec: number;
  end_sec: number;
  label?: string;
};

export type TextDocument = {
  id: string | number;
  text: string;
  labels?: string[];
  spans?: { start: number; end: number; label: string }[];
  image?: string;
  bbox?: number[];
};

export type AnnotationTask = {
  id: string;
  dataset_id: string;
  version: number;
  status: string;
  mode: string;
  tool?: string;
  external_id?: string;
  cvat_url: string;
  error: string;
  webhook_note: string;
  result_version: number | null;
  created_at: string;
};

export type AnnotationService = {
  mode: string;
  reachable: boolean;
  ui_url: string;
  webhook_configured: boolean;
  label_studio?: {
    mode: string;
    reachable: boolean;
    ui_url: string;
    webhook_configured: boolean;
  };
};

export type SessionUser = {
  id: string;
  username: string;
  display_name: string;
  role: string;
  workspace_name: string;
};

export type Segmentation = number[][] | { size: number[]; counts: string | number[] };

export type Annotation = {
  id: number;
  image_id: number;
  category_id: number;
  bbox?: number[];
  segmentation?: Segmentation;
  keypoints?: number[];
  num_keypoints?: number;
  polyline?: number[];
  area?: number;
  derived_fields?: string[];
  bbox_source?: string;
};

export type TaskInfo = {
  id: string;
  name: string;
  summary: string;
  geometry: string;
  derive: string;
  limit: string;
  modality?: string;
};

export type Framework = {
  id: string;
  name: string;
  description: string;
  supported_tasks: string[];
  implemented: boolean;
};

export type PluginOption = string | { value: string; label: string };

export type PluginField = {
  key: string;
  label: string;
  type: "number" | "select" | string;
  min?: number;
  max?: number;
  default?: string | number;
  options?: PluginOption[];
};

export type Plugin = {
  id: string;
  name: string;
  description: string;
  soc_family: string;
  vendor?: string;
  docs_url?: string;
  install_hint?: string;
  implemented: boolean;
  config_schema: { fields: PluginField[] };
};

export type GateCheck = {
  metric: string;
  op: string;
  threshold: number;
  value?: number | null;
  passed?: boolean;
  reason?: string;
};

export type GateSpec = {
  name: string;
  task?: string;
  description?: string;
  checks: GateCheck[];
  updated_at?: string;
};

export type GateCatalog = {
  tasks: Record<string, GateSpec>;
};

export type PackageRef = {
  id: string;
  plugin_id: string;
  status: string;
  ready: boolean;
  created_at: string;
};

export type ReleaseRef = {
  series_id: string;
  series_name: string;
  version: number;
  kind: string;
  active: boolean;
};

export type Metric = {
  epoch: number;
  epochs: number;
  loss: number;
  accuracy?: number;
  bbox_iou?: number;
  mask_iou?: number;
  keypoint_distance?: number;
  line_distance?: number;
  track_accuracy?: number;
  span_f1?: number;
};

export type TrainJob = {
  id: string;
  dataset_id: string;
  dataset_name: string;
  version: number;
  task: string;
  framework: string;
  config: Record<string, number | string>;
  status: string;
  error: string;
  metrics: Metric[];
  artifact_id: string;
  artifact_size: number;
  hyperparameters?: Record<string, number | string>;
  gate?: GateSpec | null;
  gate_status?: string;
  gate_result?: { passed: boolean; checks: GateCheck[]; epoch?: number | null } | null;
  exported?: boolean;
  packages?: PackageRef[];
  releases?: ReleaseRef[];
  created_at: string;
  started_at: string;
  finished_at: string;
};

export type Artifact = {
  id: string;
  job_id: string;
  dataset_id: string;
  dataset_name: string;
  version: number;
  task: string;
  framework: string;
  file_name: string;
  size_bytes: number;
  created_at: string;
  classes: { index: number; category_id: number; name: string }[];
  outputs: string[];
  image_size?: number;
  released?: boolean;
};

export type ConvertJob = {
  id: string;
  artifact_id: string;
  job_id?: string;
  plugin_id: string;
  config: Record<string, string | number>;
  status: string;
  error: string;
  task: string;
  framework: string;
  created_at: string;
  started_at: string;
  finished_at: string;
  ready: boolean;
};

export type Overview = {
  datasets: number;
  train_jobs: number;
  running_jobs: number;
  artifacts: number;
  convert_jobs: number;
  gates_passed?: number;
  gates_failed?: number;
  registered_models?: number;
  sample_dataset_id: string | null;
  recent_jobs: TrainJob[];
  recent_converts: ConvertJob[];
  recent_releases?: ModelReleaseRow[];
};

export type ModelVersion = {
  id: string;
  version: number;
  kind: string;
  job_id: string;
  artifact_id: string;
  convert_job_id: string;
  file_name: string;
  size_bytes: number;
  note: string;
  created_at: string;
  active: boolean;
};

export type ModelSeries = {
  id: string;
  name: string;
  task: string;
  description: string;
  active_version: number;
  version_count: number;
  created_at: string;
  active: ModelVersion | null;
  versions?: ModelVersion[];
};

export type ModelReleaseRow = {
  series_id: string;
  name: string;
  task: string;
  version: number;
  kind: string;
  active: boolean;
  created_at: string;
};

export type Projection = {
  task: string;
  summary: {
    images: number;
    images_with_labels: number;
    annotations_in: number;
    annotations_out: number;
    derived_bbox: number;
    dropped: number;
    notes: string[];
  };
  coco: {
    annotations: Annotation[];
    categories: Category[];
  };
};
