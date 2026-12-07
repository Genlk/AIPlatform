from __future__ import annotations

TASKS: list[dict[str, object]] = [
    {
        "id": "detection",
        "name": "目标检测",
        "summary": "预测每个实例的类别和矩形框。",
        "geometry": "bbox",
        "derive": "可由多边形、掩码、折线或关键点派生矩形框。",
        "limit": "不会凭空生成框以外的几何。",
        "modality": "image",
    },
    {
        "id": "segmentation",
        "name": "实例分割",
        "summary": "使用多边形或 RLE 掩码训练。",
        "geometry": "segmentation",
        "derive": "框可以从掩码派生，但掩码必须原本存在。",
        "limit": "仅有矩形框时会被过滤，不会把框画成掩码。",
        "modality": "image",
    },
    {
        "id": "classification",
        "name": "图像分类",
        "summary": "为整张图片指定一个类别。",
        "geometry": "category",
        "derive": "默认取该图面积最大的实例类别。",
        "limit": "没有实例标注的图片不会得到标签。",
        "modality": "image",
    },
    {
        "id": "keypoints",
        "name": "关键点",
        "summary": "预测类别定义中的关键点坐标。",
        "geometry": "keypoints",
        "derive": "可见关键点可以派生矩形框。",
        "limit": "没有关键点的标注会被过滤。",
        "modality": "image",
    },
    {
        "id": "line_detection",
        "name": "折线检测",
        "summary": "读取标注上的 polyline 扩展字段。",
        "geometry": "polyline",
        "derive": "折线点列可以派生矩形框。",
        "limit": "其余字段仍是标准 COCO，不读 polyline 的训练器可以忽略它。",
        "modality": "image",
    },
    {
        "id": "video_tracking",
        "name": "逐帧检测与跟踪",
        "summary": "按帧预测类别、矩形框和跟踪编号。",
        "geometry": "bbox+track",
        "derive": "读取 tracks.frames 里的框。同一帧有多个框时，示例网络只监督面积最大的一个。",
        "limit": "不从片段分类编造框。帧图放在 frames/<视频名>/；没有帧图时，本机有 ffmpeg 才会抽帧。",
        "modality": "video",
    },
    {
        "id": "video_action",
        "name": "视频分类",
        "summary": "对动作片段或整段视频给出一个类别。",
        "geometry": "segment",
        "derive": "优先使用 segments 的 label。没有片段时，用跟踪类别代表整段视频。",
        "limit": "示例网络把片段中的若干帧取平均后再分类，不是完整的时序模型。",
        "modality": "video",
    },
    {
        "id": "text_classification",
        "name": "文本分类",
        "summary": "给整篇文档一个类别。",
        "geometry": "labels",
        "derive": "使用 JSONL 的 labels。一篇有多个标签时取第一个。",
        "limit": "图像里的文字不走这条任务。没有 labels 的文档不会成为样本。",
        "modality": "text",
    },
    {
        "id": "sequence_labeling",
        "name": "序列标注",
        "summary": "给文本里的片段打标签。",
        "geometry": "spans",
        "derive": "使用 JSONL 的 spans，字段是 start、end 和 label。",
        "limit": "示例网络按字符标注，超过序列长度的部分会被截断。没有 spans 的文档不会成为样本。",
        "modality": "text",
    },
    {
        "id": "page_preprocess",
        "name": "页面预处理",
        "summary": "预测页面四角和阴影区域，作为后面识别任务的几何校正。",
        "geometry": "quad+shadow",
        "derive": "读取 pages.quad，阴影多边形写在 pages.shadow。",
        "limit": "不把页边换成检测框，也不从矩形框编造四角。",
        "modality": "page",
    },
    {
        "id": "layout_analysis",
        "name": "版面分析与切题",
        "summary": "区分题目、作答、栏目和答题卡区域，并保留阅读顺序。",
        "geometry": "region+order",
        "derive": "读取 role、reading_order、column_id，可选 parent_id。",
        "limit": "评测用角色 F1、顺序和栏号。不用检测 mAP 代替切题。",
        "modality": "page",
    },
    {
        "id": "script_recognition",
        "name": "印刷与手写识别",
        "summary": "识别印刷体或手写的中英文文本，并给出每一行的框。",
        "geometry": "text+bbox",
        "derive": "读取 text、script、lang 和行框。",
        "limit": "门禁用字符错误率和词错误率。示例网络的行数和每行长度有上限。",
        "modality": "page",
    },
    {
        "id": "expression_recognition",
        "name": "公式与表达式识别",
        "summary": "公式导出 LaTeX 符号树；口算和竖式按表达式结构识别。",
        "geometry": "tokens+tree",
        "derive": "公式读 tokens 与 latex；口算读 expression；竖式读 vertical。",
        "limit": "字符串相同但解析不成结构时不算对，也不按数值是否算对给分。",
        "modality": "page",
    },
]


def list_tasks() -> list[dict[str, object]]:
    return TASKS


def task_ids() -> list[str]:
    return [str(item["id"]) for item in TASKS]


def modality_of(task_id: str) -> str:
    for item in TASKS:
        if item["id"] == task_id:
            return str(item.get("modality") or "image")
    raise KeyError(task_id)
