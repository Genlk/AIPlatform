from __future__ import annotations

TASKS: list[dict[str, object]] = [
    {
        "id": "detection",
        "name": "目标检测",
        "summary": "预测每个实例的类别和矩形框。",
        "geometry": "bbox",
        "derive": "可由多边形、掩码、折线或关键点派生矩形框。",
        "limit": "不会凭空生成框以外的几何。",
    },
    {
        "id": "segmentation",
        "name": "实例分割",
        "summary": "使用多边形或 RLE 掩码训练。",
        "geometry": "segmentation",
        "derive": "框可以从掩码派生，但掩码必须原本存在。",
        "limit": "仅有矩形框时会被过滤，不会把框画成掩码。",
    },
    {
        "id": "classification",
        "name": "图像分类",
        "summary": "为整张图片指定一个类别。",
        "geometry": "category",
        "derive": "默认取该图面积最大的实例类别。",
        "limit": "没有实例标注的图片不会得到标签。",
    },
    {
        "id": "keypoints",
        "name": "关键点",
        "summary": "预测类别定义中的关键点坐标。",
        "geometry": "keypoints",
        "derive": "可见关键点可以派生矩形框。",
        "limit": "没有关键点的标注会被过滤。",
    },
    {
        "id": "line_detection",
        "name": "折线检测",
        "summary": "读取标注上的 polyline 扩展字段。",
        "geometry": "polyline",
        "derive": "折线点列可以派生矩形框。",
        "limit": "其余字段仍是标准 COCO，不读 polyline 的训练器可以忽略它。",
    },
]


def list_tasks() -> list[dict[str, object]]:
    return TASKS


def task_ids() -> list[str]:
    return [str(item["id"]) for item in TASKS]
