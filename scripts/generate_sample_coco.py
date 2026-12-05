#!/usr/bin/env python3
"""生成微型合成 COCO 示例。几何全部由代码绘制，不包含外部素材。"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sample_data" / "coco_mini"
WIDTH = 320
HEIGHT = 240

KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
SKELETON = [
    [16, 14],
    [14, 12],
    [17, 15],
    [15, 13],
    [12, 13],
    [6, 12],
    [7, 13],
    [6, 7],
    [6, 8],
    [7, 9],
    [8, 10],
    [9, 11],
    [2, 3],
    [1, 2],
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 6],
    [5, 7],
]


def rflat(values: list[float]) -> list[float]:
    return [round(float(value), 1) for value in values]


def bbox_of(*flats: list[float], pad: float = 2) -> list[float]:
    xs: list[float] = []
    ys: list[float] = []
    for flat in flats:
        xs.extend(flat[0::2])
        ys.extend(flat[1::2])
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_y, max_y = min(ys) - pad, max(ys) + pad
    return [round(min_x, 1), round(min_y, 1), round(max_x - min_x, 1), round(max_y - min_y, 1)]


def area_of(bbox: list[float]) -> float:
    return round(bbox[2] * bbox[3], 1)


def circle(cx: float, cy: float, radius: float, steps: int = 16) -> list[float]:
    points: list[float] = []
    for index in range(steps):
        angle = 2 * math.pi * index / steps
        points.extend([cx + radius * math.cos(angle), cy + radius * math.sin(angle)])
    return rflat(points)


def shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(channel * factor))) for channel in color)  # type: ignore[return-value]


def canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), (236, 230, 218))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 156), fill=(226, 220, 208))
    draw.rectangle((0, 168, WIDTH, HEIGHT), fill=(210, 201, 184))
    draw.line((0, 168, WIDTH, 168), fill=(186, 176, 158), width=2)
    return image, draw


def polygon(draw: ImageDraw.ImageDraw, flat: list[float], fill: tuple[int, int, int]) -> None:
    draw.polygon(flat, fill=fill, outline=shade(fill, 0.72))


def ann(
    category_id: int,
    bbox: list[float] | None = None,
    segmentation: list[list[float]] | None = None,
    keypoints: list[float] | None = None,
    polyline: list[float] | None = None,
) -> dict:
    record: dict = {"category_id": category_id, "iscrowd": 0}
    if bbox is not None:
        record["bbox"] = bbox
        record["area"] = area_of(bbox)
    elif segmentation:
        record["area"] = area_of(bbox_of(*segmentation, pad=0))
    elif polyline:
        record["area"] = area_of(bbox_of(polyline, pad=0))
    else:
        record["area"] = 0
    if segmentation is not None:
        record["segmentation"] = segmentation
    if keypoints is not None:
        record["keypoints"] = keypoints
        record["num_keypoints"] = sum(1 for index in range(2, len(keypoints), 3) if keypoints[index] > 0)
    if polyline is not None:
        record["polyline"] = polyline
    return record


def person_spec(cx: float, foot_y: float, height: float) -> dict:
    radius = height * 0.12
    top = foot_y - height
    head = (cx, top + radius + 2)
    shoulder_y = top + radius * 2 + height * 0.08
    hip_y = foot_y - height * 0.46
    span = height * 0.18
    torso = rflat(
        [
            cx - span,
            shoulder_y,
            cx + span,
            shoulder_y,
            cx + span * 0.72,
            hip_y,
            cx + span * 0.42,
            foot_y,
            cx + span * 0.08,
            foot_y,
            cx,
            hip_y + height * 0.05,
            cx - span * 0.08,
            foot_y,
            cx - span * 0.42,
            foot_y,
            cx - span * 0.72,
            hip_y,
        ]
    )
    head_poly = circle(*head, radius)
    joints = [
        (cx, head[1] + radius * 0.15),
        (cx - radius * 0.35, head[1] - radius * 0.15),
        (cx + radius * 0.35, head[1] - radius * 0.15),
        (cx - radius * 0.9, head[1]),
        (cx + radius * 0.9, head[1]),
        (cx - span * 0.85, shoulder_y),
        (cx + span * 0.85, shoulder_y),
        (cx - span * 1.25, (shoulder_y + hip_y) / 2),
        (cx + span * 1.25, (shoulder_y + hip_y) / 2),
        (cx - span * 1.35, hip_y),
        (cx + span * 1.35, hip_y),
        (cx - span * 0.45, hip_y),
        (cx + span * 0.45, hip_y),
        (cx - span * 0.4, (hip_y + foot_y) / 2),
        (cx + span * 0.4, (hip_y + foot_y) / 2),
        (cx - span * 0.34, foot_y - 2),
        (cx + span * 0.34, foot_y - 2),
    ]
    keypoints: list[float] = []
    for x, y in joints:
        keypoints.extend([round(x, 1), round(y, 1), 2])
    box = bbox_of(torso, head_poly)
    return {"torso": torso, "head": head_poly, "head_center": head, "radius": radius, "keypoints": keypoints, "bbox": box}


def draw_person(draw: ImageDraw.ImageDraw, spec: dict) -> None:
    skin = (214, 164, 130)
    cloth = (196, 98, 45)
    polygon(draw, spec["torso"], cloth)
    cx, cy = spec["head_center"]
    radius = spec["radius"]
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=skin, outline=shade(skin, 0.75))


def bicycle_spec(cx: float, ground_y: float, scale: float = 1.0) -> dict:
    radius = 22 * scale
    cy = ground_y - radius
    rear = (cx - 38 * scale, cy)
    front = (cx + 38 * scale, cy)
    bracket = (cx - 2 * scale, cy + radius * 0.15)
    handle = (cx + 26 * scale, cy - 36 * scale)
    seat = (cx - 18 * scale, cy - 32 * scale)
    frame = rflat([*rear, *bracket, *front, *handle, *seat])
    rear_poly = circle(*rear, radius)
    front_poly = circle(*front, radius)
    box = bbox_of(rear_poly, front_poly, frame)
    return {
        "rear": rear,
        "front": front,
        "radius": radius,
        "frame": frame,
        "segmentation": [rear_poly, front_poly],
        "bbox": box,
    }


def draw_bicycle(draw: ImageDraw.ImageDraw, spec: dict) -> None:
    color = (14, 124, 102)
    draw.line(spec["frame"], fill=color, width=4)
    for center in (spec["rear"], spec["front"]):
        x, y = center
        radius = spec["radius"]
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=4)


def car_spec(x: float, y: float, width: float, height: float) -> dict:
    body = rflat(
        [
            x,
            y + height * 0.42,
            x + width * 0.18,
            y + height * 0.42,
            x + width * 0.30,
            y + height * 0.08,
            x + width * 0.68,
            y + height * 0.08,
            x + width * 0.82,
            y + height * 0.42,
            x + width,
            y + height * 0.42,
            x + width,
            y + height * 0.78,
            x,
            y + height * 0.78,
        ]
    )
    roof = rflat(
        [
            x + width * 0.22,
            y + height * 0.40,
            x + width * 0.34,
            y + height * 0.10,
            x + width * 0.66,
            y + height * 0.10,
            x + width * 0.78,
            y + height * 0.40,
        ]
    )
    wheel_r = height * 0.16
    rear = (x + width * 0.24, y + height * 0.78)
    front = (x + width * 0.76, y + height * 0.78)
    wheels = [circle(*rear, wheel_r, 12), circle(*front, wheel_r, 12)]
    box = bbox_of(body, *wheels)
    return {"body": body, "roof": roof, "wheels": [(rear, wheel_r), (front, wheel_r)], "segmentation": [body, *wheels], "bbox": box}


def draw_car(draw: ImageDraw.ImageDraw, spec: dict) -> None:
    polygon(draw, spec["body"], (30, 77, 140))
    for (x, y), radius in spec["wheels"]:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(54, 48, 43))
    draw.line(spec["roof"], fill=(232, 236, 240), width=2)


def dog_spec(cx: float, cy: float, scale: float = 1.0) -> dict:
    body = circle(cx, cy, 28 * scale, 18)
    # stretch body by rewriting x
    stretched: list[float] = []
    for index, value in enumerate(body):
        if index % 2 == 0:
            stretched.append(cx + (value - cx) * 1.7)
        else:
            stretched.append(value)
    body = rflat(stretched)
    head = circle(cx + 42 * scale, cy - 16 * scale, 16 * scale, 14)
    box = bbox_of(body, head)
    return {"body": body, "head": head, "bbox": box}


def draw_dog(draw: ImageDraw.ImageDraw, spec: dict) -> None:
    polygon(draw, spec["body"], (138, 96, 60))
    polygon(draw, spec["head"], (156, 112, 74))


def bottle_spec(x: float, y: float, width: float, height: float) -> dict:
    poly = rflat(
        [
            x + width * 0.30,
            y,
            x + width * 0.70,
            y,
            x + width * 0.70,
            y + height * 0.22,
            x + width * 0.92,
            y + height * 0.38,
            x + width * 0.92,
            y + height,
            x + width * 0.08,
            y + height,
            x + width * 0.08,
            y + height * 0.38,
            x + width * 0.30,
            y + height * 0.22,
        ]
    )
    return {"poly": poly, "bbox": bbox_of(poly, pad=1)}


def draw_bottle(draw: ImageDraw.ImageDraw, spec: dict) -> None:
    polygon(draw, spec["poly"], (92, 77, 122))


def shadow(draw: ImageDraw.ImageDraw, cx: float, y: float, rx: float) -> None:
    draw.ellipse((cx - rx, y - 5, cx + rx, y + 5), fill=(206, 198, 182))


def build() -> None:
    images_dir = OUT / "images"
    if images_dir.exists():
        for path in images_dir.glob("*.png"):
            path.unlink()
    images_dir.mkdir(parents=True, exist_ok=True)

    scenes: list[tuple[Image.Image, list[dict]]] = []

    def add(image: Image.Image, items: list[dict]) -> None:
        scenes.append((image, items))

    # 1 人（完整）+ 汽车（只有框）
    image, draw = canvas()
    person = person_spec(88, 214, 156)
    car = car_spec(168, 118, 128, 78)
    shadow(draw, 88, 214, 28)
    shadow(draw, 230, 196, 48)
    draw_person(draw, person)
    draw_car(draw, car)
    add(
        image,
        [
            ann(1, bbox=person["bbox"], segmentation=[person["torso"], person["head"]], keypoints=person["keypoints"]),
            ann(3, bbox=car["bbox"]),
        ],
    )

    # 2 自行车：无框，有分割和折线；瓶子：只有分割
    image, draw = canvas()
    bike = bicycle_spec(120, 202, 1.15)
    bottle = bottle_spec(236, 92, 42, 96)
    shadow(draw, 120, 196, 62)
    draw_bicycle(draw, bike)
    draw_bottle(draw, bottle)
    add(
        image,
        [
            ann(2, segmentation=bike["segmentation"], polyline=bike["frame"]),
            ann(5, segmentation=[bottle["poly"]]),
        ],
    )

    # 3 人 + 狗
    image, draw = canvas()
    person = person_spec(96, 214, 150)
    dog = dog_spec(214, 176, 1.05)
    shadow(draw, 96, 214, 26)
    shadow(draw, 214, 198, 40)
    draw_person(draw, person)
    draw_dog(draw, dog)
    add(
        image,
        [
            ann(1, bbox=person["bbox"], segmentation=[person["torso"], person["head"]], keypoints=person["keypoints"]),
            ann(4, bbox=dog["bbox"], segmentation=[dog["body"], dog["head"]]),
        ],
    )

    # 4 汽车完整（含车顶折线）+ 瓶子只有框
    image, draw = canvas()
    car = car_spec(36, 112, 168, 86)
    bottle = bottle_spec(250, 108, 36, 80)
    shadow(draw, 120, 196, 70)
    draw_car(draw, car)
    draw_bottle(draw, bottle)
    add(
        image,
        [
            ann(3, bbox=car["bbox"], segmentation=car["segmentation"], polyline=car["roof"]),
            ann(5, bbox=bottle["bbox"]),
        ],
    )

    # 5 单人近景
    image, draw = canvas()
    person = person_spec(168, 220, 188)
    shadow(draw, 168, 220, 34)
    draw_person(draw, person)
    add(image, [ann(1, bbox=person["bbox"], segmentation=[person["torso"], person["head"]], keypoints=person["keypoints"])])

    # 6 人 + 自行车（完整）
    image, draw = canvas()
    person = person_spec(70, 210, 140)
    bike = bicycle_spec(196, 204, 1.05)
    shadow(draw, 70, 210, 24)
    shadow(draw, 196, 196, 54)
    draw_person(draw, person)
    draw_bicycle(draw, bike)
    add(
        image,
        [
            ann(1, bbox=person["bbox"], segmentation=[person["torso"], person["head"]], keypoints=person["keypoints"]),
            ann(2, bbox=bike["bbox"], segmentation=bike["segmentation"], polyline=bike["frame"]),
        ],
    )

    # 7 狗
    image, draw = canvas()
    dog = dog_spec(156, 168, 1.35)
    shadow(draw, 156, 206, 58)
    draw_dog(draw, dog)
    add(image, [ann(4, bbox=dog["bbox"], segmentation=[dog["body"], dog["head"]])])

    # 8 两只瓶子，都有框和分割
    image, draw = canvas()
    left = bottle_spec(78, 78, 48, 112)
    right = bottle_spec(188, 96, 40, 96)
    draw_bottle(draw, left)
    draw_bottle(draw, right)
    add(
        image,
        [
            ann(5, bbox=left["bbox"], segmentation=[left["poly"]]),
            ann(5, bbox=right["bbox"], segmentation=[right["poly"]]),
        ],
    )

    # 9 汽车只有框；狗只有分割
    image, draw = canvas()
    car = car_spec(28, 120, 140, 76)
    dog = dog_spec(236, 176, 0.95)
    shadow(draw, 98, 196, 56)
    draw_car(draw, car)
    draw_dog(draw, dog)
    add(image, [ann(3, bbox=car["bbox"]), ann(4, segmentation=[dog["body"], dog["head"]])])

    # 10 人、自行车折线、瓶子分割
    image, draw = canvas()
    person = person_spec(64, 212, 146)
    bike = bicycle_spec(176, 204, 0.95)
    bottle = bottle_spec(262, 104, 34, 78)
    shadow(draw, 64, 212, 22)
    draw_person(draw, person)
    draw_bicycle(draw, bike)
    draw_bottle(draw, bottle)
    add(
        image,
        [
            ann(1, bbox=person["bbox"], segmentation=[person["torso"], person["head"]], keypoints=person["keypoints"]),
            ann(2, polyline=bike["frame"]),
            ann(5, segmentation=[bottle["poly"]]),
        ],
    )

    # 11 汽车完整 + 人
    image, draw = canvas()
    car = car_spec(24, 124, 150, 80)
    person = person_spec(236, 214, 150)
    shadow(draw, 100, 198, 60)
    shadow(draw, 236, 214, 24)
    draw_car(draw, car)
    draw_person(draw, person)
    add(
        image,
        [
            ann(3, bbox=car["bbox"], segmentation=car["segmentation"], polyline=car["roof"]),
            ann(1, bbox=person["bbox"], segmentation=[person["torso"], person["head"]], keypoints=person["keypoints"]),
        ],
    )

    # 12 狗完整，瓶子只有框，一条独立折线（仍挂在自行车类别上，便于折线任务）
    image, draw = canvas()
    dog = dog_spec(86, 176, 1.1)
    bottle = bottle_spec(196, 100, 38, 88)
    curb = rflat([18, 188, 90, 176, 170, 182, 250, 168, 308, 174])
    shadow(draw, 86, 204, 42)
    draw_dog(draw, dog)
    draw_bottle(draw, bottle)
    draw.line(curb, fill=(14, 124, 102), width=4)
    add(
        image,
        [
            ann(4, bbox=dog["bbox"], segmentation=[dog["body"], dog["head"]]),
            ann(5, bbox=bottle["bbox"]),
            ann(2, polyline=curb),
        ],
    )

    images = []
    annotations = []
    ann_id = 1
    for index, (image, items) in enumerate(scenes, start=1):
        file_name = f"images/img_{index:02d}.png"
        image.save(images_dir / f"img_{index:02d}.png")
        images.append(
            {
                "id": index,
                "file_name": file_name,
                "width": WIDTH,
                "height": HEIGHT,
                "license": 1,
            }
        )
        for item in items:
            annotations.append({"id": ann_id, "image_id": index, **item})
            ann_id += 1

    document = {
        "info": {
            "description": "常见物体微型示例，供本地验证数据导入、任务投影和训练导出。",
            "version": "1.0",
            "year": 2026,
            "contributor": "KMLOPS",
            "date_created": "2026-12-02",
        },
        "licenses": [{"id": 1, "name": "MIT", "url": ""}],
        "images": images,
        "annotations": annotations,
        "categories": [
            {
                "id": 1,
                "name": "person",
                "supercategory": "person",
                "keypoints": KEYPOINTS,
                "skeleton": SKELETON,
            },
            {"id": 2, "name": "bicycle", "supercategory": "vehicle"},
            {"id": 3, "name": "car", "supercategory": "vehicle"},
            {"id": 4, "name": "dog", "supercategory": "animal"},
            {"id": 5, "name": "bottle", "supercategory": "kitchen"},
        ],
    }
    (OUT / "annotations.json").write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(images)} images and {len(annotations)} annotations to {OUT}")


if __name__ == "__main__":
    build()
