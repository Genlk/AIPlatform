"""生成微型视频和文本示例。物体仍是人、自行车、汽车、狗和瓶子。"""

from __future__ import annotations

import json
import struct
import subprocess
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "sample_data" / "video_mini"
TEXT = ROOT / "sample_data" / "text_mini"
SIZE = 64
FRAMES = 8


def main() -> None:
    _write_videos()
    _write_text()
    print(f"已写入 {VIDEO} 和 {TEXT}")


def _write_videos() -> None:
    clips = [
        {
            "stem": "clip_person",
            "category_id": 1,
            "track_id": 1,
            "label": "walk",
            "color": (196, 72, 48),
            "box": lambda index: (6 + index * 4, 18, 22, 30),
            "extra": {"category_id": 5, "track_id": 7, "color": (70, 110, 180), "box": lambda index: (40, 40, 10, 14)},
        },
        {
            "stem": "clip_bicycle",
            "category_id": 2,
            "track_id": 2,
            "label": "ride",
            "color": (48, 140, 72),
            "box": lambda index: (8, 8 + index * 3, 28, 16),
            "extra": None,
        },
        {
            "stem": "clip_car",
            "category_id": 3,
            "track_id": 3,
            "label": "stop",
            "color": (40, 90, 170),
            "box": lambda index: (16, 22, 32, 18),
            "extra": None,
        },
    ]
    videos = []
    tracks = []
    segments = []
    for clip_index, clip in enumerate(clips, start=1):
        frame_dir = VIDEO / "frames" / clip["stem"]
        frame_dir.mkdir(parents=True, exist_ok=True)
        for index in range(FRAMES):
            _write_png(frame_dir / f"{index:03d}.png", clip["color"], clip["box"](index), clip.get("extra"), index)
        video_dir = VIDEO / "videos"
        video_dir.mkdir(parents=True, exist_ok=True)
        target = video_dir / f"{clip['stem']}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "4",
                "-i",
                str(frame_dir / "%03d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(target),
            ],
            check=True,
            capture_output=True,
        )
        videos.append(
            {
                "id": clip_index,
                "file_name": f"videos/{clip['stem']}.mp4",
                "fps": 4,
                "frame_count": FRAMES,
                "width": SIZE,
                "height": SIZE,
                "duration_sec": FRAMES / 4,
            }
        )
        frames = [{"frame": index, "bbox": list(clip["box"](index))} for index in range(FRAMES)]
        tracks.append(
            {
                "id": len(tracks) + 1,
                "video_id": clip_index,
                "category_id": clip["category_id"],
                "track_id": clip["track_id"],
                "frames": frames,
            }
        )
        extra = clip.get("extra")
        if extra:
            tracks.append(
                {
                    "id": len(tracks) + 1,
                    "video_id": clip_index,
                    "category_id": extra["category_id"],
                    "track_id": extra["track_id"],
                    "frames": [{"frame": index, "bbox": list(extra["box"](index))} for index in range(FRAMES)],
                }
            )
        segments.append(
            {
                "id": clip_index,
                "video_id": clip_index,
                "category_id": clip["category_id"],
                "start_sec": 0,
                "end_sec": FRAMES / 4,
                "label": clip["label"],
            }
        )
    document = {
        "videos": videos,
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 2, "name": "bicycle"},
            {"id": 3, "name": "car"},
            {"id": 5, "name": "bottle"},
        ],
        "tracks": tracks,
        "segments": segments,
    }
    (VIDEO / "annotations.json").write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_text() -> None:
    rows = [
        ("t1", "今天有人骑自行车。", "陈述", [("今天", "时间"), ("人", "对象"), ("自行车", "对象")]),
        ("t2", "瓶子放在桌子旁边。", "陈述", [("瓶子", "对象")]),
        ("t3", "汽车停在路边吗？", "疑问", [("汽车", "对象")]),
        ("t4", "狗在门口吗？", "疑问", [("狗", "对象")]),
        ("t5", "明天还有自行车。", "陈述", [("明天", "时间"), ("自行车", "对象")]),
        ("t6", "这是一只狗吗？", "疑问", [("狗", "对象")]),
    ]
    TEXT.mkdir(parents=True, exist_ok=True)
    lines = []
    for doc_id, text, label, spans in rows:
        payload = {
            "id": doc_id,
            "text": text,
            "labels": [label],
            "spans": [{"start": text.index(fragment), "end": text.index(fragment) + len(fragment), "label": span_label} for fragment, span_label in spans],
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    (TEXT / "documents.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_png(path: Path, color: tuple[int, int, int], box: tuple[int, int, int, int], extra: dict | None, index: int) -> None:
    pixels = bytearray([236, 230, 220] * SIZE * SIZE)

    def paint(rect: tuple[int, int, int, int], fill: tuple[int, int, int]) -> None:
        x, y, width, height = rect
        for row in range(y, min(SIZE, y + height)):
            for col in range(x, min(SIZE, x + width)):
                offset = (row * SIZE + col) * 3
                pixels[offset : offset + 3] = bytes(fill)

    paint(box, color)
    if extra:
        paint(extra["box"](index), extra["color"])
    raw = bytearray()
    for row in range(SIZE):
        raw.append(0)
        raw.extend(pixels[row * SIZE * 3 : (row + 1) * SIZE * 3])

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


if __name__ == "__main__":
    main()
