"""合成页面的色板。

示例图和示例网络共用这些颜色，这样没有大模型权重时也能核对指标。
色块不是扫描件，也不是真实笔迹。
"""

from __future__ import annotations

CORNER_COLORS = (
    (220, 30, 30),
    (30, 170, 40),
    (30, 60, 210),
    (230, 190, 20),
)
SHADOW_COLOR = (12, 16, 48)
BACKGROUND_COLOR = (28, 30, 36)
PAGE_COLOR = (242, 242, 236)
ROLE_COLORS = {
    "question": (220, 40, 40),
    "answer": (40, 80, 220),
    "column": (40, 170, 60),
    "answer_sheet": (230, 140, 20),
}
SCRIPT_CHARS = ["0", "1", "2", "A", "B", "+", "=", "中", "文", "人", "数"]


def script_color(char: str) -> tuple[int, int, int]:
    index = SCRIPT_CHARS.index(char)
    return (40 + (37 * index) % 170, 30 + (71 * index) % 150, 50 + (19 * index) % 160)


def token_color(token: str) -> tuple[int, int, int]:
    digest = sum(ord(char) * (index + 3) for index, char in enumerate(token))
    return (40 + digest % 180, 40 + (digest * 3) % 170, 40 + (digest * 7) % 160)
