"""厂商插件共用的探测和调用。

这里不携带任何厂商安装包。转换时才去本机查找解释器或可执行文件。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable


def select_field(key: str, label: str, options: list[tuple[str, str]], default: str) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "type": "select",
        "default": default,
        "options": [{"value": value, "label": text} for value, text in options],
    }


def require_choice(config: dict[str, Any], key: str, allowed: dict[str, Any], label: str) -> str:
    value = str(config.get(key, "")).strip()
    if value not in allowed:
        names = "、".join(allowed)
        raise ValueError(f"{label}只能是这些官方取值：{names}")
    return value


def image_files(directory: Path | None, limit: int = 64) -> list[Path]:
    if directory is None or not directory.exists():
        return []
    suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    found = [path for path in sorted(directory.rglob("*")) if path.is_file() and path.suffix.lower() in suffixes]
    return found[:limit]


def write_list_file(paths: list[Path], dest: Path) -> Path:
    dest.write_text("".join(f"{path.resolve()}\n" for path in paths), encoding="utf-8")
    return dest


def stage_images(paths: list[Path], dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = dest_dir / path.name
        if target.exists():
            target = dest_dir / f"{path.stem}-{path.stat().st_ino}{path.suffix}"
        shutil.copyfile(path, target)
    return dest_dir


def run_command(argv: list[str], cwd: Path, log: Callable[[str], None]) -> None:
    shown = " ".join(argv)
    log(f"执行：{shown}")
    completed = subprocess.run(argv, cwd=str(cwd), capture_output=True)
    stdout = completed.stdout.decode("utf-8", "replace").strip()
    stderr = completed.stderr.decode("utf-8", "replace").strip()
    if stdout:
        log(stdout[-4000:])
    if completed.returncode != 0:
        detail = (stderr or stdout or f"退出码 {completed.returncode}")[-2000:]
        raise RuntimeError(f"工具链命令失败：{detail}")
    if stderr:
        log(stderr[-2000:])


def _distribution_names(python: str) -> set[str] | None:
    if not python or not Path(python).exists():
        return None
    script = (
        "import importlib.metadata as meta\n"
        "names=[]\n"
        "for dist in meta.distributions():\n"
        "    name=(dist.metadata.get('Name') or '').lower().replace('_','-')\n"
        "    if name:\n"
        "        names.append(name)\n"
        "print('\\n'.join(names))\n"
    )
    completed = subprocess.run([python, "-c", script], capture_output=True, text=True)
    if completed.returncode != 0:
        return set()
    return {line.strip() for line in completed.stdout.splitlines() if line.strip()}


def python_with_distribution(env_var: str, distributions: set[str]) -> str | None:
    """返回装有指定发行包的 Python。环境变量指向错误解释器时直接失败。"""
    wanted = {name.lower().replace("_", "-") for name in distributions}
    override = os.environ.get(env_var, "").strip()
    if override:
        names = _distribution_names(override)
        if names is None:
            raise RuntimeError(f"{env_var} 指向的解释器不存在：{override}")
        if names & wanted:
            return override
        readable = "、".join(sorted(wanted))
        raise RuntimeError(f"{env_var} 指向的解释器没有安装 {readable}：{override}")
    names = _distribution_names(sys.executable)
    if names and names & wanted:
        return sys.executable
    return None


def executable_from_env(env_var: str, program: str, extra: list[Path] | None = None) -> Path | None:
    override = os.environ.get(env_var, "").strip()
    if override:
        path = Path(override)
        if path.is_file():
            return path
        raise RuntimeError(f"{env_var} 已设置，但文件不存在：{override}")
    found = shutil.which(program)
    if found:
        return Path(found)
    for candidate in extra or []:
        if candidate.is_file():
            return candidate
    return None


def newest_file(roots: list[Path], suffix: str, not_before: float) -> Path | None:
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        candidates = root.rglob(f"*{suffix}") if root.is_dir() else [root]
        for path in candidates:
            if not path.is_file() or path.suffix.lower() != suffix.lower():
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            try:
                modified = path.stat().st_mtime
            except OSError:
                continue
            if modified + 1 < not_before:
                continue
            seen.add(resolved)
            found.append(path)
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


def device_model() -> str:
    path = Path("/proc/device-tree/model")
    if not path.exists():
        return ""
    try:
        raw = path.read_bytes().split(b"\0", 1)[0]
    except OSError:
        return ""
    return raw.decode("utf-8", "replace").strip()


def tensorrt_version() -> str:
    packages = ("tensorrt", "libnvinfer-dev", "libnvinfer10", "libnvinfer8")
    for package in packages:
        completed = subprocess.run(
            ["dpkg-query", "-W", f"-f=${{Version}}", package],
            capture_output=True,
        )
        text = completed.stdout.decode("utf-8", "replace").strip()
        if completed.returncode == 0 and text:
            return text
    completed = subprocess.run(
        [sys.executable, "-c", "import tensorrt; print(tensorrt.__version__)"],
        capture_output=True,
    )
    text = completed.stdout.decode("utf-8", "replace").strip()
    if completed.returncode == 0 and text:
        return text
    return ""
