"""Открытие картинок с учётом EXIF-поворота.

Телефон часто сохраняет снимок «лёжа» и пишет в EXIF, что его надо повернуть.
Ultralytics (через OpenCV) и программы разметки этот поворот применяют, поэтому
и мы везде работаем с уже повёрнутой картинкой — иначе рамки съедут.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageOps

EXIF_ORIENTATION = 0x0112


def open_image(src: bytes | str | Path) -> Image.Image:
    im = Image.open(io.BytesIO(src)) if isinstance(src, (bytes, bytearray)) else Image.open(src)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def copy_oriented(src: str | Path, dst: str | Path) -> None:
    """Копирует картинку; если в EXIF есть поворот — сохраняет уже повёрнутую копию без этого тега,
    чтобы обучение, оценка и разметка гарантированно видели одно и то же."""
    src, dst = Path(src), Path(dst)
    with Image.open(src) as im:
        try:
            orientation = im.getexif().get(EXIF_ORIENTATION, 1)
        except Exception:
            orientation = 1
        if orientation == 1:
            dst.write_bytes(src.read_bytes())
            return
        fixed = ImageOps.exif_transpose(im).convert("RGB")
    fixed.save(dst, quality=95)


def oriented_size(im: Image.Image) -> tuple[int, int]:
    """(ширина, высота) с учётом EXIF-поворота, без декодирования пикселей."""
    w, h = im.size
    try:
        orientation = im.getexif().get(EXIF_ORIENTATION, 1)
    except Exception:
        orientation = 1
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)
