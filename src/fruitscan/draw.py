"""Отрисовка рамок с подписями «класс уверенность»."""

from __future__ import annotations

from dataclasses import replace

from PIL import Image, ImageDraw, ImageFont

from fruitscan.boxes import Box
from fruitscan.classes import CLASS_COLORS, CLASS_LABELS_RU


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_boxes(image: Image.Image, boxes: list[Box], russian: bool = True, show_conf: bool = True) -> Image.Image:
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    line = max(3, round(min(img.size) / 160))  # толще, чем обычно: интерфейс рассчитан на слабое зрение
    font = _font(max(14, round(min(img.size) / 28)))
    for b in boxes:
        color = CLASS_COLORS.get(b.class_name, (0, 120, 255))
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=line)
        name = CLASS_LABELS_RU.get(b.class_name, b.class_name) if russian else b.class_name
        text = f"{name} {b.confidence:.2f}" if show_conf else name
        tx, ty = b.x1, max(0, b.y1 - getattr(font, "size", 12) - 4)
        l, t, r, bt = draw.textbbox((tx, ty), text, font=font)
        draw.rectangle([l - 2, t - 2, r + 2, bt + 2], fill=color)
        draw.text((tx, ty), text, fill=(255, 255, 255), font=font)
    return img


DISPLAY_MIN_WIDTH = 1280  # px: шире колонки с фото в интерфейсе даже на большом экране


def upscale_for_display(image: Image.Image, boxes: list[Box], min_width: int = DISPLAY_MIN_WIDTH
                        ) -> tuple[Image.Image, list[Box]]:
    """Мелкие картинки (например, 300×300 из интернета) Streamlit показывает в натуральную величину — крошечным
    квадратом в углу колонки. Такие картинки увеличиваем до ``min_width`` по ширине и пересчитываем рамки, чтобы
    линии и подписи потом рисовались уже на крупной картинке и оставались чёткими. Большие фото не трогаем.
    Только для показа: детекция, сохранение и экспорт работают с исходными пикселями."""
    w, h = image.size
    if w >= min_width:
        return image, list(boxes)
    s = min_width / w
    big = image.resize((min_width, max(1, round(h * s))), Image.Resampling.LANCZOS)
    return big, [replace(b, x1=b.x1 * s, y1=b.y1 * s, x2=b.x2 * s, y2=b.y2 * s) for b in boxes]


def draw_for_display(image: Image.Image, boxes: list[Box]) -> Image.Image:
    """Картинка с рамками для экрана: при необходимости увеличенная (см. ``upscale_for_display``)."""
    return draw_boxes(*upscale_for_display(image, boxes))

