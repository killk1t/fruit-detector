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


def _text_color(fill: tuple[int, int, int]) -> tuple[int, int, int]:
    """Чёрный или белый текст — что контрастнее на этом фоне (по относительной яркости WCAG)."""
    def lin(c: int) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * lin(fill[0]) + 0.7152 * lin(fill[1]) + 0.0722 * lin(fill[2])
    return (0, 0, 0) if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else (255, 255, 255)


def _overlap(a: tuple, b: tuple) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def place_labels(boxes: list[Box], sizes: list[tuple[int, int]], image_size: tuple[int, int], line: int
                 ) -> list[tuple[float, float, float, float]]:
    """Где рисовать подпись каждой рамки: (x1, y1, x2, y2) плашки, в порядке ``boxes``.

    Кандидаты по очереди: над рамкой слева, внутри сверху слева, под рамкой, внутри снизу, над рамкой справа,
    внутри сверху справа; всё прижато к краям кадра. Берётся первый, который не налезает на уже размещённые подписи
    (сначала размещаются более уверенные рамки); если таких нет — с наименьшим перекрытием."""
    W, H = image_size
    placed: list[tuple | None] = [None] * len(boxes)
    order = sorted(range(len(boxes)), key=lambda i: -boxes[i].confidence)
    done: list[tuple] = []
    for i in order:
        b, (w, h) = boxes[i], sizes[i]
        corners = [(b.x1, b.y1 - h), (b.x1 + line, b.y1 + line), (b.x1, b.y2), (b.x1 + line, b.y2 - h - line),
                   (b.x2 - w, b.y1 - h), (b.x2 - w - line, b.y1 + line)]
        best, best_cost = None, None
        for x, y in corners:
            x, y = min(max(0.0, x), max(0.0, W - w)), min(max(0.0, y), max(0.0, H - h))
            rect = (x, y, x + w, y + h)
            cost = sum(_overlap(rect, r) for r in done)
            if best is None or cost < best_cost:
                best, best_cost = rect, cost
            if cost == 0:
                break
        placed[i] = best
        done.append(best)
    return placed


def draw_boxes(image: Image.Image, boxes: list[Box], russian: bool = True, show_conf: bool = True) -> Image.Image:
    """Рамки цветом класса и подписи «класс уверенность». Сначала все рамки, потом все подписи: линии чужих рамок
    не перечёркивают текст; подписи раскладываются так, чтобы не налезать друг на друга (``place_labels``)."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    line = max(3, round(min(img.size) / 160))  # толще, чем обычно: интерфейс рассчитан на слабое зрение
    font = _font(max(14, round(min(img.size) / 28)))
    pad = max(2, line)
    texts, offsets, sizes = [], [], []
    for b in boxes:
        name = CLASS_LABELS_RU.get(b.class_name, b.class_name) if russian else b.class_name
        text = f"{name} {b.confidence:.2f}" if show_conf else name
        l, t, r, bt = draw.textbbox((0, 0), text, font=font)
        texts.append(text)
        offsets.append((l, t))
        sizes.append((r - l + 2 * pad, bt - t + 2 * pad))
    for b in boxes:
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=CLASS_COLORS.get(b.class_name, (0, 120, 255)), width=line)
    for b, text, (l, t), rect in zip(boxes, texts, offsets, place_labels(boxes, sizes, img.size, line)):
        color = CLASS_COLORS.get(b.class_name, (0, 120, 255))
        draw.rectangle(rect, fill=color)
        draw.text((rect[0] + pad - l, rect[1] + pad - t), text, fill=_text_color(color), font=font)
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

