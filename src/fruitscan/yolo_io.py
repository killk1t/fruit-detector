"""Чтение и запись разметки в формате YOLO: одна строка на объект
`class_id cx cy w h`, координаты нормированы на размер картинки (0..1)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from fruitscan.boxes import Box
from fruitscan.classes import CLASS_NAMES
from fruitscan.images import oriented_size

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def image_size(path: str | Path) -> tuple[int, int]:
    """(ширина, высота) с учётом EXIF-поворота — так же, как картинку видят Ultralytics и программы разметки."""
    with Image.open(path) as im:
        return oriented_size(im)


def yolo_line_to_box(line: str, width: int, height: int) -> Box:
    cls_id, cx, cy, w, h = line.split()[:5]
    cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
    return Box(CLASS_NAMES[int(cls_id)], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def box_to_yolo_line(box: Box, width: int, height: int) -> str:
    x1, x2 = max(0.0, box.x1), min(float(width), box.x2)
    y1, y2 = max(0.0, box.y1), min(float(height), box.y2)
    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    w, h = (x2 - x1) / width, (y2 - y1) / height
    return f"{CLASS_NAMES.index(box.class_name)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def read_labels(label_path: str | Path, width: int, height: int) -> list[Box]:
    """Нет файла разметки = на картинке нет целевых объектов (пустой кадр)."""
    label_path = Path(label_path)
    if not label_path.exists():
        return []
    lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [yolo_line_to_box(ln, width, height) for ln in lines]


def write_labels(label_path: str | Path, boxes: list[Box], width: int, height: int) -> None:
    label_path = Path(label_path)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("".join(box_to_yolo_line(b, width, height) + "\n" for b in boxes), encoding="utf-8")


def label_path_for(image_path: Path, images_root: Path, labels_root: Path) -> Path:
    """images/<sub>/x.jpg -> labels/<sub>/x.txt"""
    rel = image_path.relative_to(images_root).with_suffix(".txt")
    return labels_root / rel


def load_ground_truth(images_dir: str | Path, labels_dir: str | Path) -> dict[str, list[Box]]:
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    gt: dict[str, list[Box]] = {}
    for img in list_images(images_dir):
        w, h = image_size(img)
        gt[img.relative_to(images_dir).as_posix()] = read_labels(label_path_for(img, images_dir, labels_dir), w, h)
    return gt
