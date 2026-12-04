"""Отбор картинок Open Images V7 с нашими четырьмя классами и перевод разметки в YOLO.

Формат файлов аннотаций Open Images (*-annotations-bbox.csv), координаты уже нормированы 0..1:
  ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside
LabelName — это MID класса (например /m/061_f); названия классов лежат в class-descriptions-boxable.csv.

Ограничение Open Images: рамки есть только для классов, которые проверены на этой картинке,
поэтому изредка фрукт на фото может остаться без рамки. Выборку обязательно просмотреть (scripts/preview_labels.py).

Правила под наше ТЗ:
  * IsGroupOf = 1 — одна рамка на целую кучу фруктов. ТЗ требует рамку на каждый экземпляр,
    поэтому такие картинки выбрасываем целиком.
  * IsDepiction = 1 — нарисованный или напечатанный фрукт. По ТЗ изображения фруктов не являются
    целевыми объектами, поэтому такую рамку убираем, а картинку оставляем: это полезный «сложный пустой» пример.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from typing import Iterable

from fruitscan.classes import CLASS_NAMES

# Названия классов в Open Images -> наши
OI_NAMES = {"Apple": "apple", "Banana": "banana", "Pear": "pear", "Orange": "orange"}
# Запасной вариант, если файл с названиями классов не скачался
FALLBACK_MIDS = {"/m/014j1m": "apple", "/m/09qck": "banana", "/m/061_f": "pear", "/m/0cyhj_": "orange"}


@dataclass
class OIBox:
    cls: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    group: bool = False
    depiction: bool = False


def resolve_mids(class_rows: Iterable[list[str]]) -> dict[str, str]:
    """Строки class-descriptions-boxable.csv (MID, название) -> {MID: наш класс}."""
    found = {}
    for row in class_rows:
        if len(row) >= 2 and row[1].strip() in OI_NAMES:
            found[row[0].strip()] = OI_NAMES[row[1].strip()]
    missing = set(OI_NAMES.values()) - set(found.values())
    if missing:
        raise ValueError(f"В списке классов Open Images не найдены: {sorted(missing)}")
    return found


def _flag(row: dict, key: str) -> bool:
    v = (row.get(key) or "0").strip()
    return v not in ("0", "", "-1")  # -1 в Open Images означает «неизвестно»


def read_boxes(rows: Iterable[dict], mid_map: dict[str, str], prefix: str = "") -> dict[str, list[OIBox]]:
    """Строки *-annotations-bbox.csv -> {prefix+ImageID: [OIBox]} только для наших классов.
    Файл train весит несколько гигабайт, поэтому читаем построчно и держим в памяти только нужное."""
    out: dict[str, list[OIBox]] = {}
    for r in rows:
        cls = mid_map.get(r["LabelName"])
        if cls is None:
            continue
        out.setdefault(prefix + r["ImageID"], []).append(OIBox(
            cls, float(r["XMin"]), float(r["XMax"]), float(r["YMin"]), float(r["YMax"]),
            group=_flag(r, "IsGroupOf"), depiction=_flag(r, "IsDepiction"),
        ))
    return out


def clean_image(boxes: list[OIBox], drop_depiction_images: bool = False) -> list[OIBox] | None:
    """Рамки, которые пойдут в разметку, или None, если картинку надо выбросить."""
    if any(b.group for b in boxes):
        return None
    if drop_depiction_images and any(b.depiction for b in boxes):
        return None
    return [b for b in boxes if not b.depiction]


def select_images(images: dict[str, list[OIBox]], quotas: dict[str, int], seed: int = 0) -> list[str]:
    """Добирает случайные картинки для каждого класса, пока картинок с этим классом не станет quota
    (или пока не кончатся кандидаты). Классы обходим от самой большой квоты (обычно груша), поэтому
    картинки с грушами попадают первыми; яблоки на них тоже засчитываются в квоту яблок."""
    rng = random.Random(seed)
    chosen: list[str] = []
    chosen_set: set[str] = set()
    per_class = {c: 0 for c in CLASS_NAMES}
    for c in sorted(quotas, key=lambda k: -quotas[k]):
        candidates = [i for i, bs in images.items() if any(b.cls == c for b in bs)]
        candidates.sort()
        rng.shuffle(candidates)
        for img in candidates:
            if per_class[c] >= quotas[c]:
                break
            if img in chosen_set:
                continue
            chosen.append(img)
            chosen_set.add(img)
            for cls in {b.cls for b in images[img]}:
                per_class[cls] += 1
    return chosen


def yolo_lines(boxes: list[OIBox]) -> list[str]:
    lines = []
    for b in boxes:
        x1, x2 = max(0.0, b.xmin), min(1.0, b.xmax)
        y1, y2 = max(0.0, b.ymin), min(1.0, b.ymax)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{CLASS_NAMES.index(b.cls)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return lines


def read_csv_rows(path) -> Iterable[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)
