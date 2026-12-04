"""Статистика набора и проверка минимальных требований ТЗ к собственной съёмке и разбиению."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from pathlib import Path

from fruitscan.classes import CLASS_NAMES
from fruitscan.yolo_io import image_size, label_path_for, list_images, read_labels

# Минимумы из ТЗ (раздел «Собственные данные и обучение»)
REQ_TOTAL = {"frames": 200, "with_objects": 160, "empty": 40, "per_class": 60}
REQ_TRAIN = {"frames": 150, "empty": 30, "per_class": 40}
REQ_VAL = {"frames": 50, "empty": 10, "per_class": 15}


@dataclass
class Stats:
    frames: int = 0
    empty: int = 0
    per_class: dict = field(default_factory=lambda: {c: 0 for c in CLASS_NAMES})

    @property
    def with_objects(self) -> int:
        return self.frames - self.empty

    def add(self, other: "Stats") -> "Stats":
        s = Stats(self.frames + other.frames, self.empty + other.empty)
        s.per_class = {c: self.per_class[c] + other.per_class[c] for c in CLASS_NAMES}
        return s


def image_stats(label_file: Path, width: int, height: int) -> Stats:
    boxes = read_labels(label_file, width, height)
    s = Stats(frames=1, empty=0 if boxes else 1)
    for b in boxes:
        s.per_class[b.class_name] += 1
    return s


def folder_stats(images_dir: str | Path, labels_dir: str | Path) -> Stats:
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    total = Stats()
    for img in list_images(images_dir):
        w, h = image_size(img)
        total = total.add(image_stats(label_path_for(img, images_dir, labels_dir), w, h))
    return total


def check(stats: Stats, req: dict) -> list[str]:
    """Список нарушений требований (пустой список = всё выполнено)."""
    problems = []
    if stats.frames < req.get("frames", 0):
        problems.append(f"кадров {stats.frames} < {req['frames']}")
    if stats.empty < req.get("empty", 0):
        problems.append(f"пустых кадров {stats.empty} < {req['empty']}")
    if "with_objects" in req and stats.with_objects < req["with_objects"]:
        problems.append(f"кадров с объектами {stats.with_objects} < {req['with_objects']}")
    for c in CLASS_NAMES:
        if stats.per_class[c] < req.get("per_class", 0):
            problems.append(f"{c}: {stats.per_class[c]} < {req['per_class']}")
    return problems


def stats_markdown(rows: dict[str, Stats]) -> str:
    head = "| Часть | Кадров | С объектами | Пустых | " + " | ".join(CLASS_NAMES) + " |"
    sep = "|" + "---|" * (4 + len(CLASS_NAMES))
    lines = [head, sep]
    for name, s in rows.items():
        lines.append(f"| {name} | {s.frames} | {s.with_objects} | {s.empty} | "
                     + " | ".join(str(s.per_class[c]) for c in CLASS_NAMES) + " |")
    return "\n".join(lines) + "\n"


# ---------------- разбиение по сценам ----------------
def read_scenes_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.DictReader(f) if row.get("file")]


def split_scenes(scene_stats: dict[str, Stats], fixed: dict[str, str] | None = None,
                 val_fraction: float = 0.25, seed: int = 0, attempts: int = 3000) -> dict[str, str]:
    """Распределяет СЦЕНЫ целиком (не кадры) по train/val так, чтобы обе части выполняли минимумы ТЗ,
    а доля val по кадрам была как можно ближе к val_fraction.
    fixed — сцены, для которых часть задана вручную (колонка split в scenes.csv)."""
    fixed = fixed or {}
    free = [s for s in scene_stats if s not in fixed]
    total_frames = sum(st.frames for st in scene_stats.values())
    target = val_fraction * total_frames
    rng = random.Random(seed)
    best, best_score = None, None
    for _ in range(attempts):
        order = free[:]
        rng.shuffle(order)
        assign = dict(fixed)
        val = Stats()
        for s, part in fixed.items():
            if part == "val":
                val = val.add(scene_stats[s])
        for s in order:
            if check(val, REQ_VAL) or val.frames < target:
                assign[s] = "val"
                val = val.add(scene_stats[s])
            else:
                assign[s] = "train"
        train = Stats()
        for s, part in assign.items():
            if part == "train":
                train = train.add(scene_stats[s])
        if check(val, REQ_VAL) or check(train, REQ_TRAIN):
            continue
        score = abs(val.frames - target)
        if best_score is None or score < best_score:
            best, best_score = assign, score
    if best is None:
        raise ValueError("Не удалось разбить сцены так, чтобы train и val выполняли минимумы ТЗ. "
                         "Добавьте кадров или сделайте сцены мельче.")
    return best
