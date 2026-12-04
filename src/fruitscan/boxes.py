"""Общий формат рамки для всего проекта: класс, уверенность, координаты в пикселях (x1, y1) — левый верхний угол, (x2, y2) — правый нижний."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from fruitscan.classes import CLASS_NAMES


@dataclass
class Box:
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0  # у эталонной разметки уверенность = 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Box":
        return cls(
            class_name=d["class_name"],
            x1=float(d["x1"]), y1=float(d["y1"]),
            x2=float(d["x2"]), y2=float(d["y2"]),
            confidence=float(d.get("confidence", 1.0)),
        )

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


def count_by_class(boxes: list[Box]) -> dict[str, int]:
    """Количество объектов каждого класса; классы без находок — с нулём."""
    c = Counter(b.class_name for b in boxes)
    return {name: c.get(name, 0) for name in CLASS_NAMES}


def filter_by_conf(boxes: list[Box], conf: float) -> list[Box]:
    return [b for b in boxes if b.confidence >= conf]
