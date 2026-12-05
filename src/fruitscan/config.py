"""Загрузка config.yaml. Все пути в конфиге — относительно корня репозитория."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


@dataclass
class Config:
    weights: Path
    model_name: str
    imgsz: int
    conf_threshold: float
    iou_nms: float
    device: str
    db_path: Path
    images_dir: Path
    fallback_weights: str | None = None  # стандартная модель, пока нет своих весов (только для приложения)
    tta: bool = False  # test-time augmentation (Ultralytics augment=True: flips + scales), chosen on own val
    end2end: bool | None = None  # YOLO26 only: None = model default (NMS-free head); False = classic head + NMS

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG) -> "Config":
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        m, s = raw["model"], raw["storage"]
        return cls(
            weights=REPO_ROOT / m["weights"],
            model_name=m.get("name", Path(m["weights"]).stem),
            imgsz=int(m.get("imgsz", 640)),
            conf_threshold=float(m["conf_threshold"]),
            iou_nms=float(m.get("iou_nms", 0.6)),
            device=str(m.get("device", "auto")),
            db_path=REPO_ROOT / s["db_path"],
            images_dir=REPO_ROOT / s["images_dir"],
            fallback_weights=m.get("fallback_weights") or None,
            tta=bool(m.get("tta", False)),
            end2end=None if m.get("end2end") is None else bool(m["end2end"]),
        )


def set_conf_threshold(value: float, path: str | Path = DEFAULT_CONFIG) -> None:
    """Записывает выбранный на val порог в config.yaml (используется evaluate.py --write-config)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    # меняем только число, комментарии в файле сохраняются
    new_text, n = re.subn(r"(conf_threshold:\s*)[0-9.]+(.*)",
                          lambda m: f"{m.group(1)}{round(float(value), 3)}   # выбран на своей val (evaluate.py --sweep)",
                          text, count=1)
    if n != 1:
        raise ValueError(f"В {path} не найдена строка conf_threshold")
    path.write_text(new_text, encoding="utf-8")
