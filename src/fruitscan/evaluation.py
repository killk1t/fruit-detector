"""Прогон модели по папке с картинками и сохранение/загрузка предсказаний."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from fruitscan.boxes import Box
from fruitscan.yolo_io import list_images

LOW_CONF = 0.001  # для mAP нужны все предсказания; рабочий порог применяется уже при подсчёте метрик


def predict_folder(detector, images_dir: str | Path, conf: float = LOW_CONF, warmup: int = 2) -> tuple[dict, dict]:
    """Возвращает (предсказания {имя: [Box]}, статистику скорости в мс)."""
    images_dir = Path(images_dir)
    images = list_images(images_dir)
    if not images:
        raise FileNotFoundError(f"В {images_dir} нет картинок")
    for img in images[:warmup]:  # первые запуски медленнее (загрузка на устройство), в замер не идут
        detector.predict(img, conf)
    preds, times = {}, []
    for img in images:
        boxes, ms = detector.predict_timed(img, conf)
        preds[img.relative_to(images_dir).as_posix()] = boxes
        times.append(ms)
    speed = {
        "images": len(times),
        "mean_ms": round(statistics.mean(times), 1),
        "median_ms": round(statistics.median(times), 1),
    }
    return preds, speed


def save_predictions(preds: dict, path: str | Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta or {}, "predictions": {k: [b.to_dict() for b in v] for k, v in preds.items()}}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_predictions(path: str | Path) -> tuple[dict, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    preds = {k: [Box.from_dict(d) for d in v] for k, v in data["predictions"].items()}
    return preds, data.get("meta", {})
