"""Экспорт выбранных сцен истории в JSON и CSV."""

from __future__ import annotations

import csv
import io
import json

from fruitscan.classes import CLASS_NAMES

DETECTION_COLUMNS = ["scene_id", "created_at", "image_file", "class_name", "confidence", "x1", "y1", "x2", "y2"]
SUMMARY_COLUMNS = ["scene_id", "created_at", "image_file", "original_name", "note", *CLASS_NAMES, "total",
                   "model_name", "conf_threshold"]


def _box_dict(b) -> dict:
    """Рамка для выгрузки: координаты в пикселях исходного изображения с точностью 0.1, уверенность — 4 знака
    (как в CSV); точнее модель всё равно не определяет, а файл читается легче."""
    return {"class_name": b.class_name, "x1": round(b.x1, 1), "y1": round(b.y1, 1), "x2": round(b.x2, 1),
            "y2": round(b.y2, 1), "confidence": round(b.confidence, 4)}


def scene_to_dict(scene: dict) -> dict:
    return {
        "scene_id": scene["id"],
        "created_at": scene["created_at"],
        "image_file": scene["image_file"],
        "original_name": scene.get("original_name", ""),
        "image_sha256": scene.get("image_sha256", ""),
        "width": scene.get("width"),
        "height": scene.get("height"),
        "model_name": scene.get("model_name", ""),
        "conf_threshold": scene.get("conf_threshold"),
        "note": scene.get("note", ""),
        "meta": scene.get("meta", {}),
        "counts": scene["counts"],
        "total": scene["total"],
        "detections": [_box_dict(b) for b in scene["boxes"]],
    }


def to_json(scenes: list[dict]) -> str:
    return json.dumps([scene_to_dict(s) for s in scenes], ensure_ascii=False, indent=2)


def to_csv_summary(scenes: list[dict]) -> str:
    """Одна строка на сцену: количество каждого класса."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=SUMMARY_COLUMNS)
    w.writeheader()
    for s in scenes:
        w.writerow({
            "scene_id": s["id"], "created_at": s["created_at"], "image_file": s["image_file"],
            "original_name": s.get("original_name", ""), "note": s.get("note", ""),
            **s["counts"], "total": s["total"],
            "model_name": s.get("model_name", ""), "conf_threshold": s.get("conf_threshold"),
        })
    return buf.getvalue()


def to_csv_detections(scenes: list[dict]) -> str:
    """Одна строка на рамку."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=DETECTION_COLUMNS)
    w.writeheader()
    for s in scenes:
        for b in s["boxes"]:
            w.writerow({
                "scene_id": s["id"], "created_at": s["created_at"], "image_file": s["image_file"],
                "class_name": b.class_name, "confidence": round(b.confidence, 4),
                "x1": round(b.x1, 1), "y1": round(b.y1, 1), "x2": round(b.x2, 1), "y2": round(b.y2, 1),
            })
    return buf.getvalue()
