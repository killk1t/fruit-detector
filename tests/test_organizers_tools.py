"""Инструменты прогона набора организаторов: перевод COCO -> YOLO, перевод предсказаний в формат организаторов,
разбор ошибок. Проверяем, что они только меняют формат и ничего не добавляют и не теряют."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from coco_to_yolo import coco_to_yolo  # noqa: E402
from fruitscan.boxes import Box  # noqa: E402
from organizers_breakdown import error_causes, source  # noqa: E402

COCO = {
    "images": [
        {"id": 7, "file_name": "images/apple_001.jpg", "width": 200, "height": 100},
        {"id": 9, "file_name": "images/aug_noise_dfv16_ab.jpg", "width": 100, "height": 100},
        {"id": 11, "file_name": "images/empty.jpg", "width": 100, "height": 100},
    ],
    # id категорий у организаторов свои (1..4) — сопоставляем по имени
    "categories": [{"id": 1, "name": "apple"}, {"id": 2, "name": "banana"},
                   {"id": 3, "name": "pear"}, {"id": 4, "name": "orange"}],
    "annotations": [
        {"id": 1, "image_id": 7, "category_id": 1, "bbox": [20, 10, 100, 50]},
        {"id": 2, "image_id": 9, "category_id": 4, "bbox": [90, 90, 20, 20]},  # вылезает за кадр -> обрезка
        {"id": 3, "image_id": 9, "category_id": 3, "bbox": [10, 10, 30, 40]},
    ],
}


def test_coco_to_yolo_keeps_every_box_and_empty_frames():
    lines = coco_to_yolo(COCO)
    assert set(lines) == {"apple_001.jpg", "aug_noise_dfv16_ab.jpg", "empty.jpg"}
    assert lines["empty.jpg"] == []
    assert lines["apple_001.jpg"] == ["0 0.350000 0.350000 0.500000 0.500000"]
    orange, pear = lines["aug_noise_dfv16_ab.jpg"]
    assert orange == "3 0.950000 0.950000 0.100000 0.100000"
    assert pear == "2 0.250000 0.300000 0.300000 0.400000"


def test_make_submission_only_reformats(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "to_test").mkdir()
    (tmp_path / "to_test" / "annotations.json").write_text(json.dumps(COCO), encoding="utf-8")
    preds = {
        "apple_001.jpg": [{"class_name": "apple", "x1": 20, "y1": 10, "x2": 120, "y2": 60, "confidence": 0.9},
                          {"class_name": "pear", "x1": 0, "y1": 0, "x2": 5, "y2": 5, "confidence": 0.2}],
        "aug_noise_dfv16_ab.jpg": [{"class_name": "orange", "x1": 90, "y1": 90, "x2": 100, "y2": 100, "confidence": 0.5}],
        "empty.jpg": [],
    }
    (tmp_path / "reports" / "organizers_predictions.json").write_text(
        json.dumps({"meta": {"conf_threshold": 0.5, "weights_sha256": "x"}, "predictions": preds}), encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_submission.py")], cwd=tmp_path, check=True,
                   capture_output=True)
    sub = json.loads((tmp_path / "reports" / "organizers_submission.json").read_text(encoding="utf-8"))
    rows = sub["predictions"]
    assert [(r["id"], r["image_id"], r["image_name"], r["class_id"], r["confidence"]) for r in rows] == [
        (1, 7, "apple_001.jpg", 1, 0.9), (2, 9, "aug_noise_dfv16_ab.jpg", 4, 0.5)]  # 0.2 < порога 0.5 — не попал
    assert rows[0]["bbox_xyxy"] == [20, 10, 120, 60]
    counts = {c["image_name"]: c["total"] for c in sub["counts_per_image"]}
    assert counts == {"apple_001.jpg": 1, "aug_noise_dfv16_ab.jpg": 1, "empty.jpg": 0}
    coco_res = json.loads((tmp_path / "reports" / "organizers_coco_results.json").read_text(encoding="utf-8"))
    assert len(coco_res) == 3  # для mAP — все рамки, и ниже порога тоже
    assert {"image_id": 7, "category_id": 3, "bbox": [0, 0, 5, 5], "score": 0.2} in coco_res


def test_breakdown_sources_and_error_causes():
    assert source("dfv16_1.jpg") == source("aug_spots_dfv16_1.jpg") == "dfv16"
    assert source("aug_rotation_openimages_ab.jpg") == "openimages"
    assert source("pear_012.jpg") == "fruit_640"
    gt = {"a.jpg": [Box("apple", 0, 0, 10, 10), Box("pear", 50, 50, 60, 60)]}
    preds = {"a.jpg": [Box("apple", 0, 0, 10, 10, 0.9),        # верно
                       Box("orange", 50, 50, 60, 60, 0.8),     # груша названа апельсином
                       Box("banana", 80, 80, 90, 90, 0.7)]}    # там нет фрукта
    fp, fn, fp_src = error_causes(gt, preds, conf=0.5)
    assert fp == {("orange", "на самом деле pear"): 1, ("banana", "там нет фрукта из списка"): 1}
    assert fn == {("pear", "назван orange"): 1}
    assert sum(fp_src.values()) == 2
