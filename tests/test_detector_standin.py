"""Заглушка детектора и подстановка модели, пока нет своих весов. Работает без ultralytics."""

import builtins
import dataclasses

from PIL import Image

from fruitscan.classes import CLASS_NAMES
from fruitscan.config import Config
from fruitscan.detector import StubDetector, load_detector, to_boxes


def test_to_boxes_drops_non_fruit_coco_classes():
    coco_names = {0: "person", 41: "cup", 46: "banana", 47: "apple", 49: "orange"}
    boxes = to_boxes(coco_names, [[0, 0, 10, 10], [1, 1, 5, 5], [2, 2, 8, 8]], [0.9, 0.8, 0.7], [0, 47, 41])
    assert [b.class_name for b in boxes] == ["apple"]
    assert boxes[0].confidence == 0.8


def test_stub_is_deterministic_and_respects_threshold():
    img = Image.new("RGB", (320, 240), (120, 80, 40))
    stub = StubDetector()
    a, b = stub.predict(img, 0.0), stub.predict(img, 0.0)
    assert a == b and 1 <= len(a) <= 3
    assert all(x.class_name in CLASS_NAMES and 0 <= x.x1 < x.x2 <= 320 for x in a)
    assert stub.predict(img, 0.99) == []
    boxes, ms = stub.predict_timed(img, 0.0)
    assert boxes == a and ms >= 0


def test_load_detector_falls_back_to_stub_without_weights_and_ultralytics(tmp_path, monkeypatch):
    cfg = dataclasses.replace(Config.load(), weights=tmp_path / "missing.pt", fallback_weights="yolo11n.pt")
    real_import = builtins.__import__

    def no_ultralytics(name, *args, **kwargs):
        if name.startswith("ultralytics"):
            raise ImportError("ultralytics не установлен")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_ultralytics)
    loaded = load_detector(cfg)
    assert loaded.mode == "stub"
    assert isinstance(loaded.detector, StubDetector)
    assert "ДЕМО-ЗАГЛУШКА" in loaded.message and "missing.pt" in loaded.message


def test_load_detector_without_fallback_configured(tmp_path):
    cfg = dataclasses.replace(Config.load(), weights=tmp_path / "missing.pt", fallback_weights=None)
    assert load_detector(cfg).mode == "stub"
