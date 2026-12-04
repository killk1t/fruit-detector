"""Проверка, что итоговые веса загружаются и модель отвечает в ожидаемом формате.
Пропускается, если нет ultralytics или файла весов (например, на CI без весов)."""

import pytest
from PIL import Image

from fruitscan.classes import CLASS_NAMES
from fruitscan.config import Config

cfg = Config.load()
ultralytics = pytest.importorskip("ultralytics")
pytestmark = pytest.mark.skipif(not cfg.weights.exists(), reason="нет weights/best.pt")


def test_model_classes_match_task():
    from fruitscan.detector import Detector

    det = Detector.from_config(cfg)
    assert [det.names[i] for i in sorted(det.names)] == CLASS_NAMES


def test_predict_on_blank_image_returns_list():
    from fruitscan.detector import Detector

    det = Detector.from_config(cfg)
    boxes = det.predict(Image.new("RGB", (320, 240), (240, 240, 240)), conf=cfg.conf_threshold)
    assert isinstance(boxes, list)
    for b in boxes:
        assert b.class_name in CLASS_NAMES and 0 <= b.confidence <= 1
