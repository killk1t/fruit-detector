"""TTA option: config.yaml `model.tta` -> Config.tta -> Detector passes augment= to Ultralytics."""

import types

import pytest
from PIL import Image

from fruitscan.config import Config

CONFIG_TEMPLATE = """model:
  weights: weights/best.pt
  imgsz: 640
  conf_threshold: 0.4
  iou_nms: 0.6
{tta_line}storage:
  db_path: storage/history.db
  images_dir: storage/images
"""


def _write(tmp_path, tta_line):
    p = tmp_path / "config.yaml"
    p.write_text(CONFIG_TEMPLATE.format(tta_line=tta_line), encoding="utf-8")
    return p


def test_tta_defaults_to_false_when_missing(tmp_path):
    assert Config.load(_write(tmp_path, "")).tta is False


def test_tta_read_from_config(tmp_path):
    assert Config.load(_write(tmp_path, "  tta: true\n")).tta is True
    assert Config.load(_write(tmp_path, "  tta: false\n")).tta is False


def test_repo_config_has_boolean_tta():
    assert isinstance(Config.load().tta, bool)


def test_detector_forwards_tta_as_augment():
    pytest.importorskip("ultralytics")
    from fruitscan.detector import Detector

    calls = {}

    class FakeBoxes:
        xyxy = types.SimpleNamespace(tolist=lambda: [[1, 2, 3, 4]])
        conf = types.SimpleNamespace(tolist=lambda: [0.9])
        cls = types.SimpleNamespace(tolist=lambda: [0])

    class FakeModel:
        def predict(self, **kw):
            calls.update(kw)
            return [types.SimpleNamespace(boxes=FakeBoxes())]

    det = Detector.__new__(Detector)  # skip __init__: no weights file needed
    det.model, det.names = FakeModel(), {0: "apple"}
    det.imgsz, det.iou_nms, det.device = 640, 0.6, "cpu"
    for flag in (False, True):
        det.tta = flag
        boxes = det.predict(Image.new("RGB", (8, 8)), conf=0.4)
        assert calls["augment"] is flag
        assert [b.class_name for b in boxes] == ["apple"]
