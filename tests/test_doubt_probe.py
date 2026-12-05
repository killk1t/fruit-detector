"""Приложение запускает модель с порогом пониже (``assist.DOUBT_CONF``), а показывает, сохраняет и выгружает только
рамки не ниже рабочего порога. Здесь проверяется на итоговых весах, что этот набор совпадает с результатом прохода
сразу с рабочим порогом, — то есть советы про «возможные фрукты» не меняют сам результат детекции.
Пропускается, если нет ultralytics или файла весов."""

from pathlib import Path

import pytest

from fruitscan.assist import DOUBT_CONF
from fruitscan.config import Config

cfg = Config.load()
ultralytics = pytest.importorskip("ultralytics")
pytestmark = pytest.mark.skipif(not cfg.weights.exists(), reason="нет weights/best.pt")

# Снимки с фруктами, которые и так лежат в репозитории (скриншоты и примеры ошибок для README).
IMAGES = ["docs/img/app_check_s14.jpg", "docs/img/error_banana_bunch.jpg", "docs/img/error_screen_pears.jpg"]


def _key(boxes):
    return sorted((b.class_name, round(b.x1), round(b.y1), round(b.x2), round(b.y2), round(b.confidence, 3))
                  for b in boxes)


def test_low_threshold_probe_keeps_the_same_boxes_above_the_working_threshold():
    from fruitscan.detector import Detector

    det = Detector.from_config(cfg)
    root = Path(__file__).resolve().parents[1]
    total = 0
    for name in IMAGES:
        path = root / name
        if not path.exists():
            continue
        direct = det.predict(path, conf=cfg.conf_threshold)
        probe = det.predict(path, conf=min(cfg.conf_threshold, DOUBT_CONF))
        kept = [b for b in probe if b.confidence >= cfg.conf_threshold]
        assert _key(kept) == _key(direct), name
        total += len(direct)
    assert total > 0  # проверка не пустая: на этих снимках модель что-то находит
