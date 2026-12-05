"""Итоговые веса загружаются без albumentations (нужен только для обучения).

Проверяем сам pickle внутри weights/best.pt, без torch: если в нём есть ссылка на модуль albumentations,
то при загрузке Ultralytics попытается доустановить пакет из интернета. См. scripts/strip_checkpoint.py."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from strip_checkpoint import pickle_mentions  # noqa: E402

WEIGHTS = ROOT / "weights" / "best.pt"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="нет weights/best.pt")
def test_final_weights_do_not_pickle_albumentations():
    assert pickle_mentions(WEIGHTS) == 0
