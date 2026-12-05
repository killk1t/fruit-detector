"""The extra Open Images list (data/openimages_extra.csv) and data/data_oi2.yaml stay train-only and have no banana boxes."""

import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("fetch_oi_extra", ROOT / "scripts" / "fetch_openimages_extra.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extra_list_is_valid_yolo_apple_pear_only():
    items = _load_script().read_list(ROOT / "data" / "openimages_extra.csv")
    ids = [i for i, _ in items]
    assert len(ids) == len(set(ids)) == 297
    for _, lines in items:
        assert lines, "every listed photo has at least one box"
        for ln in lines:
            cls, *xywh = ln.split()
            assert cls in {"0", "2", "3"}  # apple, pear, hand-checked whole oranges; no bananas (bunch boxes break our rules)
            x, y, w, h = map(float, xywh)
            assert 0 < w <= 1 and 0 < h <= 1
            assert 0 <= x - w / 2 + 1e-6 and x + w / 2 <= 1 + 1e-6
            assert 0 <= y - h / 2 + 1e-6 and y + h / 2 <= 1 + 1e-6


def test_data_oi2_keeps_own_val_out_of_training():
    cfg = yaml.safe_load((ROOT / "data" / "data_oi2.yaml").read_text(encoding="utf-8"))
    assert cfg["val"] == "own/val/images"
    assert all("val" not in p for p in cfg["train"])
    assert "openimages_extra/images" in cfg["train"]
    assert cfg["names"] == {0: "apple", 1: "banana", 2: "pear", 3: "orange"}


def test_skip_pear_leaves_120_apple_and_orange_photos():
    mod = _load_script()
    kept = mod.skip_classes(mod.read_list(ROOT / "data" / "openimages_extra.csv"), {2})
    assert len(kept) == 120
    assert all(int(ln.split()[0]) in {0, 3} for _, lines in kept for ln in lines)


def test_data_oi3_has_no_extra_pears_and_keeps_val_out():
    cfg = yaml.safe_load((ROOT / "data" / "data_oi3.yaml").read_text(encoding="utf-8"))
    assert cfg["val"] == "own/val/images"
    assert all("val" not in p for p in cfg["train"])
    assert "openimages_extra_nopear/images" in cfg["train"] and "openimages_extra/images" not in cfg["train"]
    assert cfg["names"] == {0: "apple", 1: "banana", 2: "pear", 3: "orange"}
