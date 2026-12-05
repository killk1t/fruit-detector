import csv
import io
import json

from PIL import Image

from fruitscan.boxes import Box
from fruitscan.db import HistoryDB
from fruitscan.export import to_csv_detections, to_csv_summary, to_json


def jpeg_bytes(size=(64, 48), color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def make_db(tmp_path):
    return HistoryDB(tmp_path / "h.db", tmp_path / "images")


def test_save_and_reload_after_restart(tmp_path):
    db = make_db(tmp_path)
    boxes = [Box("apple", 1, 2, 10, 20, 0.9), Box("banana", 5, 5, 30, 15, 0.7)]
    sid = db.save_scene(jpeg_bytes(), boxes, original_name="x.jpg", model_name="m", conf_threshold=0.4, note="тест")

    db2 = make_db(tmp_path)  # новый объект = «перезапуск приложения»
    s = db2.get_scene(sid)
    assert s["counts"] == {"apple": 1, "banana": 1, "pear": 0, "orange": 0}
    assert s["note"] == "тест" and s["conf_threshold"] == 0.4
    assert (s["width"], s["height"]) == (64, 48)
    assert db2.image_path(s).exists()
    assert [b.class_name for b in s["boxes"]] == ["apple", "banana"]


def test_list_newest_first_and_delete(tmp_path):
    db = make_db(tmp_path)
    a = db.save_scene(jpeg_bytes(), [])
    b = db.save_scene(jpeg_bytes(color=(0, 0, 255)), [Box("pear", 0, 0, 5, 5, 0.8)])
    assert [s["id"] for s in db.list_scenes()] == [b, a]
    db.delete_scene(b)
    assert [s["id"] for s in db.list_scenes()] == [a]
    assert db.get_scene(b) is None


def test_same_image_stored_once(tmp_path):
    db = make_db(tmp_path)
    data = jpeg_bytes()
    db.save_scene(data, [])
    db.save_scene(data, [])
    assert len(list((tmp_path / "images").iterdir())) == 1


def test_png_supported(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, format="PNG")
    db = make_db(tmp_path)
    s = db.get_scene(db.save_scene(buf.getvalue(), []))
    assert s["image_file"].endswith(".png")


def test_exports(tmp_path):
    db = make_db(tmp_path)
    db.save_scene(jpeg_bytes(), [Box("orange", 0, 0, 5, 5, 0.66), Box("orange", 6, 6, 9, 9, 0.5)], note="витрина")
    scenes = db.list_scenes()

    data = json.loads(to_json(scenes))
    assert data[0]["counts"]["orange"] == 2 and len(data[0]["detections"]) == 2

    summary = list(csv.DictReader(io.StringIO(to_csv_summary(scenes))))
    assert summary[0]["orange"] == "2" and summary[0]["total"] == "2" and summary[0]["note"] == "витрина"
    assert set(summary[0]) >= {"model_name", "conf_threshold"}  # модель и порог не на экране истории, но в выгрузке

    rows = list(csv.DictReader(io.StringIO(to_csv_detections(scenes))))
    assert len(rows) == 2 and rows[0]["class_name"] == "orange"
