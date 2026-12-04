import pytest
from PIL import Image

from fruitscan.boxes import Box
from fruitscan.classes import CLASS_NAMES
from fruitscan.dataset import REQ_TRAIN, REQ_VAL, Stats, check, split_scenes
from fruitscan.images import copy_oriented, oriented_size
from fruitscan.yolo_io import box_to_yolo_line, read_labels, write_labels, yolo_line_to_box


def test_yolo_roundtrip(tmp_path):
    boxes = [Box("pear", 10, 20, 110, 220), Box("orange", 0, 0, 50, 50)]
    write_labels(tmp_path / "a.txt", boxes, 400, 300)
    back = read_labels(tmp_path / "a.txt", 400, 300)
    for a, b in zip(boxes, back):
        assert a.class_name == b.class_name
        assert (a.x1, a.y1, a.x2, a.y2) == pytest.approx((b.x1, b.y1, b.x2, b.y2), abs=1e-3)


def test_yolo_line_format_and_clip():
    line = box_to_yolo_line(Box("banana", -10, 0, 100, 50), 100, 100)  # рамка обрезается краем кадра
    assert line.split()[0] == "1"
    assert yolo_line_to_box(line, 100, 100).x1 == pytest.approx(0.0)


def test_missing_label_means_empty_frame(tmp_path):
    assert read_labels(tmp_path / "nope.txt", 10, 10) == []


def test_exif_rotation_is_respected(tmp_path):
    im = Image.new("RGB", (40, 20))
    exif = im.getexif()
    exif[0x0112] = 6  # «повернуть на 90°», как делают телефоны
    im.save(tmp_path / "rot.jpg", exif=exif)
    with Image.open(tmp_path / "rot.jpg") as opened:
        assert oriented_size(opened) == (20, 40)
    copy_oriented(tmp_path / "rot.jpg", tmp_path / "fixed.jpg")
    with Image.open(tmp_path / "fixed.jpg") as fixed:
        assert fixed.size == (20, 40)
        assert fixed.getexif().get(0x0112, 1) == 1


def scene(frames, empty, per_class):
    s = Stats(frames, empty)
    s.per_class = {c: per_class for c in CLASS_NAMES}
    return s


def test_split_by_scene_meets_requirements():
    # 20 сцен по 11 кадров (1 пустой), по 4 объекта каждого класса = 220 кадров, 80 объектов класса
    scenes = {f"s{i:02d}": scene(11, 2, 4) for i in range(20)}
    assign = split_scenes(scenes, seed=1)
    val, train = Stats(), Stats()
    for sid, part in assign.items():
        if part == "val":
            val = val.add(scenes[sid])
        else:
            train = train.add(scenes[sid])
    assert check(val, REQ_VAL) == [] and check(train, REQ_TRAIN) == []
    assert set(assign.values()) == {"train", "val"}


def test_split_respects_fixed_scenes():
    scenes = {f"s{i:02d}": scene(11, 2, 4) for i in range(20)}
    assign = split_scenes(scenes, fixed={"s00": "val", "s01": "train"}, seed=2)
    assert assign["s00"] == "val" and assign["s01"] == "train"


def test_split_impossible_raises():
    with pytest.raises(ValueError):
        split_scenes({"only": scene(100, 10, 50)})
