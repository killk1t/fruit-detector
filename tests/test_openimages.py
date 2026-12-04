import pytest

from fruitscan.openimages import OIBox, clean_image, read_boxes, resolve_mids, select_images, yolo_lines

MIDS = [["/m/014j1m", "Apple"], ["/m/09qck", "Banana"], ["/m/061_f", "Pear"], ["/m/0cyhj_", "Orange"],
        ["/m/0fszt", "Cake"]]


def row(img, mid, x1=0.1, x2=0.3, y1=0.1, y2=0.4, group="0", depiction="0"):
    return {"ImageID": img, "LabelName": mid, "XMin": x1, "XMax": x2, "YMin": y1, "YMax": y2,
            "IsGroupOf": group, "IsDepiction": depiction}


def test_resolve_mids_by_name():
    m = resolve_mids(MIDS)
    assert m == {"/m/014j1m": "apple", "/m/09qck": "banana", "/m/061_f": "pear", "/m/0cyhj_": "orange"}
    with pytest.raises(ValueError):
        resolve_mids(MIDS[:2])


def test_read_boxes_keeps_only_our_classes():
    m = resolve_mids(MIDS)
    boxes = read_boxes([row("a", "/m/061_f"), row("a", "/m/0fszt"), row("b", "/m/0fszt")], m, prefix="validation/")
    assert list(boxes) == ["validation/a"]
    assert boxes["validation/a"][0].cls == "pear"


def test_group_of_drops_image_and_depiction_drops_box():
    assert clean_image([OIBox("apple", 0, 1, 0, 1, group=True), OIBox("pear", 0, 1, 0, 1)]) is None
    kept = clean_image([OIBox("orange", 0, .5, 0, .5, depiction=True), OIBox("pear", .5, 1, .5, 1)])
    assert [b.cls for b in kept] == ["pear"]
    assert clean_image([OIBox("orange", 0, .5, 0, .5, depiction=True)], drop_depiction_images=True) is None


def test_select_prefers_pears_and_respects_quota():
    images = {f"p{i}": [OIBox("pear", 0, .1, 0, .1)] for i in range(10)}
    images.update({f"a{i}": [OIBox("apple", 0, .1, 0, .1)] for i in range(10)})
    chosen = select_images(images, {"pear": 5, "apple": 3, "banana": 0, "orange": 0})
    assert sum(c.startswith("p") for c in chosen) == 5
    assert sum(c.startswith("a") for c in chosen) == 3
    assert chosen == select_images(images, {"pear": 5, "apple": 3, "banana": 0, "orange": 0})  # воспроизводимо


def test_yolo_lines_center_format_and_clip():
    (line,) = yolo_lines([OIBox("banana", -0.1, 0.5, 0.2, 0.6)])
    cls, cx, cy, w, h = line.split()
    assert cls == "1"
    assert float(cx) == pytest.approx(0.25) and float(w) == pytest.approx(0.5)
    assert float(cy) == pytest.approx(0.4) and float(h) == pytest.approx(0.4)
