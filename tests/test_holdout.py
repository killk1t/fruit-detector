import importlib.util
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("holdout_experiment", ROOT / "scripts" / "holdout_experiment.py")
ho = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ho)


def _img(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(p)


def test_scene_of_needs_full_scene_prefix():
    ids = ["s01_kitchen", "s11_desk"]
    assert ho.scene_of("s01_kitchen_07.jpg", ids) == "s01_kitchen"
    assert ho.scene_of("s11_desk_01.jpg", ids) == "s11_desk"
    assert ho.scene_of("s01_kitchenette_01.jpg", ids) is None


def test_frames_split_by_owner_across_train_and_val(tmp_path):
    for name in ["train/images/s01_a_01.jpg", "val/images/s01_a_02.jpg", "train/images/s11_b_01.jpg"]:
        _img(tmp_path / "own" / name)
    out = ho.frames_by_owner(tmp_path / "own", {"s01_a": "Nikita", "s11_b": "Friend"})
    assert [p.name for p in out["Nikita"]] == ["s01_a_01.jpg", "s01_a_02.jpg"]
    assert [p.name for p in out["Friend"]] == ["s11_b_01.jpg"]


def test_external_keeps_only_apple_pear_frames(tmp_path):
    ext = tmp_path / "ext"
    labels = {"a": "0 .5 .5 .1 .1\n2 .3 .3 .1 .1\n", "b": "0 .5 .5 .1 .1\n3 .2 .2 .1 .1\n", "c": "", "d": "1 .5 .5 .2 .2\n"}
    for stem, text in labels.items():
        _img(ext / "images" / f"{stem}.jpg")
        (ext / "labels").mkdir(exist_ok=True)
        (ext / "labels" / f"{stem}.txt").write_text(text)
    assert [p.stem for p in ho.external_apple_pear(ext)] == ["a"]


def test_yaml_points_at_lists(tmp_path):
    a = ho.write_list(tmp_path / "a.txt", [tmp_path / "x.jpg"])
    b = ho.write_list(tmp_path / "b.txt", [tmp_path / "y.jpg"])
    ho.write_yaml(tmp_path / "ab.yaml", [a], b)
    cfg = yaml.safe_load((tmp_path / "ab.yaml").read_text())
    assert cfg["train"] == [str(a.resolve())] and cfg["val"] == str(b.resolve())
    assert cfg["names"] == {0: "apple", 1: "banana", 2: "pear", 3: "orange"}
    assert a.read_text().strip() == (tmp_path / "x.jpg").as_posix()
