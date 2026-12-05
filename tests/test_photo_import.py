import csv
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from fruitscan.photo_import import dhash, hamming, merge_scene_rows, near_duplicates

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("import_photos", ROOT / "scripts" / "import_photos.py")
import_photos = importlib.util.module_from_spec(spec)
spec.loader.exec_module(import_photos)


def noise_image(path: Path, seed: int, size=(64, 48)) -> Path:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path, quality=95)
    return path


def make_shoot(root: Path) -> Path:
    src = root / "phone"
    (src / "s01_kitchen_table_ceiling").mkdir(parents=True)
    (src / "s09_empty_lookalikes").mkdir(parents=True)
    for i in range(3):
        noise_image(src / "s01_kitchen_table_ceiling" / f"IMG_{i + 1:04d}.JPG", seed=i)
    noise_image(src / "s09_empty_lookalikes" / "IMG_0001.jpg", seed=10)  # same name as in s01: must not collide
    return src


def shot_list(root: Path) -> Path:
    p = root / "shot_list.csv"
    p.write_text(
        "scene_id,owner,frames,place,light,background,notes\n"
        "s01_kitchen_table_ceiling,Nikita,12,kitchen table,ceiling light,light table,mixed\n"
        "s09_empty_lookalikes,Nikita,13,table,ceiling light,mixed,EMPTY\n",
        encoding="utf-8",
    )
    return p


def run(root: Path, src: Path, *extra) -> int:
    return import_photos.main([
        "--src", str(src), "--dest", str(root / "images"), "--scenes", str(root / "scenes.csv"),
        "--shot-list", str(shot_list(root)), *extra,
    ])


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_import_renames_by_scene_and_fills_scenes_csv(tmp_path):
    src = make_shoot(tmp_path)
    assert run(tmp_path, src) == 0
    names = sorted(p.name for p in (tmp_path / "images").iterdir())
    assert names == [
        "s01_kitchen_table_ceiling_01.jpg", "s01_kitchen_table_ceiling_02.jpg", "s01_kitchen_table_ceiling_03.jpg",
        "s09_empty_lookalikes_01.jpg",
    ]
    rows = read_rows(tmp_path / "scenes.csv")
    assert [r["file"] for r in rows] == names
    assert rows[0]["place"] == "kitchen table" and rows[0]["light"] == "ceiling light"
    assert rows[-1]["scene_id"] == "s09_empty_lookalikes"


def test_import_is_idempotent_and_continues_numbering(tmp_path):
    src = make_shoot(tmp_path)
    assert run(tmp_path, src) == 0
    assert run(tmp_path, src) == 0  # nothing new
    assert len(list((tmp_path / "images").iterdir())) == 4
    noise_image(src / "s01_kitchen_table_ceiling" / "IMG_0099.jpg", seed=99)
    assert run(tmp_path, src) == 0
    assert (tmp_path / "images" / "s01_kitchen_table_ceiling_04.jpg").exists()
    assert len(read_rows(tmp_path / "scenes.csv")) == 5


def test_example_rows_are_dropped_and_manual_split_kept(tmp_path):
    src = make_shoot(tmp_path)
    (tmp_path / "scenes.csv").write_text(
        "file,scene_id,place,light,background,notes,split\n"
        "IMG_0001.jpg,s01_example,кухня,день,стол,пример,\n", encoding="utf-8")
    assert run(tmp_path, src) == 0
    rows = read_rows(tmp_path / "scenes.csv")
    assert all(r["file"] != "IMG_0001.jpg" for r in rows)
    # pin a split by hand, re-run: the manual edit survives
    rows[0]["split"] = "val"
    with open(tmp_path / "scenes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    assert run(tmp_path, src) == 0
    assert read_rows(tmp_path / "scenes.csv")[0]["split"] == "val"


def test_heic_is_rejected_and_nothing_copied(tmp_path):
    src = make_shoot(tmp_path)
    (src / "s01_kitchen_table_ceiling" / "IMG_0100.HEIC").write_bytes(b"not really heic")
    assert run(tmp_path, src) == 1
    assert not (tmp_path / "images").exists()


def test_dry_run_copies_nothing(tmp_path):
    src = make_shoot(tmp_path)
    assert run(tmp_path, src, "--dry-run") == 0
    assert not (tmp_path / "images").exists()


def test_near_duplicates_detected(tmp_path):
    a = noise_image(tmp_path / "a.jpg", seed=1, size=(256, 192))
    with Image.open(a) as im:
        ImageEnhance.Brightness(im).enhance(1.05).save(tmp_path / "a_brighter.jpg", quality=90)
    b = noise_image(tmp_path / "b.jpg", seed=2, size=(256, 192))
    pairs = near_duplicates([a, tmp_path / "a_brighter.jpg", b])
    assert [(p.name, q.name) for p, q, _ in pairs] == [("a.jpg", "a_brighter.jpg")]


def test_dhash_distance_basics(tmp_path):
    a = Image.new("RGB", (32, 32), "white")
    assert hamming(dhash(a), dhash(a.copy())) == 0


def test_merge_scene_rows_drops_missing_files():
    rows, dropped = merge_scene_rows(
        [{"file": "gone.jpg", "scene_id": "s01"}, {"file": "s01_01.jpg", "scene_id": "s01", "split": "train"}],
        [{"file": "s01_02.jpg", "scene_id": "s01"}],
        present_files={"s01_01.jpg", "s01_02.jpg"},
    )
    assert dropped == ["gone.jpg"]
    assert [r["file"] for r in rows] == ["s01_01.jpg", "s01_02.jpg"]
    assert rows[0]["split"] == "train"


def test_shot_list_design_can_be_split_by_scene():
    """docs/SHOT_LIST.md: 16 fruit scenes (>= 12 photos, no empty frames) + 4 empty scenes (>= 13 photos).
    Rows are updated to the real counts as scenes are shot, so only the planned minimum (244) is fixed.
    With every fruit in >= 6 photos per scene, a split meeting the rules' minimums must exist."""
    from fruitscan.classes import CLASS_NAMES
    from fruitscan.dataset import REQ_TRAIN, REQ_VAL, Stats, check, split_scenes

    def scene(frames, empty, per_class):
        s = Stats(frames, empty)
        s.per_class = {c: per_class for c in CLASS_NAMES}
        return s

    shots = read_rows(ROOT / "data" / "shot_list.csv")
    assert len(shots) == 20 and sum(int(r["frames"]) for r in shots) >= 244
    scenes = {}
    for r in shots:
        n = int(r["frames"])
        scenes[r["scene_id"]] = scene(n, n, 0) if "empty" in r["scene_id"] else scene(n, 0, 6)
    assign = split_scenes(scenes, seed=0, attempts=200)
    parts = {"train": Stats(), "val": Stats()}
    for sid, part in assign.items():
        parts[part] = parts[part].add(scenes[sid])
    assert check(parts["val"], REQ_VAL) == [] and check(parts["train"], REQ_TRAIN) == []
