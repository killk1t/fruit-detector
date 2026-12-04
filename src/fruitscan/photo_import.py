"""Import of our own photos: one folder per scene -> datasets/raw/own/images/<scene_id>_<nn>.jpg + data/scenes.csv.

Pure helpers live here so they can be tested; scripts/import_photos.py does the file work.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from fruitscan.images import open_image
from fruitscan.yolo_io import IMAGE_EXTS

SCENES_CSV_FIELDS = ["file", "scene_id", "place", "light", "background", "notes", "split"]
UNSUPPORTED_EXTS = {".heic", ".heif", ".dng", ".mov", ".mp4"}
NEAR_DUPLICATE_BITS = 5  # dHash distance (of 64 bits) at or below which two photos look almost the same


@dataclass
class PlannedCopy:
    src: Path
    scene_id: str
    dst_name: str
    sha256: str


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(image: Image.Image, size: int = 8) -> int:
    """Difference hash: 64-bit fingerprint that barely changes for near-identical photos."""
    small = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(small.tobytes())  # mode L: one byte per pixel
    bits = 0
    for row in range(size):
        for col in range(size):
            left, right = px[row * (size + 1) + col], px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def natural_key(path: Path) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def scene_folders(src_root: str | Path) -> list[Path]:
    src_root = Path(src_root)
    return sorted((p for p in src_root.iterdir() if p.is_dir() and not p.name.startswith(".")), key=natural_key)


def list_scene_files(folder: Path) -> tuple[list[Path], list[Path]]:
    """(images we can use, files we must reject such as HEIC or video), both in natural order."""
    images, rejected = [], []
    for p in sorted(folder.iterdir(), key=natural_key):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXTS:
            images.append(p)
        elif ext in UNSUPPORTED_EXTS:
            rejected.append(p)
    return images, rejected


def next_index(dest_dir: Path, scene_id: str) -> int:
    """Next free number for <scene_id>_<nn>.* in dest_dir (re-imports continue numbering)."""
    pattern = re.compile(rf"^{re.escape(scene_id)}_(\d+)$")
    used = [int(m.group(1)) for p in dest_dir.glob(f"{scene_id}_*") if (m := pattern.match(p.stem))]
    return max(used, default=0) + 1


def plan_scene(folder: Path, dest_dir: Path, known_hashes: set[str]) -> tuple[list[PlannedCopy], list[Path]]:
    """Plan copies for one scene folder. Files whose bytes are already in dest_dir are skipped (safe to re-run)."""
    scene_id = folder.name
    images, _ = list_scene_files(folder)
    idx = next_index(dest_dir, scene_id) if dest_dir.exists() else 1
    plan, skipped = [], []
    for img in images:
        digest = file_sha256(img)
        if digest in known_hashes:
            skipped.append(img)
            continue
        known_hashes.add(digest)
        ext = ".jpg" if img.suffix.lower() in (".jpg", ".jpeg") else img.suffix.lower()
        plan.append(PlannedCopy(img, scene_id, f"{scene_id}_{idx:02d}{ext}", digest))
        idx += 1
    return plan, skipped


def near_duplicates(paths: list[Path], max_bits: int = NEAR_DUPLICATE_BITS) -> list[tuple[Path, Path, int]]:
    """Pairs of photos that look almost the same (rules forbid counting such frames as separate photos)."""
    hashes = []
    for p in paths:
        with open_image(p) as im:
            hashes.append((p, dhash(im)))
    pairs = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = hamming(hashes[i][1], hashes[j][1])
            if d <= max_bits:
                pairs.append((hashes[i][0], hashes[j][0], d))
    return pairs


def read_shot_list(path: str | Path) -> dict[str, dict]:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["scene_id"].strip(): row for row in csv.DictReader(f) if row.get("scene_id")}


def read_scene_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.DictReader(f) if row.get("file")]


def merge_scene_rows(existing: list[dict], new: list[dict], present_files: set[str]) -> tuple[list[dict], list[str]]:
    """Keep existing rows whose photo exists (manual edits such as a pinned split survive), add new rows,
    drop rows that point to photos that are not there (e.g. the example rows). Returns (rows, dropped file names)."""
    by_file: dict[str, dict] = {}
    dropped = []
    for row in existing:
        if row["file"] in present_files:
            by_file[row["file"]] = {k: row.get(k, "") or "" for k in SCENES_CSV_FIELDS}
        else:
            dropped.append(row["file"])
    for row in new:
        by_file.setdefault(row["file"], {k: row.get(k, "") or "" for k in SCENES_CSV_FIELDS})
    rows = sorted(by_file.values(), key=lambda r: (r["scene_id"], [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", r["file"])]))
    return rows, dropped


def write_scene_rows(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SCENES_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def scene_row(file_name: str, scene_id: str, shot_list: dict[str, dict]) -> dict:
    meta = shot_list.get(scene_id, {})
    return {
        "file": file_name,
        "scene_id": scene_id,
        "place": meta.get("place", ""),
        "light": meta.get("light", ""),
        "background": meta.get("background", ""),
        "notes": meta.get("notes", ""),
        "split": "",
    }
