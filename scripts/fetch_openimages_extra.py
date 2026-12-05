"""Download the extra Open Images V7 training photos listed in data/openimages_extra.csv (train only).

Why: the model saw only a handful of different physical pears and apples in our own photos, so it is unsure on
fruit it has never seen (Platon's tests, Sat 5 Dec). This list adds 297 photos from the Open Images *train* split:
177 with pears, 100 with apples only and 20 with whole oranges. Same filters as download_openimages.py (no group-of
boxes, no depictions, no bananas). Pears were checked on contact sheets. Oranges were checked one by one: of 188
candidates (already without photos tagged lemon/grapefruit/mandarin/tangerine/clementine/pomelo/juice/drawing),
only 20 show whole real oranges with every orange boxed; the rest are slices, mandarins, lemons, peel or half-labelled
piles, which our labelling rules do not count. Bananas are left out: Open Images often boxes a whole bunch as one.

    python scripts/fetch_openimages_extra.py

Result: datasets/openimages_extra/images/*.jpg + labels/*.txt (YOLO, our class order), used by data/data_oi2.yaml.

Run 2 (data/data_oi3.yaml) leaves out every photo that has a pear: with them, pear false positives on our own val went
from 10 to 28 (y11m_640_oi2), so:

    python scripts/fetch_openimages_extra.py --skip-class 2 --out datasets/openimages_extra_nopear
Images: Open Images V7 (https://storage.googleapis.com/openimages/web/index.html), CC BY 2.0 per image;
boxes: CC BY 4.0. A re-run skips files that already exist.
"""

import argparse
import csv
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg"
HEADERS = {"User-Agent": "fruitscan-hackathon/0.1"}


def read_list(path: Path) -> list[tuple[str, list[str]]]:
    """data/openimages_extra.csv -> [(image_id, [yolo label lines])]."""
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["image_id"], [ln for ln in r["yolo_labels"].split(";") if ln]) for r in csv.DictReader(f)]


def skip_classes(items: list[tuple[str, list[str]]], skip: set[int]) -> list[tuple[str, list[str]]]:
    """Drop photos that contain a box of any class in `skip`."""
    return [(i, lines) for i, lines in items if not any(int(ln.split()[0]) in skip for ln in lines)]


def fetch(image_id: str, dst: Path) -> str | None:
    if dst.exists() and dst.stat().st_size > 0:
        return None
    tmp = dst.with_suffix(".part")
    try:
        req = urllib.request.Request(IMAGE_URL.format(image_id=image_id), headers=HEADERS)
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(dst)
        return None
    except Exception as e:  # network hiccup: report and let the user re-run
        tmp.unlink(missing_ok=True)
        return f"{image_id}: {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=str(ROOT / "data" / "openimages_extra.csv"))
    ap.add_argument("--out", default=str(ROOT / "datasets" / "openimages_extra"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-class", type=int, action="append", default=[],
                    help="leave out photos with a box of this class id (2 = pear); can be repeated")
    args = ap.parse_args()

    items = skip_classes(read_list(Path(args.list)), set(args.skip_class))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for image_id, lines in items:
        (out / "labels" / f"oi_{image_id}.txt").write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")
    with ThreadPoolExecutor(args.workers) as pool:
        errors = [e for e in pool.map(lambda it: fetch(it[0], out / "images" / f"oi_{it[0]}.jpg"), items) if e]
    have = sum(1 for p in (out / "images").glob("*.jpg"))
    print(f"{have}/{len(items)} images in {out / 'images'}")
    if errors:
        print("Failed (run the command again):", *errors[:10], sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
