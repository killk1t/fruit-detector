"""Перевод эталонной разметки организаторов (COCO JSON) в YOLO-разметку для scripts/evaluate.py.

Набор организаторов пришёл как images/ + annotations.json (COCO: bbox = [x, y, ширина, высота] в пикселях,
категории по имени: apple, banana, pear, orange). evaluate.py читает YOLO-разметку (класс cx cy w h, доли
от размера кадра, порядок классов — src/fruitscan/classes.py), поэтому один раз переводим формат.
Рамки не меняются: только пересчёт координат. Кадр без рамок получает пустой .txt.

    python scripts/coco_to_yolo.py --coco to_test/annotations.json --out to_test/labels
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.classes import CLASS_NAMES  # noqa: E402


def coco_to_yolo(coco: dict) -> dict[str, list[str]]:
    """{имя файла: строки YOLO}. Классы сопоставляются по имени категории, а не по её id."""
    cat = {}
    for c in coco["categories"]:
        if c["name"] not in CLASS_NAMES:
            raise ValueError(f"неизвестная категория: {c['name']}")
        cat[c["id"]] = CLASS_NAMES.index(c["name"])
    images = {im["id"]: im for im in coco["images"]}
    lines: dict[str, list[str]] = defaultdict(list)
    for im in images.values():
        lines[Path(im["file_name"]).name]  # кадр без рамок -> пустой файл
    for a in coco["annotations"]:
        im = images[a["image_id"]]
        w, h = im["width"], im["height"]
        x, y, bw, bh = a["bbox"]
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
        if x2 <= x1 or y2 <= y1:
            continue
        lines[Path(im["file_name"]).name].append(
            f"{cat[a['category_id']]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return dict(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="annotations.json организаторов")
    ap.add_argument("--out", required=True, help="папка для .txt (рядом с images/)")
    args = ap.parse_args()
    coco = json.loads(Path(args.coco).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = coco_to_yolo(coco)
    for name, rows in labels.items():
        (out / f"{Path(name).stem}.txt").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    n_boxes = sum(len(r) for r in labels.values())
    print(f"{len(labels)} файлов разметки, {n_boxes} рамок -> {out}")


if __name__ == "__main__":
    main()
