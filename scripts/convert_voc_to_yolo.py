"""Конвертация стартового Kaggle-датасета «Fruit Images for Object Detection» (Pascal VOC, .xml) в формат YOLO.

Пример:
    python scripts/convert_voc_to_yolo.py --src datasets/raw/kaggle --dst datasets/kaggle_yolo

Берутся только apple, banana, orange (груши в этом наборе нет). Картинки копируются,
разметка пишется в datasets/kaggle_yolo/labels. Этот набор идёт ТОЛЬКО в обучающую часть.
"""

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fruitscan.boxes import Box  # noqa: E402
from fruitscan.classes import CLASS_NAMES  # noqa: E402
from fruitscan.yolo_io import IMAGE_EXTS, image_size, write_labels  # noqa: E402


def find_image(xml_path: Path, filename: str | None) -> Path | None:
    candidates = []
    if filename:
        candidates.append(xml_path.parent / filename)
    candidates += [xml_path.with_suffix(ext) for ext in IMAGE_EXTS] + [xml_path.with_suffix(ext.upper()) for ext in IMAGE_EXTS]
    return next((c for c in candidates if c.exists()), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="папка с распакованным архивом Kaggle")
    ap.add_argument("--dst", default="datasets/kaggle_yolo")
    ap.add_argument("--prefix", default="kaggle_", help="префикс имён, чтобы не путать со своими фото")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)

    n_img, n_obj, skipped = 0, {c: 0 for c in CLASS_NAMES}, {}
    for xml_path in sorted(src.rglob("*.xml")):
        root = ET.parse(xml_path).getroot()
        img_path = find_image(xml_path, root.findtext("filename"))
        if img_path is None:
            print(f"[!] нет картинки для {xml_path}")
            continue
        # в части файлов этого набора width/height = 0, поэтому размер берём из самой картинки
        w, h = image_size(img_path)
        boxes = []
        for obj in root.iter("object"):
            name = (obj.findtext("name") or "").strip().lower()
            if name not in CLASS_NAMES:
                skipped[name] = skipped.get(name, 0) + 1
                continue
            bb = obj.find("bndbox")
            x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            boxes.append(Box(name, x1, y1, x2, y2))
            n_obj[name] += 1
        stem = f"{args.prefix}{xml_path.parent.name}_{img_path.stem}"
        shutil.copy2(img_path, dst / "images" / f"{stem}{img_path.suffix.lower()}")
        write_labels(dst / "labels" / f"{stem}.txt", boxes, w, h)
        n_img += 1

    print(f"Готово: {n_img} картинок, объекты: {n_obj}")
    if skipped:
        print(f"Пропущены классы: {skipped}")


if __name__ == "__main__":
    main()
