"""Картинки с наложенной разметкой — для проверки глазами (своей, напарника, Kaggle, Open Images).

Пример:
    python scripts/preview_labels.py --images datasets/openimages_yolo/images --labels datasets/openimages_yolo/labels --n 40
    python scripts/preview_labels.py --images datasets/raw/own/images --labels datasets/raw/own/labels --all
Результат: reports/preview/<имя папки>/*.jpg — открыть в просмотрщике и пролистать.
Ищем: пропущенные фрукты, лишние рамки, мандарины/лимоны под меткой orange, кривые рамки после поворота.
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.boxes import count_by_class  # noqa: E402
from fruitscan.draw import draw_boxes  # noqa: E402
from fruitscan.images import open_image  # noqa: E402
from fruitscan.yolo_io import label_path_for, list_images, read_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n", type=int, default=30, help="сколько случайных картинок")
    ap.add_argument("--all", action="store_true", help="все картинки")
    ap.add_argument("--class", dest="only_class", default=None, help="только картинки с этим классом, например orange")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    images_dir, labels_dir = Path(args.images), Path(args.labels)
    out = Path(args.out) if args.out else ROOT / "reports" / "preview" / images_dir.parent.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    items = []
    for img in list_images(images_dir):
        im = open_image(img)
        boxes = read_labels(label_path_for(img, images_dir, labels_dir), *im.size)
        if args.only_class and not any(b.class_name == args.only_class for b in boxes):
            continue
        items.append((img, boxes))
    if not args.all:
        random.Random(args.seed).shuffle(items)
        items = items[: args.n]

    for img, boxes in items:
        drawn = draw_boxes(open_image(img), boxes, show_conf=False)
        drawn.thumbnail((1280, 1280))
        counts = "_".join(f"{k}{v}" for k, v in count_by_class(boxes).items() if v) or "empty"
        drawn.save(out / f"{img.stem}__{counts}.jpg", quality=88)
    print(f"Сохранено {len(items)} картинок в {out}")


if __name__ == "__main__":
    main()
