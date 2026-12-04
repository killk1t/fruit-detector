"""Скачивание картинок Open Images V7 с яблоками, бананами, грушами и апельсинами в формате YOLO.

Зачем: в стартовом Kaggle-наборе и в COCO нет груш. Open Images даёт размеченные груши.
Эти картинки идут ТОЛЬКО в обучающую часть и указываются в README как внешний источник.
Своя съёмка остаётся обязательной — это не замена.

Пример (быстрый, части validation и test, аннотации — десятки МБ):
    python scripts/download_openimages.py --max-pear 600 --max-other 150
Если груш окажется мало — добавить train (файл аннотаций train весит порядка пары гигабайт, качается один раз):
    python scripts/download_openimages.py --splits validation test train --max-pear 800
Сначала посмотреть, сколько есть, ничего не скачивая из картинок:
    python scripts/download_openimages.py --dry-run

Результат:
  datasets/openimages_yolo/images/*.jpg, labels/*.txt — в обучение идут только картинки с яблоками/грушами: data/data_oi.yaml
                                                        (список пишет scripts/holdout_experiment.py)
  datasets/openimages_yolo/sources.csv                 — откуда взята каждая картинка (для README)
Обязательно просмотрите часть картинок с рамками: python scripts/preview_labels.py --images datasets/openimages_yolo/images --labels datasets/openimages_yolo/labels
"""

import argparse
import csv
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.classes import CLASS_NAMES  # noqa: E402
from fruitscan.openimages import (  # noqa: E402
    FALLBACK_MIDS, clean_image, read_boxes, read_csv_rows, resolve_mids, select_images, yolo_lines,
)

# Официальные источники Open Images (их же использует FiftyOne)
CLASSES_URL = "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
BBOX_URLS = {
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
    "train": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
HEADERS = {"User-Agent": "fruitscan-hackathon/0.1"}


def download(url: str, dst: Path, quiet: bool = False) -> Path:
    """Скачивает файл, если его ещё нет (повторный запуск ничего не качает заново)."""
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, next_report = 0, 0.1
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if not quiet and total and done / total >= next_report:
                print(f"  {dst.name}: {done / total:.0%} из {total / 1e6:.0f} МБ")
                next_report += 0.1
    tmp.replace(dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["validation", "test"], choices=list(BBOX_URLS))
    ap.add_argument("--max-pear", type=int, default=600, help="сколько картинок с грушами взять максимум")
    ap.add_argument("--max-other", type=int, default=150, help="то же для яблок, бананов и апельсинов")
    ap.add_argument("--drop-depiction-images", action="store_true",
                    help="выбрасывать картинки с нарисованными фруктами целиком (по умолчанию — только их рамки)")
    ap.add_argument("--cache", default="datasets/raw/openimages", help="куда класть CSV-файлы аннотаций")
    ap.add_argument("--out", default="datasets/openimages_yolo")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="только посчитать, картинки не качать")
    # для тестов и зеркал
    ap.add_argument("--classes-url", default=CLASSES_URL)
    ap.add_argument("--bbox-url-template", default=None, help="например file:///tmp/{split}.csv")
    ap.add_argument("--image-url-template", default=IMAGE_URL)
    args = ap.parse_args()

    cache, out = ROOT / args.cache, ROOT / args.out

    print("1/4 Список классов Open Images")
    try:
        cls_file = download(args.classes_url, cache / "class-descriptions-boxable.csv")
        with open(cls_file, encoding="utf-8", newline="") as f:
            mid_map = resolve_mids(csv.reader(f))
    except Exception as e:  # noqa: BLE001
        print(f"  [!] не удалось получить список классов ({e}); беру встроенные MID")
        mid_map = dict(FALLBACK_MIDS)
    print("  ", {v: k for k, v in mid_map.items()})

    print("2/4 Аннотации рамок")
    images: dict[str, list] = {}
    for split in args.splits:
        url = args.bbox_url_template.format(split=split) if args.bbox_url_template else BBOX_URLS[split]
        path = download(url, cache / Path(url).name)
        found = read_boxes(read_csv_rows(path), mid_map, prefix=f"{split}/")
        print(f"   {split}: картинок с нашими классами — {len(found)}")
        images.update(found)

    kept, dropped_group, removed_depiction = {}, 0, 0
    for img, boxes in images.items():
        cleaned = clean_image(boxes, args.drop_depiction_images)
        if cleaned is None:
            dropped_group += 1
            continue
        removed_depiction += len(boxes) - len(cleaned)
        kept[img] = cleaned
    print(f"   выброшено картинок с рамками «на кучу» (IsGroupOf){' или рисунками' if args.drop_depiction_images else ''}: "
          f"{dropped_group}; убрано рамок с нарисованными фруктами: {removed_depiction}")
    avail = {c: sum(1 for bs in kept.values() if any(b.cls == c for b in bs)) for c in CLASS_NAMES}
    print(f"   доступно картинок по классам: {avail}")

    quotas = {c: (args.max_pear if c == "pear" else args.max_other) for c in CLASS_NAMES}
    chosen = select_images(kept, quotas, seed=args.seed)
    boxes_per_class = {c: sum(1 for i in chosen for b in kept[i] if b.cls == c) for c in CLASS_NAMES}
    print(f"3/4 Выбрано картинок: {len(chosen)}; рамок по классам: {boxes_per_class}")
    if avail["pear"] < args.max_pear and "train" not in args.splits:
        print("   Груш меньше, чем просили. Можно добавить --splits validation test train")
    if args.dry_run:
        return

    print("4/4 Скачивание картинок и запись разметки")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    def fetch(key: str):
        split, image_id = key.split("/", 1)
        name = f"oi_{split}_{image_id}"
        url = args.image_url_template.format(split=split, image_id=image_id)
        download(url, out / "images" / f"{name}.jpg", quiet=True)
        (out / "labels" / f"{name}.txt").write_text("\n".join(yolo_lines(kept[key])) + "\n", encoding="utf-8")
        return key, name, url

    ok, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, k): k for k in chosen}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                ok.append(fut.result())
            except Exception as e:  # noqa: BLE001
                failed.append((futures[fut], str(e)))
            if n % 50 == 0 or n == len(futures):
                print(f"   {n}/{len(futures)}")

    with open(out / "sources.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "open_images_id", "url"])
        for key, name, url in sorted(ok, key=lambda t: t[1]):
            split, image_id = key.split("/", 1)
            w.writerow([f"{name}.jpg", split, image_id, url])

    print(f"Готово: {len(ok)} картинок в {out}. Ошибок скачивания: {len(failed)}")
    for key, err in failed[:10]:
        print(f"   [!] {key}: {err}")
    print("Источник для README: Open Images Dataset V7 (Google), изображения под CC BY 2.0, аннотации под CC BY 4.0; "
          "список файлов — datasets/openimages_yolo/sources.csv")


if __name__ == "__main__":
    main()
