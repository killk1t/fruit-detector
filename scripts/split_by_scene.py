"""Разбиение СВОИХ фото на train/val по сценам (вся серия съёмки целиком попадает в одну часть).

Вход:
  datasets/raw/own/images/*.jpg   — все свои кадры
  datasets/raw/own/labels/*.txt   — проверенная разметка YOLO (нет файла или он пуст = кадр без фруктов)
  data/scenes.csv                 — file,scene_id,place,light,background,notes,split
                                    (split можно оставить пустым; train/val в нём — ручное закрепление сцены)
Выход:
  datasets/own/{train,val}/{images,labels}
  data/split.csv                  — какой кадр куда попал (для README)

Пример:
    python scripts/split_by_scene.py --seed 0
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.dataset import (  # noqa: E402
    REQ_TOTAL, REQ_TRAIN, REQ_VAL, Stats, check, image_stats, read_scenes_csv, split_scenes, stats_markdown,
)
from fruitscan.images import copy_oriented  # noqa: E402
from fruitscan.yolo_io import image_size, list_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="datasets/raw/own")
    ap.add_argument("--scenes", default="data/scenes.csv")
    ap.add_argument("--out", default="datasets/own")
    ap.add_argument("--val-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw, out = ROOT / args.raw, ROOT / args.out
    images_dir, labels_dir = raw / "images", raw / "labels"
    rows = read_scenes_csv(ROOT / args.scenes)
    scene_of = {r["file"]: r["scene_id"].strip() for r in rows}
    fixed = {r["scene_id"].strip(): r["split"].strip() for r in rows if r.get("split", "").strip() in ("train", "val")}

    images = list_images(images_dir)
    missing = [p.name for p in images if p.name not in scene_of]
    if missing:
        sys.exit(f"Эти кадры не описаны в {args.scenes}: {missing[:10]}{' …' if len(missing) > 10 else ''}")

    per_image, scene_stats = {}, {}
    for img in images:
        w, h = image_size(img)
        st = image_stats(labels_dir / f"{img.stem}.txt", w, h)
        per_image[img.name] = st
        sid = scene_of[img.name]
        scene_stats[sid] = scene_stats.get(sid, Stats()).add(st)

    total = Stats()
    for st in scene_stats.values():
        total = total.add(st)
    problems = check(total, REQ_TOTAL)
    if problems:
        print("[!] Весь набор пока НЕ выполняет минимумы ТЗ:", "; ".join(problems))

    assign = split_scenes(scene_stats, fixed=fixed, val_fraction=args.val_fraction, seed=args.seed)

    for part in ("train", "val"):
        for sub in ("images", "labels"):
            d = out / part / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)

    parts = {"train": Stats(), "val": Stats()}
    with open(ROOT / "data" / "split.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "scene_id", "split"])
        for img in images:
            part = assign[scene_of[img.name]]
            copy_oriented(img, out / part / "images" / img.name)  # поворот по EXIF «впекается» в пиксели
            lbl = labels_dir / f"{img.stem}.txt"
            target = out / part / "labels" / f"{img.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, target)
            else:
                target.write_text("", encoding="utf-8")  # явный пустой файл = кадр без целевых объектов
            parts[part] = parts[part].add(per_image[img.name])
            wr.writerow([img.name, scene_of[img.name], part])

    n_val_scenes = sum(1 for p in assign.values() if p == "val")
    print(f"Сцен: {len(assign)} (val: {n_val_scenes}, train: {len(assign) - n_val_scenes})\n")
    print(stats_markdown({"train": parts["train"], "val": parts["val"], "всего": total}))
    for name, req in (("train", REQ_TRAIN), ("val", REQ_VAL)):
        p = check(parts[name], req)
        print(f"{name}: {'OK' if not p else 'НЕ ВЫПОЛНЕНО — ' + '; '.join(p)}")


if __name__ == "__main__":
    main()
