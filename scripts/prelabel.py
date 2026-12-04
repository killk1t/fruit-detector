"""Предразметка своих фото готовой COCO-моделью, чтобы не рисовать каждую рамку с нуля.

COCO знает apple, banana, orange — их рамки подставляются автоматически.
Груш в COCO нет: их размечаем вручную. ВСЕ предразмеченные рамки обязательно проверяем глазами
(лишние удаляем, недостающие дорисовываем; мандарины и лимоны — НЕ orange).
В README указываем, что предразметка делалась моделью и потом исправлялась вручную.

Пример:
    python scripts/prelabel.py --images datasets/raw/own/images --out datasets/raw/own/prelabels
Результат: YOLO-файлы .txt + classes.txt + data.yaml — их можно загрузить в Roboflow/CVAT вместе с картинками.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fruitscan.boxes import Box  # noqa: E402
from fruitscan.classes import CLASS_NAMES, COCO_TO_OURS  # noqa: E402
from fruitscan.detector import pick_device  # noqa: E402
from fruitscan.yolo_io import image_size, list_images, write_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolo11m.pt", help="COCO-модель Ultralytics (скачается автоматически)")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    device = pick_device(args.device)
    images_dir, out = Path(args.images), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = {c: 0 for c in CLASS_NAMES}
    for img in list_images(images_dir):
        w, h = image_size(img)
        r = model.predict(str(img), conf=args.conf, device=device, verbose=False)[0]
        boxes = []
        for xyxy, cls_id in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()):
            ours = COCO_TO_OURS.get(int(cls_id))
            if ours is None:
                continue
            boxes.append(Box(CLASS_NAMES[ours], *xyxy))
            total[CLASS_NAMES[ours]] += 1
        write_labels(out / img.relative_to(images_dir).with_suffix(".txt"), boxes, w, h)

    (out / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (out / "data.yaml").write_text(
        "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASS_NAMES)), encoding="utf-8"
    )
    print(f"Предразметка готова: {total}. Груши (pear) разметьте вручную и проверьте все рамки.")


if __name__ == "__main__":
    main()
