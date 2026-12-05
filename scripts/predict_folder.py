"""Автоматические предсказания для набора организаторов (или любой папки) на ЗАФИКСИРОВАННЫХ весах и пороге.

Пример:
    python scripts/predict_folder.py --images datasets/organizers/images --name organizers

Создаёт в reports/:
  <name>_predictions.json           — все предсказания с conf >= 0.001 (для mAP) + метаданные и SHA-256 весов
  <name>_working_point.json         — только предсказания с conf >= рабочего порога (что видит пользователь)
  <name>_working_point.csv          — то же построчно: image,class_name,confidence,x1,y1,x2,y2
  <name>_counts.csv                 — количество по классам на каждую картинку
  <name>_yolo/<image>.txt           — YOLO-формат с уверенностью: class cx cy w h conf
Формат передачи организаторы объявят заранее — при необходимости допишите конвертер, а не меняйте предсказания.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.boxes import count_by_class, filter_by_conf  # noqa: E402
from fruitscan.classes import CLASS_NAMES  # noqa: E402
from fruitscan.config import Config  # noqa: E402
from fruitscan.detector import Detector, hardware_info  # noqa: E402
from fruitscan.evaluation import LOW_CONF, predict_folder, save_predictions  # noqa: E402
from fruitscan.yolo_io import box_to_yolo_line, image_size  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--name", default="organizers")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = ap.parse_args()

    cfg = Config.load(args.config)
    det = Detector.from_config(cfg)
    preds, speed = predict_folder(det, args.images, conf=LOW_CONF)
    meta = {
        "weights": str(cfg.weights),
        "weights_sha256": hashlib.sha256(cfg.weights.read_bytes()).hexdigest(),
        "conf_threshold": cfg.conf_threshold, "imgsz": cfg.imgsz, "iou_nms": cfg.iou_nms, "tta": cfg.tta, "end2end": cfg.end2end,
        "device": det.device, "hardware": hardware_info(det.device), "speed_ms_per_image": speed,
    }
    out = ROOT / "reports"
    save_predictions(preds, out / f"{args.name}_predictions.json", meta)

    working = {k: filter_by_conf(v, cfg.conf_threshold) for k, v in preds.items()}
    save_predictions(working, out / f"{args.name}_working_point.json", meta)

    with open(out / f"{args.name}_working_point.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "class_name", "confidence", "x1", "y1", "x2", "y2"])
        for img, boxes in working.items():
            for b in boxes:
                w.writerow([img, b.class_name, f"{b.confidence:.4f}",
                            f"{b.x1:.1f}", f"{b.y1:.1f}", f"{b.x2:.1f}", f"{b.y2:.1f}"])

    with open(out / f"{args.name}_counts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", *CLASS_NAMES, "total"])
        for img, boxes in working.items():
            c = count_by_class(boxes)
            w.writerow([img, *[c[n] for n in CLASS_NAMES], sum(c.values())])

    yolo_dir = out / f"{args.name}_yolo"
    yolo_dir.mkdir(exist_ok=True)
    images_dir = Path(args.images)
    for img, boxes in working.items():
        wdt, hgt = image_size(images_dir / img)
        lines = [f"{box_to_yolo_line(b, wdt, hgt)} {b.confidence:.4f}" for b in boxes]
        target = yolo_dir / Path(img).with_suffix(".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    print(json.dumps({"images": len(preds), "conf_threshold": cfg.conf_threshold,
                      "weights_sha256": meta["weights_sha256"][:16], "speed": speed}, ensure_ascii=False, indent=1))
    print(f"Файлы в {out}")


if __name__ == "__main__":
    main()
