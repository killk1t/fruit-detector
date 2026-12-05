"""Оценка модели: mAP50, mAP50:95, P/R/F1 по классам, Macro F1, ошибка подсчёта, скорость.

1) Своя проверочная часть + выбор рабочего порога (делается ОДИН раз, до набора организаторов):
    python scripts/evaluate.py --name own_val --images datasets/own/val/images --labels datasets/own/val/labels --sweep --write-config

2) Набор организаторов (если выдадут разметку) — порог берётся из config.yaml, подбирать его нельзя:
    python scripts/evaluate.py --name organizers --images datasets/organizers/images --labels datasets/organizers/labels

Повторный подсчёт без запуска модели: добавьте --preds reports/<name>_predictions.json
Результаты: reports/<name>_metrics.md и reports/<name>_metrics.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.config import Config, set_conf_threshold  # noqa: E402
from fruitscan.evaluation import LOW_CONF, load_predictions, predict_folder, save_predictions  # noqa: E402
from fruitscan.metrics import best_threshold, full_report, report_to_markdown, sweep_thresholds  # noqa: E402
from fruitscan.yolo_io import load_ground_truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="имя прогона: own_val, organizers, ...")
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--weights", default=None, help="по умолчанию — из config.yaml")
    ap.add_argument("--preds", default=None, help="готовые предсказания (JSON) вместо запуска модели")
    ap.add_argument("--conf", type=float, default=None, help="рабочий порог; по умолчанию — из config.yaml")
    ap.add_argument("--sweep", action="store_true", help="подобрать порог по максимуму Macro F1 (только своя val!)")
    ap.add_argument("--write-config", action="store_true", help="записать подобранный порог в config.yaml")
    ap.add_argument("--tta", choices=["on", "off"], default=None,
                    help="test-time augmentation; по умолчанию — model.tta из config.yaml (сравнивать только на своей val)")
    ap.add_argument("--end2end", choices=["on", "off"], default=None,
                    help="только YOLO26: on = голова без NMS, off = обычная голова + NMS; по умолчанию — model.end2end")
    args = ap.parse_args()

    if args.sweep and "org" in args.name.lower():
        sys.exit("Подбирать порог на наборе организаторов запрещено условиями. Используйте порог из config.yaml.")

    cfg = Config.load(args.config)
    weights = Path(args.weights) if args.weights else cfg.weights
    gt = load_ground_truth(args.images, args.labels)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    if args.preds:
        preds, meta = load_predictions(args.preds)
    else:
        from fruitscan.detector import Detector, hardware_info

        tta = cfg.tta if args.tta is None else args.tta == "on"
        end2end = cfg.end2end if args.end2end is None else args.end2end == "on"
        det = Detector(weights, imgsz=cfg.imgsz, iou_nms=cfg.iou_nms, device=cfg.device, tta=tta, end2end=end2end)
        preds, speed = predict_folder(det, args.images, conf=LOW_CONF)
        meta = {
            "weights": str(weights),
            "weights_sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
            "imgsz": cfg.imgsz, "iou_nms": cfg.iou_nms, "tta": tta, "end2end": end2end, "device": det.device,
            "hardware": hardware_info(det.device), "speed_ms_per_image": speed,
        }
        save_predictions(preds, out / f"{args.name}_predictions.json", meta)

    conf = args.conf if args.conf is not None else cfg.conf_threshold
    if args.sweep:
        rows = sweep_thresholds(gt, preds)
        conf = best_threshold(rows)
        print("Порог | Macro F1")
        for r in rows:
            mark = "  <- выбран" if r["conf"] == conf else ""
            print(f"{r['conf']:.2f}  | {r['macro_f1']:.3f}{mark}")
        (out / f"{args.name}_threshold_sweep.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        if args.write_config:
            set_conf_threshold(conf, args.config)
            print(f"Порог {conf:.2f} записан в {args.config}")

    report = full_report(gt, preds, conf_thr=conf, iou_thr=0.5)
    report.extra = {
        "веса (SHA-256)": meta.get("weights_sha256", "n/a")[:16],
        "скорость, мс/изобр. (среднее/медиана)": (
            f"{meta['speed_ms_per_image']['mean_ms']} / {meta['speed_ms_per_image']['median_ms']}"
            if "speed_ms_per_image" in meta else "n/a"),
        "устройство": meta.get("hardware", "n/a"),
        "imgsz / NMS IoU / TTA / end2end": (f"{meta.get('imgsz', 'n/a')} / {meta.get('iou_nms', 'n/a')} / "
                                           f"{meta.get('tta', False)} / {meta.get('end2end')}"),
    }
    md = report_to_markdown(report, title=f"Результаты: {args.name}")
    print("\n" + md)
    (out / f"{args.name}_metrics.md").write_text(md, encoding="utf-8")
    (out / f"{args.name}_metrics.json").write_text(
        json.dumps({**report.to_dict(), "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
