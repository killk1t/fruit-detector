"""Перевод предсказаний на наборе организаторов в формат, который просили организаторы.

Ответ организаторов в чате хакатона: «можно график или файл с расчётом метрик, а также json с id, имя изображения,
класс и степень уверенности». Скрипт только ПЕРЕФОРМАТИРУЕТ сохранённые предсказания зафиксированной модели:
ни одна рамка, класс, уверенность или порог не меняются (порог берётся из meta предсказаний, то есть из config.yaml).

Запуск из корня проекта после predict_folder.py и evaluate.py:
    python scripts/make_submission.py

Вход (по умолчанию):
    reports/organizers_predictions.json   — scripts/predict_folder.py --name organizers
    reports/organizers_metrics.json       — scripts/evaluate.py --name organizers ... (для графика)
    to_test/annotations.json              — COCO-файл организаторов (их id изображений и классов)

Выход в reports/:
    organizers_submission.json    рамки на рабочем пороге (0,50): id, image_id, image_name, class_id, class_name,
                                  confidence, bbox_xyxy; плюс число фруктов каждого вида на каждом изображении
    organizers_coco_results.json  ВСЕ рамки (уверенность >= 0,001) в стандартном формате результатов COCO — для mAP
    organizers_metrics.png        график: Precision, Recall, F1 и AP50 по классам + итоговые цифры
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="reports/organizers_predictions.json")
    ap.add_argument("--metrics", default="reports/organizers_metrics.json")
    ap.add_argument("--coco", default="to_test/annotations.json")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    data = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    meta, preds = data["meta"], data["predictions"]
    conf = meta.get("conf_threshold")
    if conf is None:
        raise SystemExit("No conf_threshold in the predictions meta: rerun scripts/predict_folder.py")

    coco = json.loads(Path(args.coco).read_text(encoding="utf-8"))
    image_id = {Path(im["file_name"]).name: im["id"] for im in coco["images"]}
    class_id = {c["name"]: c["id"] for c in coco["categories"]}
    missing = sorted(set(image_id) - set(preds))
    extra = sorted(set(preds) - set(image_id))
    if missing or extra:
        raise SystemExit(f"Image lists differ: {len(missing)} without predictions, {len(extra)} unknown")

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    rows, counts, coco_results = [], [], []
    for name in sorted(preds, key=lambda n: image_id[n]):
        n_by_class = {c: 0 for c in class_id}
        for b in sorted(preds[name], key=lambda b: -b["confidence"]):
            xyxy = [round(b["x1"], 1), round(b["y1"], 1), round(b["x2"], 1), round(b["y2"], 1)]
            coco_results.append({
                "image_id": image_id[name], "category_id": class_id[b["class_name"]],
                "bbox": [xyxy[0], xyxy[1], round(xyxy[2] - xyxy[0], 1), round(xyxy[3] - xyxy[1], 1)],
                "score": round(b["confidence"], 4),
            })
            if b["confidence"] >= conf:
                rows.append({
                    "id": len(rows) + 1, "image_id": image_id[name], "image_name": name,
                    "class_id": class_id[b["class_name"]], "class_name": b["class_name"],
                    "confidence": round(b["confidence"], 4), "bbox_xyxy": xyxy,
                })
                n_by_class[b["class_name"]] += 1
        counts.append({"image_id": image_id[name], "image_name": name, "counts": n_by_class,
                       "total": sum(n_by_class.values())})

    submission = {
        "meta": {
            "team_repo": "https://github.com/killk1t/fruit-detector (tag v1.0)",
            "weights_sha256": meta.get("weights_sha256"), "conf_threshold": conf,
            "imgsz": meta.get("imgsz"), "tta": meta.get("tta"), "iou_nms": meta.get("iou_nms"),
            "hardware": meta.get("hardware"), "speed_ms_per_image": meta.get("speed_ms_per_image"),
            "bbox_format": "bbox_xyxy = [x1, y1, x2, y2] in pixels of the original image",
            "class_ids": class_id, "n_images": len(preds), "n_boxes": len(rows),
        },
        "predictions": rows,
        "counts_per_image": counts,
    }
    (out / "organizers_submission.json").write_text(json.dumps(submission, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "organizers_coco_results.json").write_text(json.dumps(coco_results), encoding="utf-8")
    print(f"organizers_submission.json: {len(rows)} boxes at conf >= {conf} on {len(preds)} images")
    print(f"organizers_coco_results.json: {len(coco_results)} boxes (all, for mAP)")

    mpath = Path(args.metrics)
    if not mpath.exists():
        print(f"No {mpath}: run scripts/evaluate.py first if you want the chart")
        return
    chart(json.loads(mpath.read_text(encoding="utf-8")), out / "organizers_metrics.png")
    print("organizers_metrics.png written")


def chart(m: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = list(m["per_class"])
    series = [("Precision", "#257de0", lambda c: m["per_class"][c]["precision"]),
              ("Recall", "#f47230", lambda c: m["per_class"][c]["recall"]),
              ("F1", "#00b894", lambda c: m["per_class"][c]["f1"]),
              ("AP50", "#f2a600", lambda c: m["map"]["AP50_by_class"][c])]
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=150)
    width = 0.19
    for i, (label, color, get) in enumerate(series):
        xs = [k + (i - 1.5) * (width + 0.01) for k in range(len(classes))]
        ax.bar(xs, [get(c) for c in classes], width=width, color=color, label=label, zorder=2)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([f"{c}\n({m['n_objects_by_class'][c]} objects)" for c in classes], color=ink)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=grid, zorder=0)
    ax.tick_params(colors=ink2, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(ink2)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.10), labelcolor=ink)
    head = (f"mAP50 {m['map']['mAP50']:.3f}    mAP50:95 {m['map']['mAP50_95']:.3f}    "
            f"macro F1 {m['macro_f1']:.3f}    count MAE {m['counting']['mae']:.3f}")
    fig.suptitle("FruitScan on the organizers' test set", x=0.06, ha="left", fontsize=14, color=ink, y=0.985)
    fig.text(0.06, 0.915, head + f"\n{m['n_images']} images, IoU {m['iou_threshold']:.2f}, "
             f"confidence threshold {m['conf_threshold']:.2f} (fixed before the test)",
             ha="left", va="top", fontsize=10, color=ink2)
    rows = [[f"{s[2](c):.3f}" for c in classes] for s in series]
    tbl = ax.table(cellText=rows, rowLabels=[s[0] for s in series], colLabels=classes,
                   loc="bottom", bbox=[0.0, -0.42, 1.0, 0.26], cellLoc="center")
    tbl.set_fontsize(9)
    for cell in tbl.get_celld().values():
        cell.set_edgecolor(grid)
        cell.get_text().set_color(ink)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.78, bottom=0.29)
    fig.savefig(path, facecolor="white")


if __name__ == "__main__":
    main()
