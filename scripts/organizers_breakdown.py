"""Разбор результата на наборе организаторов: по источникам кадров и по искажениям, плюс причины ошибок.

Ничего не подбирает и не меняет: берёт сохранённые предсказания (reports/organizers_predictions.json) и рабочий
порог из них же, считает те же метрики, что scripts/evaluate.py, но по частям набора, и раскладывает ошибки по причинам.

    python scripts/organizers_breakdown.py --images to_test/images --labels to_test/labels
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fruitscan.evaluation import load_predictions  # noqa: E402
from fruitscan.metrics import full_report  # noqa: E402
from fruitscan.yolo_io import load_ground_truth  # noqa: E402

def source(name: str) -> str:
    base = name.split("_", 2)[2] if name.startswith("aug_") else name
    if base.startswith("dfv16_"):
        return "dfv16"
    if base.startswith("openimages_"):
        return "openimages"
    return "fruit_640"


def iou(a, b) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def error_causes(gt: dict, preds: dict, conf: float) -> tuple[Counter, Counter, Counter]:
    """Ложные находки и пропуски на рабочем пороге, по причинам (сопоставление как в метриках, IoU 0,5),
    и число ложных находок по источникам кадров."""
    fp, fn, fp_src = Counter(), Counter(), Counter()
    for k, g in gt.items():
        pr = sorted((b for b in preds.get(k, []) if b.confidence >= conf), key=lambda b: -b.confidence)
        used = set()
        for b in pr:
            best, bj = 0.0, None
            for j, t in enumerate(g):
                if t.class_name == b.class_name and j not in used and (v := iou(b, t)) > best:
                    best, bj = v, j
            if best >= 0.5:
                used.add(bj)
                continue
            fp_src[source(Path(k).name)] += 1
            o_iou, o_cls = max(((iou(b, t), t.class_name) for t in g), default=(0.0, None))
            if o_iou >= 0.5 and o_cls != b.class_name:
                fp[(b.class_name, f"на самом деле {o_cls}")] += 1
            elif o_iou >= 0.5:
                fp[(b.class_name, "вторая рамка на том же фрукте")] += 1
            elif o_iou >= 0.1:
                fp[(b.class_name, "рамка неточная или на части фрукта (IoU 0,1–0,5)")] += 1
            else:
                fp[(b.class_name, "там нет фрукта из списка")] += 1
        for j, t in enumerate(g):
            if j in used:
                continue
            o_iou, o_cls = max(((iou(b, t), b.class_name) for b in pr), default=(0.0, None))
            if o_iou >= 0.5 and o_cls != t.class_name:
                fn[(t.class_name, f"назван {o_cls}")] += 1
            elif o_iou >= 0.1:
                fn[(t.class_name, "рамка неточная (IoU 0,1–0,5)")] += 1
            elif any(b.class_name == t.class_name and b.confidence < conf and iou(b, t) >= 0.5 for b in preds.get(k, [])):
                fn[(t.class_name, "найден, но уверенность ниже порога")] += 1
            else:
                fn[(t.class_name, "не найден совсем")] += 1
    return fp, fn, fp_src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", default="reports/organizers_predictions.json")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--name", default="organizers")
    args = ap.parse_args()

    gt = load_ground_truth(args.images, args.labels)
    preds, meta = load_predictions(args.preds)
    conf = meta["conf_threshold"]

    subsets = {
        "весь набор": lambda n: True,
        "исходные кадры (без aug_)": lambda n: not n.startswith("aug_"),
        "искажённые копии (aug_*)": lambda n: n.startswith("aug_"),
    }
    for kind in ("noise", "rotation", "lowlight", "spots"):
        subsets[f"aug_{kind}"] = (lambda k: lambda n: n.startswith(f"aug_{k}_"))(kind)
    subsets["источник dfv16 (фото телефоном, с овощами-обманками)"] = lambda n: source(n) == "dfv16"
    subsets["источник Open Images"] = lambda n: source(n) == "openimages"
    subsets["источник apple_/banana_/pear_/orange_ (640×640)"] = lambda n: source(n) == "fruit_640"

    rows, out_json = [], {}
    for title, f in subsets.items():
        keys = [k for k in gt if f(Path(k).name)]
        r = full_report({k: gt[k] for k in keys}, {k: preds.get(k, []) for k in keys}, conf_thr=conf, iou_thr=0.5)
        rows.append(f"| {title} | {len(keys)} | {sum(r.n_objects_by_class.values())} | {r.map['mAP50']:.3f} | "
                    f"{r.map['mAP50_95']:.3f} | {r.macro_f1:.3f} | {r.counting['mae']:.3f} |")
        out_json[title] = {"n_images": len(keys), **r.to_dict()}

    fp, fn, fp_src = error_causes(gt, preds, conf)

    md = [f"### Разбор результата на наборе организаторов ({args.name})", "",
          f"Предсказания: `{args.preds}`, веса {meta.get('weights_sha256', '?')[:16]}, порог {conf:.2f}, IoU 0,50, "
          f"устройство: {meta.get('hardware', '?')}. Ничего не подбиралось: порог и веса — из сданной версии v1.0.", "",
          "| Часть набора | Изобр. | Объектов | mAP50 | mAP50:95 | Macro F1 | MAE подсчёта |",
          "|---|---|---|---|---|---|---|", *rows, "",
          f"**Ложные находки на пороге {conf:.2f}, по причинам** (всего {sum(fp.values())}; по источникам: "
          + ", ".join(f"{k} — {v}" for k, v in fp_src.most_common()) + "):", "",
          "| Найдено как | Причина | Число |", "|---|---|---|",
          *[f"| {c} | {why} | {n} |" for (c, why), n in sorted(fp.items(), key=lambda x: (x[0][0], -x[1]))], "",
          f"**Пропуски на пороге {conf:.2f}, по причинам** (всего {sum(fn.values())}):", "",
          "| Класс | Причина | Число |", "|---|---|---|",
          *[f"| {c} | {why} | {n} |" for (c, why), n in sorted(fn.items(), key=lambda x: (x[0][0], -x[1]))], ""]
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / f"{args.name}_breakdown.md").write_text("\n".join(md), encoding="utf-8")
    (out / f"{args.name}_breakdown.json").write_text(json.dumps(
        {"subsets": out_json,
         "false_positives": [{"class": c, "cause": w, "n": n} for (c, w), n in fp.items()],
         "misses": [{"class": c, "cause": w, "n": n} for (c, w), n in fn.items()]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
