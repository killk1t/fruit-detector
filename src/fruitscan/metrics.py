"""Метрики из ТЗ, без зависимостей от Ultralytics, чтобы одинаково считать на своей val и на наборе организаторов.

Обозначения:
  gt   — эталон:      {имя_картинки: [Box, ...]}
  pred — предсказания: {имя_картинки: [Box, ...]} (с полем confidence)

Сопоставление (как в COCO): внутри одной картинки и одного класса предсказания идут
по убыванию уверенности; каждое забирает ещё не занятую эталонную рамку того же класса
с наибольшим IoU. Если IoU >= порога, это TP, иначе FP. Незанятые эталонные рамки — FN.
Ошибка класса даёт FP для предсказанного класса и FN для настоящего — как в лекции.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from fruitscan.boxes import Box, count_by_class, filter_by_conf
from fruitscan.classes import CLASS_NAMES

IOU_THRESHOLDS_50_95 = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def match_class(preds: list[Box], gts: list[Box], iou_thr: float) -> list[tuple[float, bool]]:
    """Сопоставление в пределах одной картинки и одного класса.
    Возвращает [(уверенность, это_TP), ...] по убыванию уверенности."""
    preds = sorted(preds, key=lambda b: -b.confidence)
    taken = [False] * len(gts)
    out = []
    for p in preds:
        best_j, best_iou = -1, iou_thr
        for j, g in enumerate(gts):
            if taken[j]:
                continue
            v = iou(p, g)
            if v >= best_iou:
                best_j, best_iou = j, v
        if best_j >= 0:
            taken[best_j] = True
            out.append((p.confidence, True))
        else:
            out.append((p.confidence, False))
    return out


def _by_class(boxes: list[Box], name: str) -> list[Box]:
    return [b for b in boxes if b.class_name == name]


# ---------------- рабочая точка: P / R / F1 ----------------
@dataclass
class ClassStats:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        # Если модель ничего не выдала, precision не определён; считаем 0 и не называем это «идеалом».
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 0.0


def detection_stats(gt: dict, pred: dict, conf_thr: float, iou_thr: float = 0.5) -> dict[str, ClassStats]:
    stats = {c: ClassStats() for c in CLASS_NAMES}
    for img, gts in gt.items():
        preds = filter_by_conf(pred.get(img, []), conf_thr)
        for c in CLASS_NAMES:
            g = _by_class(gts, c)
            m = match_class(_by_class(preds, c), g, iou_thr)
            tp = sum(1 for _, ok in m if ok)
            stats[c].tp += tp
            stats[c].fp += len(m) - tp
            stats[c].fn += len(g) - tp
    return stats


def macro_f1(stats: dict[str, ClassStats]) -> float:
    return float(np.mean([stats[c].f1 for c in CLASS_NAMES]))


# ---------------- ошибка подсчёта ----------------
def count_errors(gt: dict, pred: dict, conf_thr: float) -> dict:
    """MAE подсчёта при рабочем пороге.
    mae          — среднее |найдено - есть| по всем парам (картинка, класс) — основная цифра;
    mae_by_class — то же отдельно для каждого класса;
    mae_total    — среднее |всего найдено - всего есть| по картинкам."""
    per_class = {c: [] for c in CLASS_NAMES}
    totals = []
    for img, gts in gt.items():
        pc = count_by_class(filter_by_conf(pred.get(img, []), conf_thr))
        gc = count_by_class(gts)
        for c in CLASS_NAMES:
            per_class[c].append(abs(pc[c] - gc[c]))
        totals.append(abs(sum(pc.values()) - sum(gc.values())))
    all_err = [e for c in CLASS_NAMES for e in per_class[c]]
    return {
        "mae": float(np.mean(all_err)) if all_err else 0.0,
        "mae_by_class": {c: float(np.mean(v)) if v else 0.0 for c, v in per_class.items()},
        "mae_total": float(np.mean(totals)) if totals else 0.0,
    }


# ---------------- AP / mAP ----------------
def average_precision(matches: list[tuple[float, bool]], n_gt: int) -> float:
    """AP одного класса: площадь под кривой Precision–Recall, интерполяция по 101 точке (как в COCO)."""
    if n_gt == 0:
        return float("nan")
    if not matches:
        return 0.0
    scores = np.array([s for s, _ in matches])
    tps = np.array([ok for _, ok in matches], dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    tp_cum = np.cumsum(tps[order])
    fp_cum = np.cumsum(1 - tps[order])
    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)
    for i in range(len(precision) - 2, -1, -1):  # огибающая: точность не растёт с ростом recall
        precision[i] = max(precision[i], precision[i + 1])
    rec_points = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rec_points, side="left")
    q = np.array([precision[i] if i < len(precision) else 0.0 for i in idx])
    return float(q.mean())


def ap_per_class(gt: dict, pred: dict, iou_thr: float) -> dict[str, float]:
    res = {}
    for c in CLASS_NAMES:
        matches, n_gt = [], 0
        for img, gts in gt.items():
            g = _by_class(gts, c)
            n_gt += len(g)
            matches += match_class(_by_class(pred.get(img, []), c), g, iou_thr)
        res[c] = average_precision(matches, n_gt)
    return res


def _nanmean(values) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def map_scores(gt: dict, pred: dict) -> dict:
    """mAP50 и mAP50:95. Предсказания нужны со всеми уверенностями (модель запускают с conf≈0.001)."""
    per_thr = {t: ap_per_class(gt, pred, t) for t in IOU_THRESHOLDS_50_95}
    ap50 = per_thr[0.5]
    ap50_95 = {c: _nanmean(per_thr[t][c] for t in IOU_THRESHOLDS_50_95) for c in CLASS_NAMES}
    return {
        "mAP50": _nanmean(ap50.values()),
        "mAP50_95": _nanmean(ap50_95.values()),
        "AP50_by_class": ap50,
        "AP50_95_by_class": ap50_95,
    }


# ---------------- подбор порога и полный отчёт ----------------
def sweep_thresholds(gt: dict, pred: dict, thresholds=None, iou_thr: float = 0.5) -> list[dict]:
    """Macro F1 для каждого порога уверенности. Делать ТОЛЬКО на своей val, не на test/наборе организаторов."""
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)]
    rows = []
    for t in thresholds:
        st = detection_stats(gt, pred, t, iou_thr)
        rows.append({"conf": float(t), "macro_f1": macro_f1(st),
                     "f1_by_class": {c: st[c].f1 for c in CLASS_NAMES}})
    return rows


def best_threshold(rows: list[dict]) -> float:
    """Порог с максимальным Macro F1; при равенстве — более высокий (меньше ложных срабатываний)."""
    best = max(rows, key=lambda r: (round(r["macro_f1"], 6), r["conf"]))
    return best["conf"]


@dataclass
class Report:
    n_images: int
    n_empty_images: int
    n_objects_by_class: dict
    conf_threshold: float
    iou_threshold: float
    map: dict
    per_class: dict
    macro_f1: float
    counting: dict
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def full_report(gt: dict, pred: dict, conf_thr: float, iou_thr: float = 0.5) -> Report:
    st = detection_stats(gt, pred, conf_thr, iou_thr)
    n_obj = {c: sum(len(_by_class(g, c)) for g in gt.values()) for c in CLASS_NAMES}
    return Report(
        n_images=len(gt),
        n_empty_images=sum(1 for g in gt.values() if not g),
        n_objects_by_class=n_obj,
        conf_threshold=conf_thr,
        iou_threshold=iou_thr,
        map=map_scores(gt, pred),
        per_class={c: {"tp": st[c].tp, "fp": st[c].fp, "fn": st[c].fn,
                       "precision": st[c].precision, "recall": st[c].recall, "f1": st[c].f1}
                   for c in CLASS_NAMES},
        macro_f1=macro_f1(st),
        counting=count_errors(gt, pred, conf_thr),
    )


def report_to_markdown(r: Report, title: str = "") -> str:
    lines = []
    if title:
        lines += [f"### {title}", ""]
    objs = ", ".join(f"{c}: {r.n_objects_by_class[c]}" for c in CLASS_NAMES)
    lines += [
        f"Изображений: {r.n_images} (без целевых объектов: {r.n_empty_images}); объектов — {objs}.",
        f"Рабочая точка: IoU = {r.iou_threshold:.2f}, порог уверенности = {r.conf_threshold:.2f}.",
        "",
        f"| mAP50 | mAP50:95 | Macro F1 | MAE подсчёта |",
        f"|---|---|---|---|",
        f"| {r.map['mAP50']:.3f} | {r.map['mAP50_95']:.3f} | {r.macro_f1:.3f} | {r.counting['mae']:.3f} |",
        "",
        "| Класс | TP | FP | FN | Precision | Recall | F1 | AP50 | MAE подсчёта |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in CLASS_NAMES:
        p = r.per_class[c]
        lines.append(
            f"| {c} | {p['tp']} | {p['fp']} | {p['fn']} | {p['precision']:.3f} | {p['recall']:.3f} | "
            f"{p['f1']:.3f} | {r.map['AP50_by_class'][c]:.3f} | {r.counting['mae_by_class'][c]:.3f} |"
        )
    if r.extra:
        lines += [""] + [f"- {k}: {v}" for k, v in r.extra.items()]
    return "\n".join(lines) + "\n"
