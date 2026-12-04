import math

import pytest

from fruitscan.boxes import Box
from fruitscan.metrics import (
    average_precision, best_threshold, count_errors, detection_stats, full_report, iou, macro_f1,
    map_scores, match_class, sweep_thresholds,
)


def B(c, x1, y1, x2, y2, conf=1.0):
    return Box(c, x1, y1, x2, y2, confidence=conf)


def test_iou_basic():
    a = B("apple", 0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, B("apple", 20, 20, 30, 30)) == 0.0
    # пересечение 5x10=50, объединение 100+100-50=150
    assert iou(a, B("apple", 5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_duplicate_box_is_false_positive():
    gt = [B("apple", 0, 0, 10, 10)]
    preds = [B("apple", 0, 0, 10, 10, 0.9), B("apple", 1, 0, 10, 10, 0.8)]
    m = match_class(preds, gt, 0.5)
    assert m == [(0.9, True), (0.8, False)]  # одну эталонную рамку можно засчитать только один раз


def test_lecture_example_70_20_30():
    """Пример из лекции: 100 объектов, 90 предсказаний, 70 совпадений -> P≈0.78, R=0.70, F1≈0.74."""
    gt, pred = {}, {}
    for i in range(100):
        gt[f"{i}.jpg"] = [B("apple", 0, 0, 10, 10)]
        pred[f"{i}.jpg"] = [B("apple", 0, 0, 10, 10, 0.9)] if i < 70 else []
    for i in range(20):  # 20 лишних рамок на фоне
        pred[f"{i}.jpg"].append(B("apple", 50, 50, 60, 60, 0.8))
    st = detection_stats(gt, pred, conf_thr=0.5)["apple"]
    assert (st.tp, st.fp, st.fn) == (70, 20, 30)
    assert st.precision == pytest.approx(70 / 90)
    assert st.recall == pytest.approx(0.70)
    assert st.f1 == pytest.approx(140 / 190)


def test_wrong_class_gives_fp_and_fn():
    gt = {"a.jpg": [B("orange", 0, 0, 10, 10)]}
    pred = {"a.jpg": [B("apple", 0, 0, 10, 10, 0.9)]}
    st = detection_stats(gt, pred, 0.5)
    assert (st["apple"].tp, st["apple"].fp) == (0, 1)
    assert (st["orange"].tp, st["orange"].fn) == (0, 1)


def test_threshold_filters_predictions():
    gt = {"a.jpg": [B("pear", 0, 0, 10, 10)]}
    pred = {"a.jpg": [B("pear", 0, 0, 10, 10, 0.3)]}
    assert detection_stats(gt, pred, 0.25)["pear"].tp == 1
    assert detection_stats(gt, pred, 0.5)["pear"].fn == 1


def test_perfect_predictions_give_ones():
    gt = {"a.jpg": [B(c, i * 20, 0, i * 20 + 10, 10) for i, c in enumerate(["apple", "banana", "pear", "orange"])],
          "empty.jpg": []}
    pred = {k: [B(b.class_name, b.x1, b.y1, b.x2, b.y2, 0.95) for b in v] for k, v in gt.items()}
    r = full_report(gt, pred, conf_thr=0.5)
    assert r.macro_f1 == pytest.approx(1.0)
    assert r.map["mAP50"] == pytest.approx(1.0)
    assert r.map["mAP50_95"] == pytest.approx(1.0)
    assert r.counting["mae"] == 0.0
    assert r.n_empty_images == 1


def test_average_precision_edge_cases():
    assert average_precision([], 5) == 0.0
    assert math.isnan(average_precision([(0.9, True)], 0))
    assert average_precision([(0.9, True), (0.8, True)], 2) == pytest.approx(1.0)
    # одна находка из двух объектов: точность 1 до recall 0.5, дальше 0 -> AP ≈ 0.5
    assert average_precision([(0.9, True)], 2) == pytest.approx(51 / 101)


def test_map_lower_for_shifted_box():
    gt = {"a.jpg": [B("banana", 0, 0, 100, 100)]}
    pred = {"a.jpg": [B("banana", 0, 0, 100, 80, 0.9)]}  # IoU = 0.8
    m = map_scores(gt, pred)
    assert m["AP50_by_class"]["banana"] == pytest.approx(1.0)
    assert m["AP50_95_by_class"]["banana"] == pytest.approx(0.7)  # засчитано при порогах 0.50..0.80 -> 7 из 10


def test_count_errors():
    gt = {"a.jpg": [B("apple", 0, 0, 1, 1), B("apple", 2, 2, 3, 3)], "b.jpg": []}
    pred = {"a.jpg": [B("apple", 0, 0, 1, 1, 0.9)], "b.jpg": [B("orange", 0, 0, 1, 1, 0.9)]}
    ce = count_errors(gt, pred, 0.5)
    assert ce["mae_by_class"]["apple"] == pytest.approx(0.5)   # |1-2| и |0-0|
    assert ce["mae_by_class"]["orange"] == pytest.approx(0.5)  # |0-0| и |1-0|
    assert ce["mae"] == pytest.approx(2 / 8)                   # 2 ошибки на 2 картинки x 4 класса
    assert ce["mae_total"] == pytest.approx(1.0)


def test_sweep_picks_threshold_that_drops_false_positives():
    gt = {"a.jpg": [B("apple", 0, 0, 10, 10)]}
    pred = {"a.jpg": [B("apple", 0, 0, 10, 10, 0.9), B("apple", 50, 50, 60, 60, 0.2)]}
    rows = sweep_thresholds(gt, pred)
    t = best_threshold(rows)
    assert 0.2 < t <= 0.9
    st = detection_stats(gt, pred, t)
    assert macro_f1(st) == pytest.approx(0.25)  # apple F1 = 1, остальные классы без объектов -> 0
