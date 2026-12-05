"""Видео: трекер, подсчёт без повторов, выбор кадров, чтение настоящего видеофайла (OpenCV) с детектором-подменой."""

import pytest

from fruitscan.boxes import Box
from fruitscan.video import (IoUTracker, analyze_video, counted_tracks, dedupe, frame_image, iou, sample_indices,
                             unique_counts)


def box(cls, x, y, w=50, h=50, conf=0.9):
    return Box(cls, x, y, x + w, y + h, conf)


def test_iou_basic():
    assert iou(box("apple", 0, 0), box("apple", 0, 0)) == pytest.approx(1.0)
    assert iou(box("apple", 0, 0), box("apple", 100, 100)) == 0.0
    assert iou(box("apple", 0, 0, 10, 10), box("apple", 5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_moving_fruit_is_one_track():
    tr = IoUTracker()
    for f in range(20):  # камера ведёт: рамка сдвигается на 15 px за кадр
        tr.update(f, [box("pear", 10 + 15 * f, 40)])
    assert len(tr.tracks) == 1
    assert unique_counts(tr.tracks, conf=0.55, min_hits=3)["pear"] == 1


def test_accelerating_pan_kept_by_velocity_prediction():
    xs = [0, 20, 60, 100, 140, 180, 220]  # камера разгоняется: 20, потом 40 px за кадр при рамке 50 px
    tr = IoUTracker()
    for f, x in enumerate(xs):
        tr.update(f, [box("apple", x, 0)])
    assert len(tr.tracks) == 1  # без сдвига по скорости IoU соседних рамок 0.11 < 0.3 — трек рвался бы
    no_velocity = IoUTracker()
    for f, x in enumerate(xs):
        no_velocity.tracks and setattr(no_velocity.tracks[-1], "vx", 0.0)
        no_velocity.update(f, [box("apple", x, 0)])
    assert len(no_velocity.tracks) > 1


def test_two_fruits_two_tracks_and_counts_by_class():
    tr = IoUTracker()
    for f in range(5):
        tr.update(f, [box("apple", 0, 0), box("banana", 300, 0)])
    assert unique_counts(tr.tracks, 0.55, 3) == {"apple": 1, "banana": 1, "pear": 0, "orange": 0}


def test_short_gap_keeps_track_long_gap_starts_new():
    tr = IoUTracker(max_age=5)
    for f in [0, 1, 2, 5, 6]:  # пропал на 2 кадра (заслонили) — тот же фрукт
        tr.update(f, [box("orange", 100, 100)])
    assert len(tr.tracks) == 1
    tr.update(20, [box("orange", 100, 100)])  # вернулся через 14 кадров — новый трек (ограничение)
    assert len(tr.tracks) == 2


def test_flicker_and_low_confidence_not_counted():
    tr = IoUTracker()
    tr.update(0, [box("apple", 0, 0), box("pear", 300, 300)])  # груша мелькнула в одном кадре
    for f in range(1, 6):
        tr.update(f, [box("apple", 0, 0, conf=0.5)])  # яблоко видно долго, но уверенность всегда < 0.55
    tr.update(6, [box("banana", 600, 0, conf=0.4)] * 1)
    assert unique_counts(tr.tracks, conf=0.95, min_hits=3)["apple"] == 0
    counts = unique_counts(tr.tracks, conf=0.55, min_hits=3)
    assert counts["pear"] == 0  # 1 кадр < min_hits
    assert counts["apple"] == 1  # max_conf 0.9 на первом кадре
    assert counts["banana"] == 0


def test_class_flicker_resolved_by_votes():
    tr = IoUTracker()
    for f, cls in enumerate(["pear", "pear", "apple", "pear", "pear"]):
        tr.update(f, [box(cls, 0, 0)])
    (t,) = counted_tracks(tr.tracks, 0.55, 3)
    assert t.class_name == "pear"


def test_dedupe_keeps_more_confident_of_overlapping_boxes():
    boxes = [box("banana", 0, 0, conf=0.44), box("orange", 2, 1, conf=0.6), box("apple", 200, 0, conf=0.3)]
    kept = dedupe(boxes)
    assert [(b.class_name, b.confidence) for b in kept] == [("orange", 0.6), ("apple", 0.3)]


def test_sample_indices():
    assert sample_indices(300, 30.0, target_fps=8) == list(range(0, 300, 4))
    assert len(sample_indices(3000, 30.0, target_fps=8, max_frames=120)) <= 120
    assert sample_indices(0, 30.0) == []
    assert sample_indices(10, 0.0, target_fps=8) == list(range(0, 10, 4))  # fps неизвестен — считаем 30


class MovingFakeDetector:
    """Видит один «апельсин» там, где на кадре нарисован белый квадрат (ищет его по яркости)."""

    def __init__(self):
        self.calls = 0

    def predict(self, image, conf):
        import numpy as np

        self.calls += 1
        a = np.asarray(image.convert("L"))
        ys, xs = np.nonzero(a > 200)
        if len(xs) == 0:
            return []
        return [Box("orange", float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), 0.8)]


def write_video(path, n=40, w=160, h=120, fps=20.0):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert out.isOpened()
    for f in range(n):
        frame = np.zeros((h, w, 3), np.uint8)
        x = 10 + 2 * f  # белый квадрат медленно едет вправо
        frame[40:80, x:x + 40] = 255
        out.write(frame)
    out.release()


def test_analyze_video_counts_each_fruit_once(tmp_path):
    path = tmp_path / "clip.avi"
    write_video(path)
    det = MovingFakeDetector()
    res = analyze_video(path, det, conf=0.55, target_fps=10)
    assert res.n_frames == 40
    assert len(res.frames) == det.calls == 20  # каждый второй кадр
    assert res.counts == {"apple": 0, "banana": 0, "pear": 0, "orange": 1}  # 20 кадров, но один апельсин
    assert all(len(f.boxes) == 1 for f in res.frames)
    best = res.frames[res.best_frame()]
    assert best.index == 0 and best.time_s == 0.0
    assert res.summary()["unique_counts"]["orange"] == 1
    img = frame_image(path, res.frames[5].index)
    assert img.size == (160, 120)


def test_analyze_video_rejects_non_video(tmp_path):
    bad = tmp_path / "not_video.mp4"
    bad.write_bytes(b"definitely not a video")
    pytest.importorskip("cv2")
    with pytest.raises(ValueError):
        analyze_video(bad, MovingFakeDetector(), conf=0.55)
