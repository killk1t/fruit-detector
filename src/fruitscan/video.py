"""Видео: находим фрукты в кадрах ролика и считаем каждый физический фрукт один раз.

Условия хакатона (необязательное расширение): «при работе с видео сохраняется выбранная сцена, а повторные кадры не
считаются новыми физическими предметами». Поэтому:

1. Из ролика берём кадры примерно 8 раз в секунду (не больше `max_frames`) и на каждом запускаем ту же модель, что и для
   фото (`Detector.predict`, те же веса, TTA и порог).
2. Если на одном фрукте две рамки разных классов, оставляем более уверенную. Простой трекер связывает рамки соседних кадров в «треки»: рамка продолжает трек, если сильно перекрывается с его
   рамкой на прошлом кадре, сдвинутой по скорости трека (IoU ≥ `iou_match`). Трек живёт, пока его не теряют дольше
   `max_age` кадров подряд. Своя реализация вместо трекеров Ultralytics: тем при первом запуске нужен пакет `lap`,
   который Ultralytics доустанавливает из интернета.
3. Фрукт засчитывается один раз, если его трек виден хотя бы в `min_hits` кадрах и хотя бы раз уверенность была не ниже
   рабочего порога. Класс трека — тот, за который больше всего «голосов» (сумма уверенностей по кадрам).
4. Пользователь выбирает кадр (по умолчанию — где засчитанных фруктов больше всего); дальше он обрабатывается как
   обычное фото и сохраняется в историю — это и есть «выбранная сцена».

Ограничения: фрукт, который ушёл из кадра и вернулся, или долго был закрыт, получит новый трек и будет посчитан ещё раз;
при очень быстрых движениях камеры трек может порваться. Модель обучена на фото, а не на смазанных кадрах видео.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image

from fruitscan.boxes import Box
from fruitscan.classes import CLASS_NAMES

VIDEO_TYPES = ["mp4", "mov", "m4v", "avi"]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: Box                       # последняя найденная рамка
    last_frame: int                # номер (по порядку обработанных кадров), где трек видели последний раз
    hits: int = 1
    max_conf: float = 0.0
    votes: dict = field(default_factory=lambda: defaultdict(float))
    vx: float = 0.0                # скорость центра, пикселей за обработанный кадр
    vy: float = 0.0

    @property
    def class_name(self) -> str:
        return max(self.votes, key=lambda c: (self.votes[c], -CLASS_NAMES.index(c)))

    def predicted(self, frame: int) -> Box:
        """Рамка, сдвинутая туда, где трек ожидается на кадре `frame` (постоянная скорость)."""
        dt = frame - self.last_frame
        dx, dy = self.vx * dt, self.vy * dt
        b = self.box
        return Box(b.class_name, b.x1 + dx, b.y1 + dy, b.x2 + dx, b.y2 + dy, b.confidence)

    def add(self, box: Box, frame: int) -> None:
        dt = max(1, frame - self.last_frame)
        cx0, cy0 = (self.box.x1 + self.box.x2) / 2, (self.box.y1 + self.box.y2) / 2
        cx1, cy1 = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
        self.vx, self.vy = (cx1 - cx0) / dt, (cy1 - cy0) / dt
        self.box, self.last_frame = box, frame
        self.hits += 1
        self.max_conf = max(self.max_conf, box.confidence)
        self.votes[box.class_name] += box.confidence


class IoUTracker:
    """Жадное сопоставление рамок кадра с живыми треками по IoU (без учёта класса: класс у одного фрукта может
    «мигать» между кадрами, его решает голосование)."""

    def __init__(self, iou_match: float = 0.3, max_age: int = 5):
        self.iou_match = iou_match
        self.max_age = max_age
        self.tracks: list[Track] = []   # все треки, включая завершённые
        self._next_id = 1

    def update(self, frame: int, boxes: list[Box]) -> list[int]:
        """Добавляет рамки кадра `frame`; возвращает id трека для каждой рамки (в том же порядке)."""
        alive = [t for t in self.tracks if frame - t.last_frame <= self.max_age]
        pairs = []
        for ti, t in enumerate(alive):
            p = t.predicted(frame)
            for bi, b in enumerate(boxes):
                v = max(iou(p, b), iou(t.box, b))
                if v >= self.iou_match:
                    pairs.append((v, ti, bi))
        pairs.sort(reverse=True)
        ids: list[int | None] = [None] * len(boxes)
        used_t: set[int] = set()
        for _, ti, bi in pairs:
            if ti in used_t or ids[bi] is not None:
                continue
            alive[ti].add(boxes[bi], frame)
            used_t.add(ti)
            ids[bi] = alive[ti].id
        for bi, b in enumerate(boxes):
            if ids[bi] is None:
                t = Track(self._next_id, b, frame, max_conf=b.confidence)
                t.votes[b.class_name] += b.confidence
                self.tracks.append(t)
                ids[bi] = t.id
                self._next_id += 1
        return ids  # type: ignore[return-value]


def dedupe(boxes: list[Box], iou_same: float = 0.7) -> list[Box]:
    """Модель иногда кладёт на один фрукт две рамки разных классов (NMS у Ultralytics — по каждому классу отдельно).
    Для подсчёта физических фруктов оставляем из таких пар более уверенную рамку."""
    kept: list[Box] = []
    for b in sorted(boxes, key=lambda b: -b.confidence):
        if all(iou(b, k) < iou_same for k in kept):
            kept.append(b)
    return kept


def counted_tracks(tracks: list[Track], conf: float, min_hits: int) -> list[Track]:
    """Треки, которые считаем настоящими физическими фруктами."""
    return [t for t in tracks if t.hits >= min_hits and t.max_conf >= conf]


def unique_counts(tracks: list[Track], conf: float, min_hits: int) -> dict[str, int]:
    counts = {name: 0 for name in CLASS_NAMES}
    for t in counted_tracks(tracks, conf, min_hits):
        counts[t.class_name] += 1
    return counts


def sample_indices(n_frames: int, fps: float, target_fps: float = 8.0, max_frames: int = 120) -> list[int]:
    """Номера кадров ролика, которые обрабатываем: равномерно ~target_fps в секунду, не больше max_frames."""
    if n_frames <= 0:
        return []
    fps = fps if fps and fps > 0 else 30.0
    step = max(1, round(fps / target_fps))
    idx = list(range(0, n_frames, step))
    if len(idx) > max_frames:
        step = math.ceil(n_frames / max_frames)
        idx = list(range(0, n_frames, step))
    return idx


def video_info(path: str | Path) -> tuple[int, float]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    return n, fps


def read_frames(path: str | Path, indices: list[int]) -> Iterator[tuple[int, Image.Image]]:
    """Кадры с нужными номерами как RGB-картинки PIL (поворот из метаданных телефона OpenCV применяет сам)."""
    import cv2

    wanted = set(indices)
    last = max(indices) if indices else -1
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео {path}")
    i = 0
    try:
        while i <= last:
            ok = cap.grab()
            if not ok:
                break
            if i in wanted:
                ok, frame = cap.retrieve()
                if ok:
                    yield i, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            i += 1
    finally:
        cap.release()


@dataclass
class FrameResult:
    index: int                 # номер кадра в ролике
    time_s: float              # время от начала ролика, с
    boxes: list[Box]           # рамки не ниже рабочего порога (их показываем и сохраняем)
    track_ids: list[int]       # id трека для каждой рамки из boxes


@dataclass
class VideoResult:
    frames: list[FrameResult]
    counts: dict[str, int]     # фрукты, посчитанные по одному разу за весь ролик
    n_frames: int              # кадров в ролике
    fps: float
    conf: float
    min_hits: int
    counted_ids: set[int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def best_frame(self) -> int:
        """Позиция (в self.frames) кадра, где видно больше всего засчитанных фруктов; при равенстве — более ранний."""
        if not self.frames:
            return 0
        scores = [sum(1 for tid in f.track_ids if tid in self.counted_ids) for f in self.frames]
        return max(range(len(scores)), key=lambda i: (scores[i], -i))

    def summary(self) -> dict:
        return {"source": "video", "n_frames": self.n_frames, "fps": round(self.fps, 2),
                "processed_frames": len(self.frames), "conf": self.conf, "min_hits": self.min_hits,
                "unique_counts": dict(self.counts)}


def analyze_video(path: str | Path, detector, conf: float, *, target_fps: float = 8.0, max_frames: int = 120,
                  min_hits: int = 3, track_conf: float = 0.25, iou_match: float = 0.3, max_age: int = 5,
                  progress: Callable[[int, int], None] | None = None) -> VideoResult:
    """Весь ролик: детекция на выбранных кадрах, треки, подсчёт без повторов.

    Модель запускаем с порогом min(track_conf, conf), чтобы трек не рвался на кадре, где уверенность чуть ниже рабочего
    порога; засчитываем и показываем только то, что хотя бы раз достигло рабочего порога `conf`."""
    n, fps = video_info(path)
    indices = sample_indices(n, fps, target_fps, max_frames)
    hits_needed = max(1, min(min_hits, len(indices)))
    tracker = IoUTracker(iou_match=iou_match, max_age=max_age)
    det_conf = min(track_conf, conf)
    raw: list[tuple[int, list[Box], list[int]]] = []
    for k, (i, image) in enumerate(read_frames(path, indices)):
        boxes = dedupe(detector.predict(image, det_conf))
        ids = tracker.update(k, boxes)
        raw.append((i, boxes, ids))
        if progress:
            progress(k + 1, len(indices))
    counted = {t.id for t in counted_tracks(tracker.tracks, conf, hits_needed)}
    frames = []
    for i, boxes, ids in raw:
        keep = [(b, t) for b, t in zip(boxes, ids) if b.confidence >= conf]
        frames.append(FrameResult(i, i / fps if fps else 0.0, [b for b, _ in keep], [t for _, t in keep]))
    return VideoResult(frames, unique_counts(tracker.tracks, conf, hits_needed), n, fps, conf, hits_needed, counted)


def frame_image(path: str | Path, index: int) -> Image.Image:
    """Один кадр ролика по номеру (для выбранной сцены)."""
    for _, image in read_frames(path, [index]):
        return image
    raise ValueError(f"В видео нет кадра {index}")
