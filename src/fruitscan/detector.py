"""Обёртка над Ultralytics YOLO: картинка -> список Box.

Детекция выполняется локально (ТЗ запрещает внешние закрытые сервисы).

Для приложения есть load_detector(cfg): пока своих весов нет, оно подставляет стандартную COCO-модель
(находит только apple/banana/orange) или офлайн-заглушку с ненастоящими рамками, чтобы интерфейс, базу
и экспорт можно было разрабатывать и показывать без обученной модели.
"""

from __future__ import annotations

import hashlib
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from fruitscan.boxes import Box
from fruitscan.classes import CLASS_NAMES
from fruitscan.config import Config
from fruitscan.images import open_image


def pick_device(device: str = "auto") -> str:
    """auto -> CUDA, если есть видеокарта NVIDIA; иначе MPS на Mac с Apple Silicon; иначе CPU."""
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def hardware_info(device: str) -> str:
    """Строка с характеристиками компьютера — ТЗ требует указывать её рядом со скоростью."""
    info = f"{platform.system()} {platform.release()}, {platform.machine()}, CPU: {platform.processor() or 'n/a'}"
    try:
        import torch

        if device not in ("cpu", "mps") and torch.cuda.is_available():
            info += f", GPU: {torch.cuda.get_device_name(0)}"
        elif device == "mps":
            info += ", GPU: Apple MPS"
        info += f", torch {torch.__version__}"
    except ImportError:
        pass
    return info


def to_boxes(names: dict[int, str], xyxy: list, confs: list, cls_ids: list) -> list[Box]:
    """Сырые выходы YOLO -> Box. Классы не из нашего списка (person, cup, … у COCO-модели) отбрасываются,
    поэтому стандартные COCO-веса тоже безопасно подключать вместо своих."""
    boxes = []
    for coords, c, cls_id in zip(xyxy, confs, cls_ids):
        name = names[int(cls_id)]
        if name in CLASS_NAMES:
            boxes.append(Box(name, *map(float, coords), confidence=float(c)))
    return boxes


class Detector:
    def __init__(self, weights: str | Path, imgsz: int = 640, iou_nms: float = 0.6, device: str = "auto",
                 allow_download: bool = False, tta: bool = False, end2end: bool | None = None):
        from ultralytics import YOLO  # импорт здесь, чтобы тесты без ultralytics не падали

        self.weights = Path(weights)
        if not self.weights.exists() and not allow_download:
            raise FileNotFoundError(
                f"Нет файла весов {self.weights}. Скачайте веса по инструкции в README или обучите модель (scripts/train.py)."
            )
        # allow_download=True: имя стандартной модели (например yolo11n.pt) Ultralytics скачает сам
        self.model = YOLO(str(self.weights) if self.weights.exists() else str(weights))
        self.names: dict[int, str] = self.model.names
        self.imgsz = imgsz
        self.iou_nms = iou_nms
        self.tta = tta  # augment=True: Ultralytics also runs flipped / rescaled copies and merges the boxes
        # YOLO26 has two heads: NMS-free (default) and the classic one with NMS. TTA works only with the classic one.
        self.end2end = end2end  # None = the model's default; ignored by YOLO11
        self.device = pick_device(device)

    @classmethod
    def from_config(cls, cfg: Config) -> "Detector":
        return cls(cfg.weights, imgsz=cfg.imgsz, iou_nms=cfg.iou_nms, device=cfg.device, tta=cfg.tta,
                   end2end=cfg.end2end)

    def predict(self, image: Image.Image | str | Path, conf: float) -> list[Box]:
        # Всегда отдаём модели уже повёрнутую по EXIF картинку — так же, как её видели при разметке.
        image = image.convert("RGB") if isinstance(image, Image.Image) else open_image(image)
        result = self.model.predict(
            source=image, conf=conf, iou=self.iou_nms, imgsz=self.imgsz,
            device=self.device, augment=self.tta, verbose=False,
            **({} if self.end2end is None else {"end2end": self.end2end}),
        )[0]
        return to_boxes(self.names, result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist())

    def predict_timed(self, image, conf: float) -> tuple[list[Box], float]:
        """То же, что predict, плюс время обработки в миллисекундах."""
        t0 = time.perf_counter()
        boxes = self.predict(image, conf)
        return boxes, (time.perf_counter() - t0) * 1000


class StubDetector:
    """Офлайн-заглушка с тем же интерфейсом, что у Detector (predict / predict_timed / names / device).
    Рисует 1–3 НЕНАСТОЯЩИЕ рамки, одинаковые для одной и той же картинки. Нужна, только пока нет ни своих весов,
    ни возможности скачать стандартную модель: чтобы проверять интерфейс, сохранение, историю и экспорт."""

    def __init__(self):
        self.names = dict(enumerate(CLASS_NAMES))
        self.device = "stub"
        self.weights = Path("stub")

    def predict(self, image: Image.Image | str | Path, conf: float) -> list[Box]:
        image = image.convert("RGB") if isinstance(image, Image.Image) else open_image(image)
        w, h = image.size
        seed = int(hashlib.sha256(image.resize((16, 16)).tobytes()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        boxes = []
        for _ in range(rng.randint(1, 3)):
            bw, bh = rng.uniform(0.15, 0.3) * w, rng.uniform(0.15, 0.3) * h
            x1, y1 = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
            boxes.append(Box(rng.choice(CLASS_NAMES), x1, y1, x1 + bw, y1 + bh, confidence=round(rng.uniform(0.4, 0.95), 2)))
        return [b for b in boxes if b.confidence >= conf]

    def predict_timed(self, image, conf: float) -> tuple[list[Box], float]:
        t0 = time.perf_counter()
        boxes = self.predict(image, conf)
        return boxes, (time.perf_counter() - t0) * 1000


@dataclass
class LoadedDetector:
    detector: object          # Detector или StubDetector — интерфейс одинаковый
    mode: str                 # "trained" | "fallback" | "stub"
    message: str              # пояснение для баннера в интерфейсе ("" для своей модели)


def load_detector(cfg: Config) -> LoadedDetector:
    """Детектор для приложения: свои веса -> стандартная COCO-модель -> офлайн-заглушка."""
    if cfg.weights.exists():
        try:
            det = Detector.from_config(cfg)
        except Exception as e:  # например, не установлен ultralytics/torch
            return LoadedDetector(StubDetector(), "stub",
                                  f"ДЕМО-ЗАГЛУШКА: рамки ненастоящие (не удалось загрузить {cfg.weights.name}: "
                                  f"{type(e).__name__}). Проверьте установку зависимостей по README.")
        if set(det.names.values()) == set(CLASS_NAMES):
            return LoadedDetector(det, "trained", "")
        return LoadedDetector(det, "fallback", _FALLBACK_MSG.format(name=cfg.weights.name))
    reason = f"нет файла {cfg.weights.name}"
    if cfg.fallback_weights:
        try:
            det = Detector(cfg.fallback_weights, imgsz=cfg.imgsz, iou_nms=cfg.iou_nms, device=cfg.device,
                           allow_download=True)
            return LoadedDetector(det, "fallback", _FALLBACK_MSG.format(name=cfg.fallback_weights))
        except Exception as e:  # нет ultralytics/torch, нет интернета для скачивания и т.п.
            reason += f"; стандартную модель загрузить не удалось ({type(e).__name__})"
    return LoadedDetector(StubDetector(), "stub",
                          f"ДЕМО-ЗАГЛУШКА: рамки ненастоящие ({reason}). Подходит только для проверки интерфейса, "
                          "сохранения и экспорта.")


_FALLBACK_MSG = ("Пока используется стандартная модель {name} (COCO), а не обученная нами: она находит только яблоки, "
                 "бананы и апельсины, груши — нет. После обучения положите веса в weights/best.pt.")
