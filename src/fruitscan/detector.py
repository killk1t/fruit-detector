"""Обёртка над Ultralytics YOLO: картинка -> список Box.

Детекция выполняется локально (ТЗ запрещает внешние закрытые сервисы).
"""

from __future__ import annotations

import platform
import time
from pathlib import Path

from PIL import Image

from fruitscan.boxes import Box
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


class Detector:
    def __init__(self, weights: str | Path, imgsz: int = 640, iou_nms: float = 0.6, device: str = "auto"):
        from ultralytics import YOLO  # импорт здесь, чтобы тесты без ultralytics не падали

        self.weights = Path(weights)
        if not self.weights.exists():
            raise FileNotFoundError(
                f"Нет файла весов {self.weights}. Скачайте веса по инструкции в README или обучите модель (scripts/train.py)."
            )
        self.model = YOLO(str(self.weights))
        self.names: dict[int, str] = self.model.names
        self.imgsz = imgsz
        self.iou_nms = iou_nms
        self.device = pick_device(device)

    @classmethod
    def from_config(cls, cfg: Config) -> "Detector":
        return cls(cfg.weights, imgsz=cfg.imgsz, iou_nms=cfg.iou_nms, device=cfg.device)

    def predict(self, image: Image.Image | str | Path, conf: float) -> list[Box]:
        # Всегда отдаём модели уже повёрнутую по EXIF картинку — так же, как её видели при разметке.
        image = image.convert("RGB") if isinstance(image, Image.Image) else open_image(image)
        result = self.model.predict(
            source=image, conf=conf, iou=self.iou_nms, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        boxes: list[Box] = []
        for xyxy, c, cls_id in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
        ):
            boxes.append(Box(self.names[int(cls_id)], *map(float, xyxy), confidence=float(c)))
        return boxes

    def predict_timed(self, image, conf: float) -> tuple[list[Box], float]:
        """То же, что predict, плюс время обработки в миллисекундах."""
        t0 = time.perf_counter()
        boxes = self.predict(image, conf)
        return boxes, (time.perf_counter() - t0) * 1000
