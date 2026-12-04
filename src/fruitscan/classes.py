"""Классы из ТЗ. Порядок = ID класса в разметке YOLO (0..3)."""

CLASS_NAMES: list[str] = ["apple", "banana", "pear", "orange"]

# Русские подписи для интерфейса
CLASS_LABELS_RU: dict[str, str] = {
    "apple": "яблоко",
    "banana": "банан",
    "pear": "груша",
    "orange": "апельсин",
}

# Цвета рамок (RGB)
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "apple": (220, 50, 47),
    "banana": (230, 190, 0),
    "pear": (110, 170, 40),
    "orange": (245, 130, 20),
}

# ID этих же фруктов в COCO — нужны только для предразметки готовой COCO-моделью.
# Груши в COCO нет, её размечаем руками.
COCO_TO_OURS: dict[int, int] = {
    47: CLASS_NAMES.index("apple"),
    46: CLASS_NAMES.index("banana"),
    49: CLASS_NAMES.index("orange"),
}


def class_id(name: str) -> int:
    return CLASS_NAMES.index(name)
