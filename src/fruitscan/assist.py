"""Помощник для человека со слабым зрением: советы при съёмке, поиск фрукта, сверка с ожидаемым набором.

Всё строится поверх результата детекции, модель и её порог не меняются:

1. `shooting_tips` — как переснять: фрукт обрезан краем кадра, всё слишком мелко, темно или пересвечено
   (если не найдено ничего, совет «снимите ближе» уже есть в основной фразе `voice.describe_scene`). Яркость — средняя яркость уменьшенной серой копии снимка (0–255), без нейросетей.
   Смазанность сознательно не проверяем: простая мера резкости (дисперсия лапласиана) на наших фото путает
   смаз с гладкими крупными планами и давала бы ложные советы.
2. `find_phrase` — где лежит выбранный вид фрукта: «слева вверху», «в центре»… или «на фото нет».
3. `check_expected` — сверка найденного с тем, что пользователь ожидает (например, состав заказа):
   чего не хватает и что лишнее.

Ограничение у всех трёх одно: помощник верит модели. Пропущенный моделью фрукт будет «не хватать»,
ложная находка — «лишней». Поэтому в фразах нет слова «точно», а неуверенные находки отмечаются отдельно.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from fruitscan.boxes import Box, count_by_class
from fruitscan.classes import CLASS_NAMES
from fruitscan.voice import NOUNS, count_phrase, number_word

# Пороги подобраны на наших 287 фото: средняя яркость 1-го процентиля ≈ 25, 5-го ≈ 55, медиана ≈ 146.
DARK_MEAN = 50.0
BRIGHT_MEAN = 210.0
EDGE_MARGIN = 0.01  # рамка ближе 1 % ширины/высоты к краю кадра = фрукт, скорее всего, обрезан
SMALL_AREA = 0.004  # самая крупная рамка меньше 0,4 % кадра = снято слишком издалека

# Именительный падеж множественного числа — для строк сверки: «Груши: ожидалось три, найдено две».
PLURAL_NOM = {"apple": "Яблоки", "banana": "Бананы", "pear": "Груши", "orange": "Апельсины"}

_GEN = {1: {"m": "одного", "f": "одной", "n": "одного"}, 2: "двух", 3: "трёх", 4: "четырёх", 5: "пяти",
        6: "шести", 7: "семи", 8: "восьми", 9: "девяти", 10: "десяти"}
_ACC_ONE = {"m": "один", "f": "одну", "n": "одно"}

HORIZONTAL = ("слева", "по центру", "справа")
VERTICAL = ("вверху", "посередине", "внизу")


# ---------------- Советы при съёмке ----------------
def mean_brightness(image: Image.Image) -> float:
    """Средняя яркость 0–255 на уменьшенной серой копии (быстро и не зависит от размера снимка)."""
    small = image.convert("L")
    small.thumbnail((256, 256))
    return float(np.asarray(small, dtype=np.float32).mean())


def cut_edges(boxes: list[Box], width: float, height: float, margin: float = EDGE_MARGIN) -> list[str]:
    """Края кадра, у которых обрезан хотя бы один фрукт: подмножество ["left", "right", "top", "bottom"]."""
    if width <= 0 or height <= 0:
        return []
    mx, my = margin * width, margin * height
    edges = []
    if any(b.x1 <= mx for b in boxes):
        edges.append("left")
    if any(b.x2 >= width - mx for b in boxes):
        edges.append("right")
    if any(b.y1 <= my for b in boxes):
        edges.append("top")
    if any(b.y2 >= height - my for b in boxes):
        edges.append("bottom")
    return edges


_EDGE_TIP = {
    "left": "Часть фрукта не попала в кадр слева — сдвиньте камеру влево.",
    "right": "Часть фрукта не попала в кадр справа — сдвиньте камеру вправо.",
    "top": "Часть фрукта не попала в кадр сверху — сдвиньте камеру вверх.",
    "bottom": "Часть фрукта не попала в кадр снизу — сдвиньте камеру вниз.",
}


def shooting_tips(boxes: list[Box], image: Image.Image) -> list[str]:
    """Короткие советы, как переснять. Пустой список — снимок выглядит нормально."""
    boxes = [b for b in boxes if b.class_name in CLASS_NAMES]
    w, h = image.size
    tips = []
    brightness = mean_brightness(image)
    if brightness < DARK_MEAN:
        tips.append("Снимок тёмный — включите свет или подойдите к окну.")
    elif brightness > BRIGHT_MEAN:
        tips.append("Снимок пересвечен — уберите яркий свет за фруктами или отключите вспышку.")
    if not boxes:
        return tips  # «не найдены, снимите ближе» уже говорит основная фраза (voice.describe_scene)
    edges = cut_edges(boxes, w, h)
    if len(edges) >= 2:
        tips.append("Фрукты не помещаются в кадр — отодвиньте камеру подальше.")
    elif edges:
        tips.append(_EDGE_TIP[edges[0]])
    if max(b.area for b in boxes) < SMALL_AREA * w * h:
        tips.append("Фрукты получились мелкими — подойдите ближе.")
    return tips


# ---------------- Поиск фрукта ----------------
def position(box: Box, width: float, height: float) -> str:
    """Грубое положение рамки в кадре 3×3: «слева вверху», «внизу по центру», «в центре»…"""
    cx, cy = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
    col = min(2, max(0, int(3 * cx / width))) if width > 0 else 1
    row = min(2, max(0, int(3 * cy / height))) if height > 0 else 1
    if col == 1 and row == 1:
        return "в центре"
    if row == 1:
        return HORIZONTAL[col]
    if col == 1:
        return f"{VERTICAL[row]} по центру"
    return f"{HORIZONTAL[col]} {VERTICAL[row]}"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " и " + items[-1]


def find_phrase(boxes: list[Box], class_name: str, width: float, height: float) -> str:
    """«Две груши: слева вверху и справа внизу.» или «Груш на фото не найдено.»"""
    found = sorted((b for b in boxes if b.class_name == class_name), key=lambda b: (b.x1 + b.x2) / 2)
    forms, _ = NOUNS[class_name]
    if not found:
        return f"{forms[2].capitalize()} на фото не найдено."
    places = [position(b, width, height) for b in found]
    return f"{count_phrase(len(found), class_name).capitalize()}: {_join(places)}."


# ---------------- Сверка с ожидаемым ----------------
def _gen(n: int, gender: str) -> str:
    """Родительный падеж числа: «не хватает одной», «не хватает двух»."""
    if n == 1:
        return _GEN[1][gender]
    return _GEN.get(n, str(n))


def _acc(n: int, gender: str) -> str:
    """Винительный падеж числа: «на одну больше», «на две больше»."""
    return _ACC_ONE[gender] if n == 1 else number_word(n, gender)


def _expected(n: int, gender: str) -> str:
    """«ожидалась одна», «ожидался один», «ожидалось три» — глагол согласуется с «один/одна/одно»."""
    verb = {"m": "ожидался", "f": "ожидалась", "n": "ожидалось"}[gender] if n == 1 else "ожидалось"
    return f"{verb} {number_word(n, gender)}"


def _found(n: int, gender: str) -> str:
    verb = {"m": "найден", "f": "найдена", "n": "найдено"}[gender] if n == 1 else "найдено"
    return f"{verb} {number_word(n, gender)}"


def check_expected(found: dict[str, int], expected: dict[str, int]) -> tuple[bool, str]:
    """Сравнить найденное с ожидаемым. Возвращает (всё ли сходится, фраза для озвучки)."""
    expected = {c: max(0, int(expected.get(c, 0))) for c in CLASS_NAMES}
    found = {c: max(0, int(found.get(c, 0))) for c in CLASS_NAMES}
    match, problems = [], []
    for c in CLASS_NAMES:
        e, f = expected[c], found[c]
        if e == 0 and f == 0:
            continue
        forms, gender = NOUNS[c]
        if e == f:
            match.append(count_phrase(f, c))
        elif e == 0:
            problems.append(f"Лишнее: {count_phrase(f, c)}.")
        elif f == 0:
            problems.append(f"{forms[2].capitalize()} не найдено, {_expected(e, gender)}.")
        elif f < e:
            problems.append(f"{PLURAL_NOM[c]}: {_expected(e, gender)}, {_found(f, gender)} — "
                            f"не хватает {_gen(e - f, gender)}.")
        else:
            problems.append(f"{PLURAL_NOM[c]}: {_expected(e, gender)}, {_found(f, gender)} — "
                            f"на {_acc(f - e, gender)} больше.")
    if not problems:
        return True, ("Всё сходится: " + _join(match) + ".") if match else "Ничего не ожидалось и ничего не найдено."
    text = "Не сходится. " + " ".join(problems)
    if match:
        text += " Сходится: " + _join(match) + "."
    return False, text


def expected_total(expected: dict[str, int]) -> int:
    return sum(max(0, int(v)) for v in expected.values())


__all__ = ["shooting_tips", "find_phrase", "check_expected", "position", "cut_edges", "mean_brightness",
           "expected_total"]
