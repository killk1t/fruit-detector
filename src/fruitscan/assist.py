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
from fruitscan.voice import NOUNS, ZONES, count_phrase, number_word, plural_form, zone

# Пороги подобраны на наших 287 фото: средняя яркость 1-го процентиля ≈ 25, 5-го ≈ 55, медиана ≈ 146.
DARK_MEAN = 50.0
BRIGHT_MEAN = 210.0
EDGE_MARGIN = 0.01  # рамка ближе 1 % ширины/высоты к краю кадра = фрукт, скорее всего, обрезан
SMALL_AREA = 0.004  # самая крупная рамка меньше 0,4 % кадра = снято слишком издалека
PILE_AREA, PILE_EDGES = 0.6, 3  # рамка ≥ 60 % кадра и упирается в ≥ 3 края = скорее всего, куча фруктов одной рамкой
# Кандидаты с уверенностью от DOUBT_CONF до рабочего порога на экран не попадают (результат не меняется), но по ним
# помощник говорит «модель видит ещё N возможных фруктов, но не уверена» и советует переснять.
DOUBT_CONF = 0.25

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


def doubt_tip(n: int, more: bool) -> str:
    """«Модель видит ещё 2 возможных фрукта, но не уверена — …» (``more`` — есть ли уверенные находки)."""
    what = plural_form(n, ("возможный фрукт", "возможных фрукта", "возможных фруктов"))
    return (f"Модель видит {'ещё ' if more else ''}{n} {what}, но не уверена — переснимите ближе, при хорошем свете "
            f"и так, чтобы фрукты не закрывали друг друга.")


def is_pile(box: Box, width: float, height: float) -> bool:
    """Одна рамка почти во весь кадр, упирается в 3–4 края: так модель обводит кучу фруктов целиком."""
    return box.area >= PILE_AREA * width * height and len(cut_edges([box], width, height)) >= PILE_EDGES


def shooting_tips(boxes: list[Box], image: Image.Image, doubtful: int = 0) -> list[str]:
    """Короткие советы, как переснять. Пустой список — снимок выглядит нормально.
    ``doubtful`` — сколько кандидатов модель нашла ниже рабочего порога (они не показаны и не считаются)."""
    boxes = [b for b in boxes if b.class_name in CLASS_NAMES]
    w, h = image.size
    tips = []
    brightness = mean_brightness(image)
    if brightness < DARK_MEAN:
        tips.append("Снимок тёмный — включите свет или подойдите к окну.")
    elif brightness > BRIGHT_MEAN:
        tips.append("Снимок пересвечен — уберите яркий свет за фруктами или отключите вспышку.")
    if boxes:
        biggest = max(boxes, key=lambda b: b.area)
        edges = cut_edges(boxes, w, h)
        if is_pile(biggest, w, h):  # совет «отодвиньте камеру» здесь был бы неверным
            tips.append("Рамка почти во весь кадр: если фрукты лежат кучей, модель могла посчитать их одним — "
                        "снимите ближе несколько штук.")
        elif len(edges) >= 2:
            tips.append("Фрукты не помещаются в кадр — отодвиньте камеру подальше.")
        elif edges:
            tips.append(_EDGE_TIP[edges[0]])
        if biggest.area < SMALL_AREA * w * h:
            tips.append("Фрукты получились мелкими — подойдите ближе.")
    # без уверенных находок «не найдены, снимите ближе» уже говорит основная фраза (voice.describe_scene)
    if doubtful > 0:
        tips.append(doubt_tip(doubtful, more=bool(boxes)))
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


def find_places(boxes: list[Box], class_name: str, width: float, height: float) -> list[str]:
    """Положение каждого фрукта выбранного вида, слева направо: ["слева", "внизу по центру"]."""
    found = sorted((b for b in boxes if b.class_name == class_name), key=lambda b: (b.x1 + b.x2) / 2)
    return [position(b, width, height) for b in found]


def find_title(class_name: str, n: int) -> str:
    """Заголовок результата поиска для экрана: «Две груши:» или «Груш на фото не найдено.»"""
    forms, _ = NOUNS[class_name]
    if n == 0:
        return f"{forms[2].capitalize()} на фото не найдено."
    return f"{count_phrase(n, class_name).capitalize()}:"


def find_phrase(boxes: list[Box], class_name: str, width: float, height: float) -> str:
    """«Две груши: слева вверху и справа внизу.» или «Груш на фото не найдено.»"""
    places = find_places(boxes, class_name, width, height)
    title = find_title(class_name, len(places))
    return f"{title} {_join(places)}." if places else title


# ---------------- Результат по строкам (для экрана) ----------------
def scene_items(boxes: list[Box], width: float) -> list[dict]:
    """Строки для экрана «Что на фото»: вид, количество, где лежат (слева / в центре / справа).
    Голосом то же самое звучит одной фразой (voice.describe_scene); на экране список читается быстрее."""
    counts = count_by_class(boxes)
    items = []
    for c in CLASS_NAMES:
        if not counts[c]:
            continue
        zones_here = {zone(b, width) for b in boxes if b.class_name == c}
        items.append({"class_name": c, "label": PLURAL_NOM[c] if counts[c] > 1 else NOUNS[c][0][0].capitalize(),
                      "count": counts[c], "where": ", ".join(z for z in ZONES if z in zones_here)})
    return items


def scene_title(boxes: list[Box]) -> str:
    """«На фото 7 фруктов» — цифрами, чтобы число бросалось в глаза."""
    total = sum(count_by_class(boxes).values())
    if total == 0:
        return "Фрукты не найдены"
    return f"На фото {total} {plural_form(total, NOUNS['fruit'][0])}"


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


def check_rows(found: dict[str, int], expected: dict[str, int]) -> list[dict]:
    """Строки сверки для экрана — по одной на каждый вид: ожидалось, найдено, коротко «✓ сходится» / «✗ не хватает 1»."""
    rows = []
    for c in CLASS_NAMES:
        e, f = max(0, int(expected.get(c, 0))), max(0, int(found.get(c, 0)))
        if e == f:
            status = "✓ сходится" if e else "—"
        elif f < e:
            status = f"✗ не хватает {e - f}"
        else:
            status = f"✗ лишних {f - e}"
        rows.append({"class_name": c, "label": PLURAL_NOM[c], "expected": e, "found": f, "ok": e == f, "status": status})
    return rows


def check_display(found: dict[str, int], expected: dict[str, int]) -> tuple[bool, str, list[str]]:
    """Итог сверки для экрана: (всё ли сходится, заголовок, строки). Строки — те же предложения, что звучат голосом."""
    ok, text = check_expected(found, expected)
    if ok:
        if text.startswith("Всё сходится: "):
            text = text.removeprefix("Всё сходится: ").capitalize()
        return True, "Всё сходится", [text]
    body = text.removeprefix("Не сходится. ")
    return False, "Не сходится", [ln.strip() + "." for ln in body.split(".") if ln.strip()]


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


__all__ = ["shooting_tips", "find_phrase", "find_places", "find_title", "scene_items", "scene_title",
           "check_expected", "check_rows", "check_display", "position", "cut_edges", "mean_brightness",
           "expected_total"]
