"""КБЖУ (калории, белки, жиры, углеводы) найденных фруктов — необязательное расширение из условий хакатона.

* Значения — **на 100 г** съедобной части, из **USDA FoodData Central**, раздел SR Legacy (одна запись на вид, её
  FDC ID — в таблице). Таблица лежит в репозитории (``data/nutrition_usda.csv``), так что приложение в сеть не ходит.
* **Массу порции вводит пользователь** (так требуют условия). Подсказка по умолчанию — найденное количество × масса
  одного среднего плода из той же записи USDA (колонка ``medium_g``, съедобная часть). Это оценка, а не взвешивание.
* Модуль чистый: без Streamlit и torch, его проверяет ``tests/test_nutrition.py``.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

from fruitscan.classes import CLASS_LABELS_RU, CLASS_NAMES
from fruitscan.config import REPO_ROOT
from fruitscan.voice import plural_form

TABLE_PATH = REPO_ROOT / "data" / "nutrition_usda.csv"
SOURCE_NAME = "USDA FoodData Central (SR Legacy)"
SOURCE_URL = "https://fdc.nal.usda.gov/"
MAX_GRAMS = 5000  # верхняя граница поля «масса» в приложении: 5 кг одного вида — с запасом

GRAM_FORMS = ("грамм", "грамма", "граммов")
KCAL_FORMS = ("килокалория", "килокалории", "килокалорий")


@dataclass(frozen=True)
class Nutrients:
    """Энергия (ккал) и белки, жиры, углеводы (г) — на 100 г или на порцию, смотря откуда взято."""

    kcal: float = 0.0
    protein: float = 0.0
    fat: float = 0.0
    carbs: float = 0.0

    def __add__(self, other: "Nutrients") -> "Nutrients":
        return Nutrients(self.kcal + other.kcal, self.protein + other.protein, self.fat + other.fat,
                         self.carbs + other.carbs)

    def scaled(self, factor: float) -> "Nutrients":
        return Nutrients(self.kcal * factor, self.protein * factor, self.fat * factor, self.carbs * factor)


@dataclass(frozen=True)
class Food:
    """Строка таблицы USDA для одного нашего класса."""

    class_name: str
    fdc_id: int
    description: str  # название записи в FoodData Central (по-английски, как у USDA)
    per_100g: Nutrients
    medium_g: float  # масса одного среднего плода (съедобная часть) из той же записи USDA
    medium_portion: str  # как эта мера названа у USDA, например '1 medium (3" dia)'

    @property
    def url(self) -> str:
        return f"https://fdc.nal.usda.gov/food-details/{self.fdc_id}/nutrients"


def _number(row: dict, column: str, path: Path) -> float:
    try:
        value = float(row[column])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path}: у «{row.get('class_name')}» нет числа в колонке {column}") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{path}: у «{row.get('class_name')}» в {column} недопустимое значение {value}")
    return value


def load_foods(path: str | Path = TABLE_PATH) -> dict[str, Food]:
    """Читает таблицу КБЖУ. Ровно наши четыре класса, порядок — как в ``CLASS_NAMES``; значения проверяются."""
    path = Path(path)
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    foods: dict[str, Food] = {}
    for row in rows:
        name = row.get("class_name", "")
        if name not in CLASS_NAMES:
            raise ValueError(f"{path}: неизвестный класс «{name}» (ожидаются {', '.join(CLASS_NAMES)})")
        if name in foods:
            raise ValueError(f"{path}: класс «{name}» встречается дважды")
        per_100g = Nutrients(*(_number(row, c, path) for c in
                               ("kcal_per_100g", "protein_g_per_100g", "fat_g_per_100g", "carbs_g_per_100g")))
        if per_100g.protein + per_100g.fat + per_100g.carbs > 100:
            raise ValueError(f"{path}: у «{name}» белков, жиров и углеводов больше 100 г на 100 г")
        medium_g = _number(row, "medium_g", path)
        if medium_g <= 0:
            raise ValueError(f"{path}: у «{name}» масса среднего плода должна быть больше нуля")
        foods[name] = Food(name, int(_number(row, "fdc_id", path)), row.get("usda_description", ""), per_100g,
                           medium_g, row.get("medium_portion", ""))
    missing = [c for c in CLASS_NAMES if c not in foods]
    if missing:
        raise ValueError(f"{path}: нет строк для {', '.join(missing)}")
    return {c: foods[c] for c in CLASS_NAMES}


def for_portion(food: Food, grams: float) -> Nutrients:
    """КБЖУ порции массой ``grams`` граммов: значения на 100 г × масса / 100."""
    grams = float(grams)
    if not math.isfinite(grams) or grams < 0:
        raise ValueError(f"Масса порции должна быть неотрицательным числом, получено {grams}")
    return food.per_100g.scaled(grams / 100.0)


def default_grams(counts: dict[str, int], foods: dict[str, Food]) -> dict[str, int]:
    """Подсказка для поля «масса»: количество найденных плодов × средний плод по USDA (целые граммы)."""
    return {c: int(round(max(0, int(counts.get(c, 0))) * foods[c].medium_g)) for c in foods}


@dataclass(frozen=True)
class Card:
    """Карточка КБЖУ: строки по видам с ненулевой массой и итог."""

    rows: list[tuple[str, float, Nutrients]] = field(default_factory=list)  # (класс, граммы, КБЖУ порции)
    total_grams: float = 0.0
    total: Nutrients = Nutrients()


def make_card(grams: dict[str, float], foods: dict[str, Food]) -> Card:
    """КБЖУ по видам и в сумме для введённых масс (виды с массой 0 в карточку не попадают)."""
    rows = []
    for c, food in foods.items():
        g = float(grams.get(c, 0) or 0)
        nutrients = for_portion(food, g)
        if g > 0:
            rows.append((c, g, nutrients))
    total = Nutrients()
    for _, _, nutrients in rows:
        total = total + nutrients
    return Card(rows, sum(g for _, g, _ in rows), total)


def _grams_phrase(value: float) -> str:
    """Граммы для озвучки: целые; меньше половины грамма — «меньше 1 грамма»."""
    if 0 < value < 0.5:
        return "меньше 1 грамма"
    n = int(round(value))
    return f"{n} {plural_form(n, GRAM_FORMS)}"


def card_phrase(card: Card) -> str:
    """Фраза для озвучки: «В 300 граммах фруктов примерно 160 килокалорий. Белки 1 грамм, жиры …»."""
    if card.total_grams <= 0:
        return "Укажите массу фруктов в граммах — помощник посчитает калории, белки, жиры и углеводы."
    t, kcal = card.total, int(round(card.total.kcal))
    grams = int(round(card.total_grams))
    return (f"В {grams} {plural_form(grams, ('грамме', 'граммах', 'граммах'))} фруктов примерно {kcal} "
            f"{plural_form(kcal, KCAL_FORMS)}. Белки {_grams_phrase(t.protein)}, жиры {_grams_phrase(t.fat)}, "
            f"углеводы {_grams_phrase(t.carbs)}.")


def source_line(foods: dict[str, Food]) -> str:
    """Источник и база расчёта — обязательная подпись карточки КБЖУ по условиям."""
    ids = ", ".join(f"{CLASS_LABELS_RU[c]} {f.fdc_id}" for c, f in foods.items())
    return (f"Источник: {SOURCE_NAME}, значения на 100 г съедобной части. FDC ID: {ids}. "
            f"Масса по умолчанию — количество × средний плод по USDA: это оценка, для точности взвесьте.")


def card_to_dict(card: Card, foods: dict[str, Food]) -> dict:
    """Для сохранения в историю (meta → JSON-выгрузка): массы, КБЖУ по видам и итог, источник."""

    def rounded(n: Nutrients) -> dict:
        return {"kcal": round(n.kcal, 1), "protein_g": round(n.protein, 2), "fat_g": round(n.fat, 2),
                "carbs_g": round(n.carbs, 2)}

    return {
        "source": SOURCE_NAME, "basis": "per 100 g edible portion",
        "fdc_ids": {c: f.fdc_id for c, f in foods.items()},
        "grams": {c: g for c, g, _ in card.rows},
        "by_class": {c: rounded(n) for c, _, n in card.rows},
        "total": rounded(card.total),
    }


# ---------------- Интерфейс для приложения (имена — по просьбе Friend's Claude, COORDINATION.md 17:03) ----------------
# Тонкая обёртка над функциями выше: словари вместо dataclass. Неизвестный класс → KeyError; вид, которого нет в
# masses, считается с массой 0.
_FOODS = load_foods()

NUTRIENTS: dict[str, dict] = {
    c: {"kcal": f.per_100g.kcal, "protein_g": f.per_100g.protein, "fat_g": f.per_100g.fat,
        "carbs_g": f.per_100g.carbs, "fdc_id": f.fdc_id, "medium_g": f.medium_g, "food": f.description}
    for c, f in _FOODS.items()
}  # значения на 100 г съедобной части, USDA FoodData Central (SR Legacy)

SOURCE_TEXT = source_line(_FOODS)


def _as_dict(n: Nutrients) -> dict[str, float]:
    return {"kcal": n.kcal, "protein_g": n.protein, "fat_g": n.fat, "carbs_g": n.carbs}


def default_mass(class_name: str, count: int) -> float:
    """Оценка массы для поля ввода: count × средний плод по USDA (целые граммы)."""
    return float(default_grams({class_name: count}, {class_name: _FOODS[class_name]})[class_name])


def portion(class_name: str, grams: float) -> dict[str, float]:
    """КБЖУ порции: {"kcal", "protein_g", "fat_g", "carbs_g"}."""
    return _as_dict(for_portion(_FOODS[class_name], grams))


def totals(masses: dict[str, float]) -> dict[str, float]:
    """Сумма КБЖУ по всем видам: те же ключи, что у portion()."""
    unknown = [c for c in masses if c not in _FOODS]
    if unknown:
        raise KeyError(f"Неизвестный класс: {', '.join(unknown)}")
    return _as_dict(make_card(masses, _FOODS).total)


def nutrition_phrase(total: dict[str, float]) -> str:
    """«Примерно 250 килокалорий: белки 2 грамма, жиры 1 грамм, углеводы 60 граммов.» (для озвучки)."""
    if not any(total.get(k, 0) for k in ("kcal", "protein_g", "fat_g", "carbs_g")):
        return "Укажите массу фруктов в граммах — помощник посчитает калории, белки, жиры и углеводы."
    kcal = int(round(total["kcal"]))
    return (f"Примерно {kcal} {plural_form(kcal, KCAL_FORMS)}: белки {_grams_phrase(total['protein_g'])}, "
            f"жиры {_grams_phrase(total['fat_g'])}, углеводы {_grams_phrase(total['carbs_g'])}.")
