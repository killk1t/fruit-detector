"""Карточка КБЖУ (fruitscan.nutrition): таблица USDA в репозитории, пересчёт на массу порции, фраза для озвучки."""

from __future__ import annotations

import math

import pytest

from fruitscan.classes import CLASS_NAMES
from fruitscan.nutrition import (
    TABLE_PATH,
    Nutrients,
    card_phrase,
    card_to_dict,
    default_grams,
    for_portion,
    load_foods,
    make_card,
    source_line,
)

HEADER = ("class_name,fdc_id,ndb_number,usda_description,data_type,kcal_per_100g,protein_g_per_100g,fat_g_per_100g,"
          "carbs_g_per_100g,medium_g,medium_portion\n")
ROWS = {
    "apple": "apple,171688,09003,Apples,SR Legacy,52,0.26,0.17,13.8,182,1 medium\n",
    "banana": "banana,173944,09040,Bananas,SR Legacy,89,1.09,0.33,22.8,118,1 medium\n",
    "pear": "pear,169118,09252,Pears,SR Legacy,57,0.36,0.14,15.2,178,1 medium\n",
    "orange": "orange,169097,09200,Oranges,SR Legacy,47,0.94,0.12,11.8,131,1 fruit\n",
}


@pytest.fixture(scope="module")
def foods():
    return load_foods()


def test_repo_table_has_our_four_classes_with_usda_ids(foods):
    assert TABLE_PATH.exists()
    assert list(foods) == CLASS_NAMES
    # Записи USDA FoodData Central (SR Legacy), из которых взяты значения: менять только вместе с источником в README.
    assert {c: f.fdc_id for c, f in foods.items()} == {"apple": 171688, "banana": 173944, "pear": 169118,
                                                      "orange": 169097}
    for f in foods.values():
        assert f.url == f"https://fdc.nal.usda.gov/food-details/{f.fdc_id}/nutrients"
        assert f.description and f.medium_portion and 50 <= f.medium_g <= 300
        # Свежие фрукты: 30–120 ккал на 100 г, белков и жиров меньше 2 г, углеводов 5–30 г.
        assert 30 <= f.per_100g.kcal <= 120 and f.per_100g.protein < 2 and f.per_100g.fat < 2
        assert 5 <= f.per_100g.carbs <= 30


def test_values_match_fdc_records(foods):
    """Числа как на страницах FoodData Central (ккал, белки, жиры, углеводы на 100 г; масса среднего плода)."""
    got = {c: (f.per_100g.kcal, f.per_100g.protein, f.per_100g.fat, f.per_100g.carbs, f.medium_g)
           for c, f in foods.items()}
    assert got == {"apple": (52, 0.26, 0.17, 13.8, 182), "banana": (89, 1.09, 0.33, 22.8, 118),
                   "pear": (57, 0.36, 0.14, 15.2, 178), "orange": (47, 0.94, 0.12, 11.8, 131)}


def test_portion_scales_per_100g(foods):
    apple = foods["apple"]
    assert for_portion(apple, 100) == apple.per_100g
    assert for_portion(apple, 0) == Nutrients()
    half = for_portion(apple, 50)
    assert half.kcal == pytest.approx(26) and half.carbs == pytest.approx(6.9)
    assert for_portion(foods["banana"], 118).kcal == pytest.approx(105.02)  # один средний банан по USDA
    for bad in (-1, math.nan, math.inf):
        with pytest.raises(ValueError):
            for_portion(apple, bad)


def test_default_grams_is_count_times_medium_fruit(foods):
    counts = {"apple": 2, "banana": 1, "pear": 0, "orange": 3}
    assert default_grams(counts, foods) == {"apple": 364, "banana": 118, "pear": 0, "orange": 393}
    assert default_grams({}, foods) == {c: 0 for c in CLASS_NAMES}


def test_card_rows_totals_and_phrase(foods):
    card = make_card({"apple": 364, "banana": 118, "pear": 0, "orange": 0}, foods)
    assert [c for c, _, _ in card.rows] == ["apple", "banana"]  # нулевая масса в карточку не попадает
    assert card.total_grams == 482
    assert card.total.kcal == pytest.approx(52 * 3.64 + 89 * 1.18)
    assert card.total.carbs == pytest.approx(13.8 * 3.64 + 22.8 * 1.18)
    phrase = card_phrase(card)
    assert phrase.startswith("В 482 граммах фруктов примерно 294 килокалории.")
    assert "Белки 2 грамма, жиры 1 грамм, углеводы 77 граммов." in phrase


def test_phrase_grammar_and_empty_card(foods):
    assert "Укажите массу" in card_phrase(make_card({}, foods))
    one = card_phrase(make_card({"orange": 1}, foods))  # 1 г апельсина: 0,47 ккал, жиров 0,0012 г
    assert one.startswith("В 1 грамме фруктов примерно 0 килокалорий.") and "жиры меньше 1 грамма" in one
    assert "21 килокалория" in card_phrase(make_card({"orange": 45}, foods))  # 21,15 → 21


def test_source_line_names_usda_basis_and_ids(foods):
    line = source_line(foods)
    assert "USDA FoodData Central" in line and "на 100 г" in line
    assert all(str(f.fdc_id) in line for f in foods.values())


def test_card_to_dict_for_history_export(foods):
    data = card_to_dict(make_card({"pear": 178}, foods), foods)
    assert data["grams"] == {"pear": 178} and data["total"]["kcal"] == pytest.approx(101.5, abs=0.1)
    assert data["fdc_ids"]["pear"] == 169118 and "100 g" in data["basis"]


def test_bad_tables_are_rejected(tmp_path):
    def table(*rows):
        path = tmp_path / "t.csv"
        path.write_text(HEADER + "".join(rows), encoding="utf-8")
        return path

    assert list(load_foods(table(*ROWS.values()))) == CLASS_NAMES
    with pytest.raises(ValueError, match="нет строк для orange"):
        load_foods(table(ROWS["apple"], ROWS["banana"], ROWS["pear"]))
    with pytest.raises(ValueError, match="дважды"):
        load_foods(table(*ROWS.values(), ROWS["pear"]))
    with pytest.raises(ValueError, match="неизвестный класс"):
        load_foods(table(*ROWS.values(), "lemon,1,1,Lemons,SR Legacy,29,1.1,0.3,9.3,58,1 fruit\n"))
    with pytest.raises(ValueError, match="carbs_g_per_100g"):
        load_foods(table(ROWS["apple"].replace("13.8", "-1"), *list(ROWS.values())[1:]))
    with pytest.raises(ValueError, match="больше 100 г"):
        load_foods(table(ROWS["apple"].replace("13.8", "113.8"), *list(ROWS.values())[1:]))
    with pytest.raises(ValueError, match="среднего плода"):
        load_foods(table(ROWS["apple"].replace(",182,", ",0,"), *list(ROWS.values())[1:]))


def test_app_interface_names():
    """Имена, которые использует приложение (COORDINATION.md, Friend's Claude 17:03)."""
    from fruitscan.nutrition import NUTRIENTS, SOURCE_TEXT, default_mass, nutrition_phrase, portion, totals

    assert list(NUTRIENTS) == CLASS_NAMES
    assert NUTRIENTS["apple"] == {"kcal": 52, "protein_g": 0.26, "fat_g": 0.17, "carbs_g": 13.8, "fdc_id": 171688,
                                  "medium_g": 182, "food": NUTRIENTS["apple"]["food"]}
    assert NUTRIENTS["apple"]["food"].startswith("Apples, raw, with skin")
    assert "USDA FoodData Central" in SOURCE_TEXT and "на 100 г" in SOURCE_TEXT and "169097" in SOURCE_TEXT
    assert default_mass("banana", 2) == 236.0 and default_mass("pear", 0) == 0.0
    assert portion("orange", 200) == pytest.approx({"kcal": 94, "protein_g": 1.88, "fat_g": 0.24, "carbs_g": 23.6})
    total = totals({"apple": 364, "banana": 118})
    assert total == pytest.approx({"kcal": 294.3, "protein_g": 2.2326, "fat_g": 1.0082, "carbs_g": 77.136})
    assert totals({}) == {"kcal": 0, "protein_g": 0, "fat_g": 0, "carbs_g": 0}
    assert nutrition_phrase(total) == "Примерно 294 килокалории: белки 2 грамма, жиры 1 грамм, углеводы 77 граммов."
    assert "Укажите массу" in nutrition_phrase(totals({}))
    for bad in (lambda: portion("lemon", 100), lambda: default_mass("lemon", 1), lambda: totals({"lemon": 50})):
        with pytest.raises(KeyError):
            bad()
    with pytest.raises(ValueError):
        portion("apple", -5)


def test_source_line_says_default_mass_is_an_estimate(foods):
    """Приложение показывает только эту подпись: в ней должно быть сказано, что масса по умолчанию — оценка."""
    assert "оценка" in source_line(foods) and "средний плод" in source_line(foods)
